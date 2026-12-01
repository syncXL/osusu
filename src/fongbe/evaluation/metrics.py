from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from huggingface_hub import HfApi, hf_hub_download
from rapidfuzz.distance import Levenshtein
from torch.utils.tensorboard import SummaryWriter

from fongbe.dataprep.text import restore_tones, score_zindi, tonal_target


def compute_all_metrics(refs: Sequence[str], preds: Sequence[str]) -> dict[str, float]:
    """Compute WER, CER, official Zindi syllable Weighted WER, conditional TER, and sample count."""
    if len(refs) != len(preds):
        raise ValueError(f"Length mismatch: refs={len(refs)}, preds={len(preds)}.")

    word_edits = 0
    ref_words = 0
    char_edits = 0
    ref_chars = 0

    for ref, hyp in zip(refs, preds):
        r_norm = tonal_target(restore_tones(ref or ""))
        h_norm = tonal_target(restore_tones(hyp or ""))

        r_w = r_norm.split()
        h_w = h_norm.split()
        word_edits += int(Levenshtein.distance(r_w, h_w))
        ref_words += len(r_w)

        r_c = list(r_norm)
        h_c = list(h_norm)
        char_edits += int(Levenshtein.distance(r_c, h_c))
        ref_chars += len(r_c)

    zindi = score_zindi(list(zip(refs, preds)))
    return {
        "wer": float(word_edits / max(1, ref_words)),
        "cer": float(char_edits / max(1, ref_chars)),
        "zindi_w_wer": float(zindi["score"]),
        "tone_error_rate": float(zindi["TER_conditional"]),
        "num_samples": float(len(refs)),
    }


def update_hf_metrics_json(
    model_name: str,
    metrics: Mapping[str, Any],
    local_path: str | Path = "/tmp/metrics.json",
    repo_id: str | None = "nolimitsxl/osusu-asr",
    filename_in_repo: str = "metrics.json",
    push_to_hub: bool = True,
) -> dict[str, Any]:
    """Merge ``{model_name: metrics}`` into root ``metrics.json`` and optionally push to HF Hub."""
    path = Path(local_path)
    data: dict[str, Any] = {}

    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except Exception:
            data = {}

    if repo_id:
        try:
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=filename_in_repo,
                repo_type="model",
            )
            remote_loaded = json.loads(Path(downloaded).read_text(encoding="utf-8"))
            if isinstance(remote_loaded, dict):
                # Merge remote entries underneath local entries so prior models are preserved
                merged = dict(remote_loaded)
                merged.update(data)
                data = merged
        except Exception:
            pass

    entry = dict(metrics)
    entry["updated_at"] = datetime.now(timezone.utc).isoformat()
    data[model_name] = entry

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    if push_to_hub and repo_id:
        HfApi().upload_file(
            path_or_fileobj=str(path),
            path_in_repo=filename_in_repo,
            repo_id=repo_id,
            repo_type="model",
        )

    return data


def log_metrics_to_tensorboard(
    log_dir: str | Path,
    metrics: Mapping[str, float | int],
    step: int = 0,
    prefix: str = "",
) -> str:
    """Write numeric evaluation/quantization metrics to TensorBoard event files."""
    out_dir = Path(log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(log_dir=str(out_dir))
    try:
        clean_prefix = prefix.strip("/")
        for key, value in metrics.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            tag = f"{clean_prefix}/{key}" if clean_prefix else str(key)
            writer.add_scalar(tag, float(value), global_step=int(step))
        writer.flush()
    finally:
        writer.close()

    return str(out_dir)
