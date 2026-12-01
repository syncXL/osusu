from __future__ import annotations

import io
import json
import os
import tarfile
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch
from datasets import Audio, load_dataset
from huggingface_hub import HfApi

from fongbe.dataprep.audio import decode_audio_sample
from fongbe.dataprep.text import restore_tones, score_utterance, syllables

_ID_CANDIDATES = ("id", "ID", "audio_id", "path", "audio_path")
_TEXT_CANDIDATES = ("transcription", "text", "sentence", "syllables")


def extract_sample_id(sample: Mapping[str, Any], fallback_idx: int | None = None) -> tuple[str, str]:
    """Auto-detect the utterance identifier from a dataset sample mapping."""
    for key in _ID_CANDIDATES:
        val = sample.get(key)
        if val is not None and str(val).strip():
            return str(val), key
    audio = sample.get("audio")
    if isinstance(audio, Mapping) and audio.get("path"):
        return str(audio["path"]), "audio.path"
    if fallback_idx is not None:
        return str(fallback_idx), "row_index"
    raise KeyError(f"Could not resolve ID column from sample keys: {list(sample.keys())}")


def extract_transcript(sample: Mapping[str, Any]) -> str:
    """Auto-detect the reference transcript string from a dataset sample mapping."""
    for key in _TEXT_CANDIDATES:
        if key in sample and sample[key] is not None:
            return str(sample[key])
    raise KeyError(
        f"No transcript column found in sample; tried {_TEXT_CANDIDATES}, got {list(sample.keys())}"
    )


def load_filtered_ids(jsonl_path: str | Path) -> set[str]:
    """Load kept utterance IDs from a ``filter_uncertain_split()`` JSONL file."""
    path = Path(jsonl_path)
    if not path.is_file():
        raise FileNotFoundError(f"Filtered JSONL file not found: '{path}'")
    kept: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if "id" in row and row["id"] is not None:
                kept.add(str(row["id"]))
    return kept


def _strip_full_ckpt_prefixes(raw_sd: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    sd: Mapping[str, torch.Tensor] = raw_sd
    if "state_dict" in sd and isinstance(sd["state_dict"], Mapping):
        sd = sd["state_dict"]
    cleaned: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        nk = k
        if nk.startswith("module."):
            nk = nk[len("module.") :]
        if nk.startswith("model."):
            nk = nk[len("model.") :]
        nk = nk.replace("._checkpoint_wrapped_module.", ".")
        cleaned[nk] = v
    return cleaned


def _build_transcriber(
    model_source: str,
    *,
    base_nemo_model: str = "nvidia/parakeet-tdt-0.6b-v3",
    tokenizer_dir: str | None = None,
    batch_size: int = 4,
    target_sr: int = 16000,
    device: str | None = None,
) -> Callable[[list[np.ndarray]], list[str]]:
    resolved_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    path = Path(model_source)

    # 1. Local .nemo archive or NeMo pretrained repo
    is_nemo = path.suffix == ".nemo" or (path.is_file() and tarfile.is_tarfile(path))
    is_ckpt = path.is_file() and path.suffix in (".ckpt", ".pt", ".pth")
    is_hf_dir = path.is_dir() and (path / "config.json").is_file()

    if is_nemo or is_ckpt:
        from nemo.collections.asr.models import ASRModel
        from fongbe.finetune.model import _restore_tdt_loss_and_decoding, _set_joint_fused_batch_size

        if is_nemo:
            asr_model = ASRModel.restore_from(str(path), map_location="cpu")
        else:
            asr_model = (
                ASRModel.restore_from(base_nemo_model, map_location="cpu")
                if os.path.exists(base_nemo_model) and base_nemo_model.endswith(".nemo")
                else ASRModel.from_pretrained(model_name=base_nemo_model, map_location="cpu")
            )
            if tokenizer_dir is not None:
                asr_model.change_vocabulary(new_tokenizer_dir=tokenizer_dir, new_tokenizer_type="bpe")
                _restore_tdt_loss_and_decoding(asr_model)
            raw_sd = torch.load(str(path), map_location="cpu", weights_only=False)
            cleaned_sd = _strip_full_ckpt_prefixes(raw_sd)
            model_keys = set(asr_model.state_dict().keys())
            filtered_sd = {k: v for k, v in cleaned_sd.items() if k in model_keys}
            asr_model.load_state_dict(filtered_sd, strict=False)
            _set_joint_fused_batch_size(asr_model, 1)

        asr_model = asr_model.to(resolved_device)
        asr_model.eval()

        def _nemo_transcribe(waveforms: list[np.ndarray]) -> list[str]:
            with torch.no_grad():
                hyps = asr_model.transcribe(waveforms, batch_size=len(waveforms), verbose=False)
            out: list[str] = []
            for h in hyps:
                if hasattr(h, "text"):
                    out.append(str(h.text))
                else:
                    out.append(str(h))
            return out

        return _nemo_transcribe

    if is_hf_dir or ("/" in model_source and not model_source.startswith("nvidia/")):
        from transformers import AutoModelForTDT, AutoProcessor

        hf_model = AutoModelForTDT.from_pretrained(model_source).to(resolved_device)
        hf_model.eval()
        processor = AutoProcessor.from_pretrained(model_source)

        def _hf_transcribe(waveforms: list[np.ndarray]) -> list[str]:
            inputs = processor(
                waveforms,
                sampling_rate=target_sr,
                return_tensors="pt",
                padding=True,
            )
            inputs = {
                k: v.to(resolved_device) if isinstance(v, torch.Tensor) else v
                for k, v in inputs.items()
            }
            with torch.no_grad():
                pred_ids = hf_model.generate(**inputs)
            return [str(t) for t in processor.batch_decode(pred_ids, skip_special_tokens=True)]

        return _hf_transcribe

    from nemo.collections.asr.models import ASRModel

    asr_model = ASRModel.from_pretrained(model_name=model_source, map_location="cpu").to(resolved_device)
    asr_model.eval()

    def _pretrained_nemo_transcribe(waveforms: list[np.ndarray]) -> list[str]:
        with torch.no_grad():
            hyps = asr_model.transcribe(waveforms, batch_size=len(waveforms), verbose=False)
        return [str(h.text if hasattr(h, "text") else h) for h in hyps]

    return _pretrained_nemo_transcribe


def filter_uncertain_split(
    model_source: str | None = None,
    *,
    output_jsonl: str | Path = "/tmp/filtered_uncertain_ids.jsonl",
    dataset_id: str = "nolimitsxl/fongbe-zindi",
    split: str = "train_uncertain",
    threshold: float = 0.15,
    min_syllables: int = 3,
    batch_size: int = 4,
    target_sr: int = 16000,
    base_nemo_model: str = "nvidia/parakeet-tdt-0.6b-v3",
    tokenizer_dir: str | None = None,
    device: str | None = None,
    push_to_hub_repo: str | None = None,
    path_in_repo: str = "dataprep/filtered_uncertain_ids.jsonl",
    max_samples: int | None = None,
    transcribe_fn: Callable[[list[np.ndarray]], list[str]] | None = None,
    load_dataset_fn: Callable[..., Any] = load_dataset,
) -> dict[str, Any]:
    """Filter ``nolimitsxl/fongbe-zindi`` ``train_uncertain`` by low Zindi score disagreement.

    Streams ``train_uncertain`` with ``Audio(decode=False)`` and lazy ``soundfile`` decoding,
    runs batched greedy inference under ``torch.no_grad()``, computes official Zindi syllable
    score via ``score_utterance(ref, pred)`` (with automatic ``restore_tones()``), keeps
    utterances satisfying ``ref_syllables >= min_syllables`` and ``zindi_score <= threshold``,
    and writes compact JSONL metadata + percentiles.
    """
    if transcribe_fn is None:
        if not model_source:
            raise ValueError("Provide either `model_source` or `transcribe_fn`.")
        infer_fn = _build_transcriber(
            model_source,
            base_nemo_model=base_nemo_model,
            tokenizer_dir=tokenizer_dir,
            batch_size=batch_size,
            target_sr=target_sr,
            device=device,
        )
    else:
        infer_fn = transcribe_fn

    stream = load_dataset_fn(dataset_id, split=split, streaming=True)
    if hasattr(stream, "cast_column"):
        stream = stream.cast_column("audio", Audio(decode=False))

    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    batch_items: list[tuple[str, str, np.ndarray]] = []
    all_scores: list[float] = []
    total_scanned = 0
    kept_count = 0
    detected_id_key: str | None = None

    def _flush_batch(fout) -> None:
        nonlocal kept_count
        if not batch_items:
            return
        wavs = [wav for _, _, wav in batch_items]
        with torch.no_grad():
            preds = infer_fn(wavs)
        if len(preds) != len(batch_items):
            raise RuntimeError(
                f"Inference batch size mismatch: expected {len(batch_items)}, got {len(preds)}."
            )
        for (sample_id, ref_text, _), pred_text in zip(batch_items, preds):
            ref_syls = len(syllables(restore_tones(ref_text)))
            score = score_utterance(ref_text, pred_text)
            all_scores.append(score)
            if ref_syls >= int(min_syllables) and score <= float(threshold):
                kept_count += 1
                record = {
                    "id": sample_id,
                    "zindi_score": round(float(score), 6),
                    "ref_syllables": int(ref_syls),
                    "ref": ref_text,
                    "pred": str(pred_text),
                }
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
        batch_items.clear()

    with out_path.open("w", encoding="utf-8") as fout:
        for idx, sample in enumerate(stream):
            if max_samples is not None and idx >= int(max_samples):
                break
            total_scanned += 1
            sample_id, used_key = extract_sample_id(sample, fallback_idx=idx)
            if detected_id_key is None:
                detected_id_key = used_key
            try:
                ref_text = extract_transcript(sample)
                wav, _ = decode_audio_sample(sample, target_sample_rate=target_sr)
            except Exception:
                continue
            if wav.size == 0:
                continue
            batch_items.append((sample_id, ref_text, wav))
            if len(batch_items) >= max(1, int(batch_size)):
                _flush_batch(fout)
        _flush_batch(fout)

    keep_rate_pct = (100.0 * kept_count / total_scanned) if total_scanned > 0 else 0.0
    if all_scores:
        pct_vals = np.percentile(np.asarray(all_scores, dtype=np.float64), [10, 25, 50, 75, 90])
        percentiles = {
            "p10": round(float(pct_vals[0]), 6),
            "p25": round(float(pct_vals[1]), 6),
            "p50": round(float(pct_vals[2]), 6),
            "p75": round(float(pct_vals[3]), 6),
            "p90": round(float(pct_vals[4]), 6),
        }
    else:
        percentiles = {"p10": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "p90": 0.0}

    summary = {
        "dataset_id": dataset_id,
        "split": split,
        "id_key": detected_id_key,
        "total_scanned": total_scanned,
        "total_scored": len(all_scores),
        "kept_count": kept_count,
        "keep_rate_pct": round(keep_rate_pct, 2),
        "threshold": float(threshold),
        "min_syllables": int(min_syllables),
        "percentiles": percentiles,
        "output_jsonl": str(out_path),
    }

    print(
        f"[filter_uncertain] scanned={total_scanned}, kept={kept_count} ({keep_rate_pct:.2f}%), "
        f"threshold<={threshold}, min_syllables>={min_syllables}, "
        f"id_key={detected_id_key}, p50={percentiles['p50']:.4f}"
    )

    if push_to_hub_repo:
        HfApi().upload_file(
            path_or_fileobj=str(out_path),
            path_in_repo=path_in_repo,
            repo_id=push_to_hub_repo,
            repo_type="model",
        )
        print(f"[filter_uncertain] Uploaded '{out_path}' -> '{push_to_hub_repo}/{path_in_repo}'.")

    return summary
