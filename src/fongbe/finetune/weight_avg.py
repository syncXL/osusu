from __future__ import annotations

import io
import os
import tarfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from datasets import Audio, load_dataset
from nemo.collections.asr.models import ASRModel

from fongbe.dataprep.audio import decode_audio_sample
from fongbe.dataprep.filter_uncertain import extract_transcript
from fongbe.evaluation.metrics import (
    compute_all_metrics,
    log_metrics_to_tensorboard,
    update_hf_metrics_json,
)
from fongbe.finetune.model import (
    _restore_tdt_loss_and_decoding,
    _set_joint_fused_batch_size,
)


def _strip_ckpt_prefixes(raw_sd: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    sd: Mapping[str, torch.Tensor] = raw_sd
    if "state_dict" in sd and isinstance(sd["state_dict"], Mapping):
        sd = sd["state_dict"]
    cleaned: dict[str, torch.Tensor] = {}
    for key, val in sd.items():
        k = key
        if k.startswith("module."):
            k = k[len("module.") :]
        if k.startswith("model."):
            k = k[len("model.") :]
        k = k.replace("._checkpoint_wrapped_module.", ".")
        k = k.replace("pre_encode.pre_encode.", "pre_encode.")
        cleaned[k] = val
    return cleaned


def load_ckpt_state_dict(source_path: str | Path) -> dict[str, torch.Tensor]:
    """Load stripped ``state_dict`` tensors from either a ``.nemo`` archive or Lightning ``.ckpt``."""
    path = Path(source_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: '{path}'")

    if path.suffix == ".nemo" or tarfile.is_tarfile(path):
        with tarfile.open(path, "r:*") as tar:
            ckpt_member = next(
                (m for m in tar.getmembers() if m.isfile() and os.path.basename(m.name) == "model_weights.ckpt"),
                None,
            )
            if ckpt_member is None:
                raise ValueError(f"No 'model_weights.ckpt' found inside NeMo archive '{path}'.")
            raw_bytes = tar.extractfile(ckpt_member).read()
            raw_sd = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=False)
    else:
        raw_sd = torch.load(path, map_location="cpu", weights_only=False)

    return _strip_ckpt_prefixes(raw_sd)


def interpolate_state_dicts(
    sd_a: Mapping[str, torch.Tensor],
    sd_b: Mapping[str, torch.Tensor],
    target_sd: Mapping[str, torch.Tensor],
    *,
    alpha: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Interpolate floating-point tensors while safely preserving integer buffers (e.g. ``num_batches_tracked``)."""
    a = float(alpha)
    merged: dict[str, torch.Tensor] = {}

    for key, target_tensor in target_sd.items():
        ta = sd_a.get(key)
        tb = sd_b.get(key)

        if ta is None and tb is None:
            merged[key] = target_tensor.detach().clone()
            continue
        if ta is None:
            merged[key] = tb.detach().to(device="cpu", dtype=target_tensor.dtype).clone()
            continue
        if tb is None:
            merged[key] = ta.detach().to(device="cpu", dtype=target_tensor.dtype).clone()
            continue

        # Never float-interpolate integer buffers (e.g. BatchNorm num_batches_tracked)
        if not target_tensor.is_floating_point() or key.endswith("num_batches_tracked"):
            merged[key] = tb.detach().to(device="cpu", dtype=target_tensor.dtype).clone()
            continue

        interp = (1.0 - a) * ta.detach().to(device="cpu", dtype=torch.float32) + a * tb.detach().to(
            device="cpu", dtype=torch.float32
        )
        merged[key] = interp.to(dtype=target_tensor.dtype).contiguous()

    return merged


def average_checkpoint_list(
    ckpt_paths: Sequence[str | Path],
    weights: Sequence[float] | None = None,
    *,
    base_model: str = "nvidia/parakeet-tdt-0.6b-v3",
    tokenizer_dir: str | None = None,
    output_nemo_path: str | Path | None = None,
    recalibrate_bn: bool = True,
    bn_calib_samples: int = 100,
    dataset_id: str = "nolimitsxl/osusu",
    dataset_config: str = "zindi_fon",
    calib_split: str = "train",
    sample_rate: int = 16000,
    batch_size: int = 4,
    device: str | None = None,
    calib_audio_samples: Sequence[np.ndarray] | None = None,
    asr_model: Any | None = None,
) -> tuple[Any, str | None]:
    """Average weights across ``K`` checkpoints (``save_weights_only=True`` or ``.nemo``) and recalibrate BN."""
    paths = [Path(p) for p in ckpt_paths]
    if not paths:
        raise ValueError("ckpt_paths must contain at least one checkpoint path.")

    if weights is None:
        norm_weights = [1.0 / len(paths)] * len(paths)
    else:
        if len(weights) != len(paths):
            raise ValueError(f"weights length ({len(weights)}) must match ckpt_paths ({len(paths)}).")
        total_w = float(sum(weights))
        if total_w <= 0.0:
            raise ValueError("Sum of checkpoint averaging weights must be > 0.")
        norm_weights = [float(w) / total_w for w in weights]

    state_dicts = [load_ckpt_state_dict(p) for p in paths]
    if asr_model is None:
        asr_model = _build_skeleton_for_averaging(
            paths[0],
            paths[-1],
            base_model=base_model,
            tokenizer_dir=tokenizer_dir,
        )

    target_sd = asr_model.state_dict()
    merged: dict[str, torch.Tensor] = {}
    for key, target_tensor in target_sd.items():
        present = [(w, sd[key]) for w, sd in zip(norm_weights, state_dicts) if key in sd]
        if not present:
            merged[key] = target_tensor.detach().clone()
            continue
        if not target_tensor.is_floating_point() or key.endswith("num_batches_tracked"):
            merged[key] = present[-1][1].detach().to(device="cpu", dtype=target_tensor.dtype).clone()
            continue
        present_total = sum(w for w, _ in present)
        acc = torch.zeros_like(target_tensor, device="cpu", dtype=torch.float32)
        for w, t in present:
            acc.add_(t.detach().to(device="cpu", dtype=torch.float32), alpha=(w / present_total))
        merged[key] = acc.to(dtype=target_tensor.dtype).contiguous()

    asr_model.load_state_dict(merged, strict=True)
    _set_joint_fused_batch_size(asr_model, 1)

    if recalibrate_bn:
        if calib_audio_samples is not None:
            calib_wavs = [np.asarray(w, dtype=np.float32) for w in calib_audio_samples]
        else:
            ds = load_dataset(dataset_id, dataset_config, split=calib_split, streaming=True)
            ds = ds.cast_column("audio", Audio(decode=False))
            calib_wavs = []
            for sample in ds:
                try:
                    wav, _ = decode_audio_sample(sample, target_sample_rate=sample_rate)
                except Exception:
                    continue
                if wav.size == 0:
                    continue
                calib_wavs.append(wav)
                if len(calib_wavs) >= int(bn_calib_samples):
                    break
        recalibrate_batch_norm(asr_model, calib_wavs, batch_size=batch_size, device=device)
    else:
        asr_model.eval()

    saved_path: str | None = None
    if output_nemo_path is not None:
        out_p = Path(output_nemo_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        asr_model.save_to(str(out_p))
        saved_path = str(out_p)

    return asr_model, saved_path


def _build_skeleton_for_averaging(
    ckpt_a: str | Path,
    ckpt_b: str | Path,
    *,
    base_model: str,
    tokenizer_dir: str | None,
) -> Any:
    for cand in (ckpt_b, ckpt_a):
        cand_p = Path(cand)
        if cand_p.is_file() and (cand_p.suffix == ".nemo" or tarfile.is_tarfile(cand_p)):
            asr_model = ASRModel.restore_from(str(cand_p), map_location="cpu")
            if tokenizer_dir is not None:
                asr_model.change_vocabulary(new_tokenizer_dir=tokenizer_dir, new_tokenizer_type="bpe")
                _restore_tdt_loss_and_decoding(asr_model)
            return asr_model

    if os.path.exists(base_model) and str(base_model).endswith(".nemo"):
        asr_model = ASRModel.restore_from(base_model, map_location="cpu")
    else:
        asr_model = ASRModel.from_pretrained(model_name=base_model, map_location="cpu")

    if tokenizer_dir is None:
        repo_root = Path(__file__).parents[3].resolve()
        default_v512 = repo_root / "tokenizers/tokenizer_spe_unigram_v512"
        if default_v512.is_dir():
            tokenizer_dir = str(default_v512)

    if tokenizer_dir is not None:
        asr_model.change_vocabulary(new_tokenizer_dir=tokenizer_dir, new_tokenizer_type="bpe")
        _restore_tdt_loss_and_decoding(asr_model)
    return asr_model


def recalibrate_batch_norm(
    asr_model: Any,
    audio_samples: Sequence[np.ndarray],
    *,
    batch_size: int = 4,
    device: str | None = None,
) -> None:
    """Recalibrate FastConformer ``BatchNorm1d`` running stats via forward-only pass under ``no_grad()``."""
    if not audio_samples:
        return
    resolved_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    asr_model = asr_model.to(resolved_device)
    asr_model.train()

    with torch.no_grad():
        for i in range(0, len(audio_samples), max(1, int(batch_size))):
            chunk = audio_samples[i : i + max(1, int(batch_size))]
            lengths = torch.tensor([len(w) for w in chunk], dtype=torch.long)
            max_len = int(lengths.max().item())
            wavs = torch.zeros((len(chunk), max_len), dtype=torch.float32)
            for row, w in enumerate(chunk):
                wavs[row, : len(w)] = torch.as_tensor(w, dtype=torch.float32)

            wavs = wavs.to(resolved_device)
            lengths = lengths.to(resolved_device)
            processed, processed_len = asr_model.preprocessor(input_signal=wavs, length=lengths)
            asr_model.encoder(audio_signal=processed, length=processed_len)

    asr_model.eval()


def average_checkpoints(
    ckpt_a: str | Path,
    ckpt_b: str | Path,
    alpha: float = 0.5,
    base_model: str = "nvidia/parakeet-tdt-0.6b-v3",
    tokenizer_dir: str | None = None,
    output_nemo_path: str | Path | None = None,
    recalibrate_bn: bool = True,
    bn_calib_samples: int = 100,
    dataset_id: str = "nolimitsxl/osusu",
    dataset_config: str = "zindi_fon",
    calib_split: str = "train",
    sample_rate: int = 16000,
    batch_size: int = 4,
    device: str | None = None,
    calib_audio_samples: Sequence[np.ndarray] | None = None,
    asr_model: Any | None = None,
) -> tuple[Any, str | None]:
    """Interpolate weights from ``ckpt_a`` and ``ckpt_b`` and recalibrate BatchNorm statistics."""
    sd_a = load_ckpt_state_dict(ckpt_a)
    sd_b = load_ckpt_state_dict(ckpt_b)

    if asr_model is None:
        asr_model = _build_skeleton_for_averaging(
            ckpt_a,
            ckpt_b,
            base_model=base_model,
            tokenizer_dir=tokenizer_dir,
        )

    merged_sd = interpolate_state_dicts(sd_a, sd_b, asr_model.state_dict(), alpha=alpha)
    asr_model.load_state_dict(merged_sd, strict=True)
    _set_joint_fused_batch_size(asr_model, 1)

    if recalibrate_bn:
        if calib_audio_samples is not None:
            calib_wavs = [np.asarray(w, dtype=np.float32) for w in calib_audio_samples]
        else:
            ds = load_dataset(dataset_id, dataset_config, split=calib_split, streaming=True)
            ds = ds.cast_column("audio", Audio(decode=False))
            calib_wavs = []
            for sample in ds:
                try:
                    wav, _ = decode_audio_sample(sample, target_sample_rate=sample_rate)
                except Exception:
                    continue
                if wav.size == 0:
                    continue
                calib_wavs.append(wav)
                if len(calib_wavs) >= int(bn_calib_samples):
                    break
        recalibrate_batch_norm(asr_model, calib_wavs, batch_size=batch_size, device=device)
    else:
        asr_model.eval()

    saved_path: str | None = None
    if output_nemo_path is not None:
        out_p = Path(output_nemo_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        asr_model.save_to(str(out_p))
        saved_path = str(out_p)

    return asr_model, saved_path


def sweep_weight_average(
    ckpt_a: str | Path,
    ckpt_b: str | Path,
    alphas: Sequence[float] = (0.3, 0.5, 0.7, 0.85),
    *,
    base_model: str = "nvidia/parakeet-tdt-0.6b-v3",
    tokenizer_dir: str | None = None,
    recalibrate_bn: bool = True,
    bn_calib_samples: int = 100,
    dataset_id: str = "nolimitsxl/osusu",
    dataset_config: str = "zindi_fon",
    val_split: str = "validation",
    max_val_samples: int | None = None,
    sample_rate: int = 16000,
    batch_size: int = 4,
    device: str | None = None,
    calib_audio_samples: Sequence[np.ndarray] | None = None,
    val_samples: Sequence[tuple[np.ndarray, str]] | None = None,
    metrics_json_path: str | Path | None = "/tmp/metrics.json",
    tb_log_dir: str | Path | None = None,
    repo_id: str | None = None,
    push_to_hub: bool = False,
    model_prefix: str = "weight_avg",
) -> tuple[float, Any, dict[float, dict[str, float]]]:
    """Sweep ``alpha`` values on ``zindi_fon/validation``, log metrics, and return the best model."""
    if val_samples is not None:
        eval_items = [(np.asarray(w, dtype=np.float32), str(r)) for w, r in val_samples]
    else:
        val_ds = load_dataset(dataset_id, dataset_config, split=val_split, streaming=True)
        val_ds = val_ds.cast_column("audio", Audio(decode=False))
        eval_items = []
        for idx, sample in enumerate(val_ds):
            if max_val_samples is not None and idx >= int(max_val_samples):
                break
            try:
                ref = extract_transcript(sample)
                wav, _ = decode_audio_sample(sample, target_sample_rate=sample_rate)
            except Exception:
                continue
            if wav.size > 0:
                eval_items.append((wav, ref))

    if not eval_items:
        raise ValueError("No validation samples available for weight-average sweep.")

    eval_wavs = [w for w, _ in eval_items]
    eval_refs = [r for _, r in eval_items]

    results: dict[float, dict[str, float]] = {}
    best_alpha: float | None = None
    best_score = float("inf")
    best_model = None

    for step_idx, alpha in enumerate(alphas):
        model, _ = average_checkpoints(
            ckpt_a,
            ckpt_b,
            alpha=float(alpha),
            base_model=base_model,
            tokenizer_dir=tokenizer_dir,
            recalibrate_bn=recalibrate_bn,
            bn_calib_samples=bn_calib_samples,
            dataset_id=dataset_id,
            dataset_config=dataset_config,
            sample_rate=sample_rate,
            batch_size=batch_size,
            device=device,
            calib_audio_samples=calib_audio_samples,
        )

        with torch.no_grad():
            hyps = model.transcribe(eval_wavs, batch_size=batch_size, verbose=False)
        preds = [str(h.text if hasattr(h, "text") else h) for h in hyps]

        metrics = compute_all_metrics(eval_refs, preds)
        results[float(alpha)] = metrics

        tag = f"{model_prefix}_alpha_{alpha}"
        if metrics_json_path is not None:
            update_hf_metrics_json(
                model_name=tag,
                metrics={"alpha": float(alpha), **metrics},
                local_path=metrics_json_path,
                repo_id=repo_id,
                push_to_hub=push_to_hub,
            )
        if tb_log_dir is not None:
            log_metrics_to_tensorboard(tb_log_dir, metrics, step=step_idx, prefix=tag)

        cand_score = (metrics["zindi_w_wer"], metrics["wer"])
        if best_alpha is None or cand_score < (best_score, results[best_alpha]["wer"]):
            best_alpha = float(alpha)
            best_score = metrics["zindi_w_wer"]
            best_model = model

    assert best_alpha is not None and best_model is not None
    return best_alpha, best_model, results
