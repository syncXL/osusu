from __future__ import annotations

import json
import logging
from pathlib import Path
import shutil
import tarfile
import tempfile
from typing import Any, Sequence

from huggingface_hub import HfApi
import numpy as np
import torch
from torch import nn

from fongbe.quantization.calibrator import iter_hf_audio_samples

logger = logging.getLogger(__name__)


def _load_nemo_model_for_onnx(
    model_path: str | Path,
    *,
    base_nemo_model: str = "nvidia/parakeet-tdt-0.6b-v3",
    tokenizer_dir: str | Path | None = "tokenizers/tokenizer_spe_unigram_v512",
) -> Any:
    """Load a NeMo `.nemo` archive, Lightning `.ckpt`, or hub model strictly on CPU in `torch.float32`."""
    from nemo.collections.asr.models import ASRModel

    from fongbe.finetune.model import (
        _restore_tdt_loss_and_decoding,
        _set_joint_fused_batch_size,
        load_full_state_dict_from_source,
    )

    path = Path(model_path)
    if path.is_file() and (path.suffix == ".nemo" or tarfile.is_tarfile(path)):
        asr_model = ASRModel.restore_from(str(path), map_location="cpu")
    elif path.is_file() and path.suffix in (".ckpt", ".pt", ".pth"):
        base_path = Path(base_nemo_model)
        if base_path.is_file() and (base_path.suffix == ".nemo" or tarfile.is_tarfile(base_path)):
            asr_model = ASRModel.restore_from(str(base_path), map_location="cpu")
        else:
            asr_model = ASRModel.from_pretrained(model_name=str(base_nemo_model), map_location="cpu")

        if tokenizer_dir is not None and Path(tokenizer_dir).exists():
            asr_model.change_vocabulary(new_tokenizer_dir=str(tokenizer_dir), new_tokenizer_type="bpe")
            _restore_tdt_loss_and_decoding(asr_model)

        state_dict = load_full_state_dict_from_source(str(path))
        model_keys = set(asr_model.state_dict().keys())
        filtered_sd = {k: v for k, v in state_dict.items() if k in model_keys}
        if not filtered_sd:
            raise RuntimeError(f"No matching NeMo state_dict keys found in checkpoint '{path}'.")
        asr_model.load_state_dict(filtered_sd, strict=False)
    else:
        asr_model = ASRModel.from_pretrained(model_name=str(model_path), map_location="cpu")

    asr_model = asr_model.to(device="cpu", dtype=torch.float32)
    asr_model.eval()
    _set_joint_fused_batch_size(asr_model, 1)
    return asr_model


@torch.no_grad()
def _recalibrate_nemo_batch_norm(
    asr_model: Any,
    samples: Sequence[dict[str, Any] | np.ndarray],
    *,
    batch_size: int = 8,
) -> None:
    """Recalibrate NeMo encoder `_BatchNorm` running stats with frozen params and eval dropout."""
    if not samples:
        return

    for param in asr_model.parameters():
        param.requires_grad_(False)
    asr_model.eval()

    bn_modules = [
        mod for mod in asr_model.modules() if isinstance(mod, nn.modules.batchnorm._BatchNorm)
    ]
    orig_momentums = {mod: mod.momentum for mod in bn_modules}
    for mod in bn_modules:
        mod.reset_running_stats()
        mod.momentum = None
        mod.train()

    try:
        step = max(1, int(batch_size))
        for start in range(0, len(samples), step):
            chunk = samples[start : start + step]
            wavs_list: list[np.ndarray] = []
            for item in chunk:
                if isinstance(item, dict):
                    arr = item.get("array")
                    if arr is None and isinstance(item.get("audio"), dict):
                        arr = item["audio"].get("array")
                    wavs_list.append(np.asarray(arr, dtype=np.float32))
                else:
                    wavs_list.append(np.asarray(item, dtype=np.float32))
            if not wavs_list:
                continue

            lengths = torch.tensor([len(w) for w in wavs_list], dtype=torch.long)
            max_len = max(1, int(lengths.max().item()))
            wav_tensor = torch.zeros((len(wavs_list), max_len), dtype=torch.float32)
            for idx, w in enumerate(wavs_list):
                if len(w) > 0:
                    wav_tensor[idx, : len(w)] = torch.from_numpy(w)

            processed, processed_len = asr_model.preprocessor(
                input_signal=wav_tensor,
                length=lengths,
            )
            asr_model.encoder(audio_signal=processed, length=processed_len)
    finally:
        for mod, orig_momentum in orig_momentums.items():
            mod.momentum = orig_momentum
        asr_model.eval()


def _extract_vocab_pieces(asr_model: Any) -> tuple[list[str], int]:
    tokenizer = getattr(asr_model, "tokenizer", None)
    if tokenizer is None:
        raise ValueError("NeMo ASR model does not expose a `.tokenizer` attribute for vocab export.")

    base_vocab = int(tokenizer.vocab_size)
    pieces: list[str] = []
    if hasattr(tokenizer, "ids_to_tokens"):
        for idx in range(base_vocab):
            tok = tokenizer.ids_to_tokens([idx])
            piece = tok[0] if isinstance(tok, (list, tuple)) and tok else str(tok)
            pieces.append(str(piece))
    elif hasattr(tokenizer, "tokenizer") and hasattr(tokenizer.tokenizer, "id_to_piece"):
        sp = tokenizer.tokenizer
        for idx in range(base_vocab):
            pieces.append(str(sp.id_to_piece(idx)))
    else:
        raise AttributeError("Unable to extract piece strings from NeMo tokenizer.")
    return pieces, base_vocab


def _locate_exported_onnx(temp_dir: Path, stem_prefix: str) -> Path:
    exact = temp_dir / f"{stem_prefix}.onnx"
    if exact.is_file():
        return exact
    matches = sorted(temp_dir.glob(f"*{stem_prefix}*.onnx"))
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"Expected exported '{stem_prefix}.onnx' in '{temp_dir}', found {[p.name for p in temp_dir.glob('*.onnx')]}"
    )


def export_and_quantize_onnx(
    model_path: str | Path,
    output_dir: str | Path = "/tmp/onnx_parakeet",
    *,
    base_nemo_model: str = "nvidia/parakeet-tdt-0.6b-v3",
    tokenizer_dir: str | Path | None = "tokenizers/tokenizer_spe_unigram_v512",
    recalibrate_bn: bool = True,
    bn_calib_samples: int = 512,
    bn_split: str = "train",
    dataset_id: str = "nolimitsxl/osusu",
    dataset_config: str = "zindi_fon",
    eval_target_key: str = "syllables",
    batch_size: int = 8,
    push_model_to_hub: bool = False,
    repo_id: str | None = "nolimitsxl/osusu-asr",
    path_in_repo: str | None = None,
    model_name: str | None = None,
    opset_version: int | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Export a NeMo TDT model on CPU FP32, quantize its encoder to INT8 ONNX, and package config/vocab."""
    import onnx

    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "onnxruntime is required for ONNX dynamic quantization (install `onnxruntime>=1.16.1`)."
        ) from exc

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    resolved_name = model_name or out_path.name

    asr_model = _load_nemo_model_for_onnx(
        model_path,
        base_nemo_model=base_nemo_model,
        tokenizer_dir=tokenizer_dir,
    )

    pre_cfg = (asr_model.cfg.get("preprocessor") or {}) if hasattr(asr_model, "cfg") and asr_model.cfg is not None else {}
    enc_cfg = (asr_model.cfg.get("encoder") or {}) if hasattr(asr_model, "cfg") and asr_model.cfg is not None else {}
    defaults_cfg = (asr_model.cfg.get("model_defaults") or {}) if hasattr(asr_model, "cfg") and asr_model.cfg is not None else {}
    sample_rate = int(pre_cfg.get("sample_rate", 16000))

    if recalibrate_bn and bn_calib_samples > 0:
        bn_samples = iter_hf_audio_samples(
            dataset_id=dataset_id,
            dataset_config=dataset_config,
            split=bn_split,
            max_samples=int(bn_calib_samples),
            target_sr=sample_rate,
            target_key=eval_target_key,
        )
        _recalibrate_nemo_batch_norm(asr_model, bn_samples, batch_size=batch_size)

    temp_dir = Path(tempfile.mkdtemp(prefix="fongbe-onnx-export-"))
    try:
        export_kwargs: dict[str, Any] = {}
        if opset_version is not None:
            export_kwargs["onnx_opset_version"] = int(opset_version)
        asr_model.export(str(temp_dir / "model.onnx"), **export_kwargs)

        fp32_encoder = _locate_exported_onnx(temp_dir, "encoder-model")
        fp32_decoder_joint = _locate_exported_onnx(temp_dir, "decoder_joint-model")

        int8_encoder_out = out_path / "encoder-model.int8.onnx"
        quantize_dynamic(
            model_input=str(fp32_encoder),
            model_output=str(int8_encoder_out),
            op_types_to_quantize=["MatMul"],
            per_channel=True,
            weight_type=QuantType.QUInt8,
            use_external_data_format=False,
        )

        decoder_out = out_path / "decoder_joint-model.onnx"
        decoder_proto = onnx.load(str(fp32_decoder_joint), load_external_data=True)
        onnx.save_model(decoder_proto, str(decoder_out), save_as_external_data=False)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    pieces, base_vocab = _extract_vocab_pieces(asr_model)
    vocab_lines = [f"{piece} {idx}" for idx, piece in enumerate(pieces)]
    vocab_lines.append(f"<blk> {base_vocab}")
    (out_path / "vocab.txt").write_text("\n".join(vocab_lines) + "\n", encoding="utf-8")

    durations = [int(d) for d in defaults_cfg.get("tdt_durations", [0, 1, 2, 3, 4])]
    config_data = {
        "model_type": "nemo-conformer-tdt",
        "features_size": int(pre_cfg.get("features", 128)),
        "subsampling_factor": int(enc_cfg.get("subsampling_factor", 8)),
        "sample_rate": sample_rate,
        "window_size": float(pre_cfg.get("window_size", 0.025)),
        "window_stride": float(pre_cfg.get("window_stride", 0.01)),
        "n_fft": int(pre_cfg.get("n_fft", 512)),
        "preemph": float(pre_cfg.get("preemph", 0.97)),
        "normalize": str(pre_cfg.get("normalize", "per_feature")),
        "pad_to": int(pre_cfg.get("pad_to", 16)),
        "log_zero_guard_value": float(pre_cfg.get("log_zero_guard_value", 2.0**-24)),
        "durations": durations,
        "blank_token": "<blk>",
        "blank_token_id": int(base_vocab),
        "vocab_size": int(base_vocab + 1),
    }
    (out_path / "config.json").write_text(
        json.dumps(config_data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    total_bytes = sum(f.stat().st_size for f in out_path.rglob("*") if f.is_file())
    size_mb_decimal = float(total_bytes / 1e6)

    if push_model_to_hub:
        if not repo_id:
            raise ValueError("repo_id must be provided when push_model_to_hub=True.")
        HfApi().upload_folder(
            folder_path=str(out_path),
            repo_id=repo_id,
            repo_type="model",
            path_in_repo=path_in_repo or f"onnx/{resolved_name}",
        )

    info = {
        "output_dir": str(out_path),
        "encoder_onnx": str(int8_encoder_out),
        "decoder_joint_onnx": str(decoder_out),
        "vocab_txt": str(out_path / "vocab.txt"),
        "config_json": str(out_path / "config.json"),
        "size_bytes": int(total_bytes),
        "size_mb_decimal": size_mb_decimal,
        "frugality_size_ok": bool(size_mb_decimal <= 1000.0),
        "recalibrate_bn": bool(recalibrate_bn),
        "bn_calib_samples": int(bn_calib_samples) if recalibrate_bn else 0,
        "features_size": int(config_data["features_size"]),
        "vocab_size": int(config_data["vocab_size"]),
    }
    return out_path, info
