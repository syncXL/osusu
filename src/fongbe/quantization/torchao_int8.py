from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

from huggingface_hub import HfApi
import torch
from torch import nn
from transformers import AutoModelForTDT, TorchAoConfig
from transformers.quantizers.quantizer_torchao import TorchAoHfQuantizer

logger = logging.getLogger(__name__)

DEFAULT_TORCHAO_MODULES_TO_NOT_CONVERT: tuple[str, ...] = (
    "encoder.subsampling",
    "decoder",
    "joint",
    "encoder_projector",
)


def _build_torchao_config(mode: str):
    """Build a torchao INT8 quantization config for `mode`."""
    from torchao.quantization import (
        Int8DynamicActivationInt8WeightConfig,
        Int8WeightOnlyConfig,
    )

    normalized = mode.strip().lower()
    if normalized == "int8_dynamic":
        try:
            return Int8DynamicActivationInt8WeightConfig(version=2)
        except TypeError:
            return Int8DynamicActivationInt8WeightConfig()
    if normalized == "int8_weight_only":
        try:
            return Int8WeightOnlyConfig(version=2)
        except TypeError:
            return Int8WeightOnlyConfig()
    raise ValueError(
        f"Unsupported torchao INT8 mode {mode!r}; expected 'int8_dynamic' or 'int8_weight_only'."
    )


def _should_quantize_encoder_linear(
    module: nn.Module,
    fqn: str,
    modules_to_not_convert: tuple[str, ...],
) -> bool:
    """Return True only for nn.Linear layers inside encoder.layers.* outside excluded prefixes."""
    if not isinstance(module, nn.Linear):
        return False
    if any(fqn == prefix or fqn.startswith(prefix + ".") for prefix in modules_to_not_convert):
        return False
    return fqn.startswith("encoder.layers.") or ".encoder.layers." in fqn


def _verify_quantized_reload(out_path: Path, had_quantized_layers: bool) -> None:
    """Verify saved TorchAO artifact reloads cleanly without decompressing quantized weights to FP32."""
    reloaded = AutoModelForTDT.from_pretrained(str(out_path), local_files_only=True)
    if not had_quantized_layers:
        return

    found_quantized = False
    for name, mod in reloaded.named_modules():
        if isinstance(mod, nn.Linear) and (name.startswith("encoder.layers.") or ".encoder.layers." in name):
            w = mod.weight
            # Plain nn.Parameter(torch.Tensor) means weights decompressed to standard float tensors.
            if (type(w) not in (torch.Tensor, nn.Parameter)) or (
                isinstance(w, nn.Parameter) and type(w.data) is not torch.Tensor
            ):
                found_quantized = True
                break

    if not found_quantized:
        raise RuntimeError(
            f"Reloaded model from '{out_path}' appears to have decompressed encoder weights back to FP32."
        )


def quantize_parakeet_torchao(
    model: nn.Module,
    processor: Any,
    output_dir: str | Path,
    *,
    mode: str = "int8_dynamic",
    modules_to_not_convert: Sequence[str] = DEFAULT_TORCHAO_MODULES_TO_NOT_CONVERT,
    push_to_hub: bool = False,
    hub_repo_id: str | None = None,
    path_in_repo: str | None = None,
) -> tuple[nn.Module, Path, float]:
    """Quantize Parakeet encoder `nn.Linear` layers via TorchAO INT8 and save as HF `TorchAoConfig`."""
    from torchao.quantization import quantize_

    excluded = tuple(modules_to_not_convert)
    quant_cfg = _build_torchao_config(mode)

    quantized_names = [
        name
        for name, mod in model.named_modules()
        if _should_quantize_encoder_linear(mod, name, excluded)
    ]

    quantize_(
        model,
        quant_cfg,
        filter_fn=lambda mod, fqn: _should_quantize_encoder_linear(mod, fqn, excluded),
    )

    tao_cfg = TorchAoConfig(quant_cfg, modules_to_not_convert=list(excluded))
    model.config.quantization_config = tao_cfg
    # Attach TorchAoHfQuantizer so save_pretrained flattens TorchAO tensor subclasses into safetensors.
    model.hf_quantizer = TorchAoHfQuantizer(tao_cfg)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    try:
        model.save_pretrained(str(out_path), safe_serialization=True)
    except Exception as exc:
        logger.warning(
            "safe_serialization=True failed for TorchAO checkpoint (%s); falling back to safe_serialization=False.",
            exc,
        )
        model.save_pretrained(str(out_path), safe_serialization=False)

    if processor is not None:
        processor.save_pretrained(str(out_path))

    total_bytes = sum(f.stat().st_size for f in out_path.rglob("*") if f.is_file())
    size_mb_decimal = float(total_bytes / 1e6)

    _verify_quantized_reload(out_path, had_quantized_layers=bool(quantized_names))

    if push_to_hub:
        if not hub_repo_id:
            raise ValueError("hub_repo_id must be provided when push_to_hub=True.")
        upload_kwargs: dict[str, Any] = {
            "folder_path": str(out_path),
            "repo_id": hub_repo_id,
            "repo_type": "model",
        }
        if path_in_repo:
            upload_kwargs["path_in_repo"] = path_in_repo
        HfApi().upload_folder(**upload_kwargs)

    return model, out_path, size_mb_decimal
