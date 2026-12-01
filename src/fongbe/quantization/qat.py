from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
from torch import nn

from fongbe.evaluation.metrics import log_metrics_to_tensorboard

logger = logging.getLogger(__name__)


def _build_qat_config(mode: str):
    """Build TorchAO QAT `prepare` config for encoder `nn.Linear` layers."""
    from torchao.quantization.qat import IntxFakeQuantizeConfig, QATConfig

    normalized = mode.strip().lower()
    if normalized == "int8_dynamic":
        return QATConfig(
            activation_config=IntxFakeQuantizeConfig(
                torch.int8, "per_token", is_symmetric=False
            ),
            weight_config=IntxFakeQuantizeConfig(
                torch.int8, "per_channel", is_symmetric=True
            ),
            step="prepare",
        )
    if normalized == "int8_weight_only":
        return QATConfig(
            activation_config=None,
            weight_config=IntxFakeQuantizeConfig(
                torch.int8, "per_channel", is_symmetric=True
            ),
            step="prepare",
        )
    raise ValueError(
        f"Unsupported QAT mode {mode!r}; expected 'int8_dynamic' or 'int8_weight_only'."
    )


def prepare_nemo_encoder_for_qat(asr_model: Any, *, mode: str = "int8_dynamic") -> Any:
    """Wrap ONLY `nn.Linear` inside `asr_model.encoder.layers.*` with TorchAO fake quantization."""
    from torchao.quantization import quantize_
    from torchao.quantization.qat.linear import FakeQuantizedLinear

    qat_cfg = _build_qat_config(mode)
    quantize_(
        asr_model,
        qat_cfg,
        filter_fn=lambda mod, fqn: (
            isinstance(mod, nn.Linear)
            and not isinstance(mod, FakeQuantizedLinear)
            and (fqn.startswith("encoder.layers.") or ".encoder.layers." in fqn)
        ),
    )
    return asr_model


def unwrap_qat_encoder_weights(asr_model: Any) -> Any:
    """Unwrap `FakeQuantizedLinear` modules back to plain `nn.Linear`, preserving QAT weights/biases."""
    from torchao.quantization.qat.linear import FakeQuantizedLinear

    def _replace_recursive(parent: nn.Module) -> None:
        for child_name, child in list(parent.named_children()):
            if isinstance(child, FakeQuantizedLinear):
                if hasattr(child, "to_linear"):
                    plain_linear = child.to_linear()
                else:
                    plain_linear = nn.Linear(
                        child.in_features,
                        child.out_features,
                        bias=child.bias is not None,
                        device=child.weight.device,
                        dtype=child.weight.dtype,
                    )
                    with torch.no_grad():
                        plain_linear.weight.copy_(child.weight)
                        if child.bias is not None and plain_linear.bias is not None:
                            plain_linear.bias.copy_(child.bias)
                setattr(parent, child_name, plain_linear)
            else:
                _replace_recursive(child)

    _replace_recursive(asr_model)
    return asr_model


def run_qat_fongbe(
    init_from_ckpt: str,
    exp_dir: str = "/tmp/osusu_qat",
    repo_id: str = "nolimitsxl/osusu-asr",
    run_name: str = "osusu_qat",
    filtered_ids_jsonl: str | None = None,
    mode: str = "int8_dynamic",
    encoder_lr: float = 1.5e-5,
    head_lr: float = 3e-5,
    warmup_steps: int = 100,
    max_epochs: int = 1,
    steps_per_epoch: int | None = 2000,
    model_name: str = "nvidia/parakeet-tdt-0.6b-v3",
    tokenizer_dir: str | None = None,
    path_in_repo: str = "qat",
    upload_every_n_epochs: int = 1,
    upload_on_val: bool = True,
    upload_every_n_val_checks: int = 1,
    smoke_test: bool = False,
) -> tuple[Any, Any]:
    """Build Stage-3 clean Fongbe QAT Trainer + FastConformer-TDT model with TorchAO fake-quantized encoder."""
    from fongbe.finetune.train_fongbe import train_fongbe

    trainer, asr_model = train_fongbe(
        model_name=model_name,
        exp_dir=exp_dir,
        repo_id=repo_id,
        stage="stage2",
        tokenizer_dir=tokenizer_dir,
        run_name=run_name,
        path_in_repo=path_in_repo,
        smoke_test=smoke_test,
        upload_every_n_epochs=upload_every_n_epochs,
        upload_on_val=upload_on_val,
        upload_every_n_val_checks=upload_every_n_val_checks,
        encoder_lr=float(encoder_lr),
        head_lr=float(head_lr),
        warmup_steps=int(warmup_steps),
        clean=True,
        filtered_ids_jsonl=filtered_ids_jsonl,
        init_from_ckpt=init_from_ckpt,
        max_epochs=max_epochs,
        steps_per_epoch=steps_per_epoch,
    )

    prepare_nemo_encoder_for_qat(asr_model, mode=mode)

    tb_dir = Path(exp_dir) / run_name / "qat_tb_logs"
    log_metrics_to_tensorboard(
        log_dir=tb_dir,
        metrics={
            "qat_encoder_lr": float(encoder_lr),
            "qat_head_lr": float(head_lr),
            "qat_warmup_steps": float(warmup_steps),
            "qat_max_epochs": float(max_epochs),
            "qat_steps_per_epoch": float(steps_per_epoch or 0),
        },
        step=0,
        prefix=f"qat/{run_name}",
    )

    return trainer, asr_model
