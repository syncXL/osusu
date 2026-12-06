import datetime
import os
from pathlib import Path
import re

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import hydra
from omegaconf import OmegaConf
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from nemo.utils.exp_manager import exp_manager
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    checkpoint_wrapper,
)

from fongbe import callbacks as f_call
from fongbe.finetune import recipe as fine_tune_fongbe
from fongbe.finetune.model import setup_model_for_training

FastForwardLRSchedulerCallback = f_call.FastForwardLRSchedulerCallback


def parse_step_from_ckpt(ckpt_path: str | Path | None) -> int:
    """Extract ``step=<N>`` from a checkpoint filename, returning ``0`` if absent."""
    if not ckpt_path:
        return 0
    match = re.search(r"step=(\d+)", Path(str(ckpt_path)).name)
    return int(match.group(1)) if match else 0


def enable_gradient_checkpointing(asr_model):
    for i, layer in enumerate(asr_model.encoder.layers):
        asr_model.encoder.layers[i] = checkpoint_wrapper(
            layer,
            checkpoint_impl=CheckpointImpl.NO_REENTRANT,
        )


def resolve_head_lr(
    stage: str,
    encoder_lr: float,
    head_lr: float | None,
    *,
    clean: bool = False,
) -> float | None:
    """Resolve effective head LR; returns None when uniform LR should be used."""
    if head_lr is not None:
        resolved = float(head_lr)
        return None if resolved == float(encoder_lr) else resolved
    if clean:
        return None if float(encoder_lr) == 1e-4 else 1e-4
    return 5e-4 if stage == "stage1" else None


def _resolve_checkpoint_dirpath(trainer: Trainer, exp_dir: str) -> str:
    for cb in getattr(trainer, "callbacks", []) or []:
        dirpath = getattr(cb, "dirpath", None)
        if dirpath:
            return str(dirpath)
    return str(Path(exp_dir) / "checkpoints")


def train_fongbe(
    model_name: str,
    exp_dir: str,
    repo_id: str,
    stage: str = "stage2",
    tokenizer_dir: str | None = None,
    run_name: str | None = None,
    path_in_repo: str = "",
    smoke_test: bool = False,
    upload_every_n_epochs: int = 1,
    upload_on_val: bool = True,
    upload_every_n_val_checks: int = 1,
    encoder_lr: float | None = None,
    head_lr: float | None = None,
    warmup_steps: int | None = None,
    min_lr: float | None = None,
    freeze_encoder_steps: int = 0,
    save_top_k: int = 3,
    save_weights_only: bool = True,
    save_last: bool = True,
    outlier_sigma: float | None = None,
    outlier_calib_size: int = 512,
    init_encoder_from: str | None = None,
    clean: bool = False,
    filtered_ids_jsonl: str | None = None,
    init_from_ckpt: str | None = None,
    resume_from_step: int | None = None,
    max_epochs: int | None = None,
    steps_per_epoch: int | None = None,
):
    cfg_kwargs: dict = {
        "run_name": run_name,
        "model_name": model_name,
        "exp_dir": exp_dir,
        "stage": stage,
        "tokenizer_dir": tokenizer_dir,
        "smoke_test": smoke_test,
        "encoder_lr": encoder_lr,
        "warmup_steps": warmup_steps,
        "save_top_k": save_top_k,
        "save_weights_only": save_weights_only,
        "save_last": save_last,
    }
    if min_lr is not None:
        cfg_kwargs["min_lr"] = min_lr
    if outlier_sigma is not None:
        cfg_kwargs["outlier_sigma"] = outlier_sigma
    if clean:
        cfg_kwargs["clean"] = True
    if filtered_ids_jsonl is not None:
        cfg_kwargs["filtered_ids_jsonl"] = filtered_ids_jsonl
    if max_epochs is not None:
        cfg_kwargs["max_epochs"] = max_epochs
    if steps_per_epoch is not None:
        cfg_kwargs["steps_per_epoch"] = steps_per_epoch
    config = fine_tune_fongbe.load_fongbe_cfg(**cfg_kwargs)
    if run_name:
        config.name = run_name
        config.exp_manager.name = run_name
        config.exp_manager.checkpoint_callback_params.filename = (
            f"{run_name}--{{val_wer:.4f}}-{{step}}"
        )
    trainer_kwargs = OmegaConf.to_container(config.trainer, resolve=True)
    freeze_steps = max(0, int(freeze_encoder_steps))
    if isinstance(trainer_kwargs.get("strategy"), dict):
        strategy_kwargs = {"timeout": datetime.timedelta(minutes=20)}
        if freeze_steps > 0:
            strategy_kwargs["find_unused_parameters"] = True
        trainer_kwargs["strategy"] = hydra.utils.instantiate(
            config.trainer.strategy,
            **strategy_kwargs,
        )

    callbacks = [
        f_call.HFStreamCheckpointCallback(),
        f_call.HFStreamingEpochCallback(),
    ]
    resolved_resume_step = (
        max(0, int(resume_from_step))
        if resume_from_step is not None
        else parse_step_from_ckpt(init_from_ckpt)
    )
    if resolved_resume_step > 0:
        callbacks.append(f_call.FastForwardLRSchedulerCallback(resume_from_step=resolved_resume_step))
    if freeze_steps > 0:
        callbacks.append(f_call.EncoderFreezeWarmupCallback(freeze_steps=freeze_steps))
    trainer = Trainer(**trainer_kwargs, callbacks=callbacks)
    exp_manager(trainer, config.exp_manager)

    # Keep only 1 full checkpoint (last.ckpt, with optimizer states) for 12h resumption,
    # while exp_manager keeps up to save_top_k=3 weights-only checkpoints (~2.4 GB each).
    if save_last and save_weights_only:
        trainer.callbacks.append(
            ModelCheckpoint(
                dirpath=_resolve_checkpoint_dirpath(trainer, exp_dir),
                filename="last",
                monitor=None,
                save_top_k=1,
                save_last=False,
                save_weights_only=False,
                enable_version_counter=False,
                save_on_train_epoch_end=False,
            )
        )

    # Must come AFTER exp_manager so NeMoModelCheckpoint saves & frees RAM first
    trainer.callbacks.append(
        f_call.HFHubUploadCallback(
            repo_id=repo_id,
            exp_dir=exp_dir,
            path_in_repo=path_in_repo or ("stage3_clean" if clean else stage),
            upload_every_n_epochs=upload_every_n_epochs,
            upload_on_val=upload_on_val,
            upload_every_n_val_checks=upload_every_n_val_checks,
        )
    )

    resolved_head_lr = resolve_head_lr(
        stage=stage,
        encoder_lr=float(config.model.optim.lr),
        head_lr=head_lr,
        clean=clean,
    )
    setup_kwargs = {"trainer": trainer, "head_lr": resolved_head_lr}
    if init_encoder_from is not None:
        setup_kwargs["init_encoder_from"] = init_encoder_from
    if init_from_ckpt is not None:
        setup_kwargs["init_from_ckpt"] = init_from_ckpt
    if clean:
        setup_kwargs["clean"] = True
    if filtered_ids_jsonl is not None:
        setup_kwargs["filtered_ids_jsonl"] = filtered_ids_jsonl
    if outlier_calib_size != 512:
        setup_kwargs["outlier_calib_size"] = int(outlier_calib_size)
    asr_model = setup_model_for_training(config, **setup_kwargs)
    enable_gradient_checkpointing(asr_model)

    return trainer, asr_model
