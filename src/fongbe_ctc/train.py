"""OOM-safe, spike-free Kaggle 2x T4 DDP trainer for Fongbe CTC models."""

from __future__ import annotations

import argparse
import datetime
import logging
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

import lightning.pytorch as pl
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.strategies import DDPStrategy
import torch

from fongbe.callbacks.lr_fast_forward import FastForwardLRSchedulerCallback
from fongbe.callbacks.stream_callback import HFStreamCheckpointCallback, HFStreamingEpochCallback
from fongbe_ctc.callbacks import (
    AsyncHFHubUploadCallback,
    HFCheckpointSyncCallback,
    PlainTextLoggingCallback,
    StepLastModelCheckpoint,
    _format_elapsed,
)
from fongbe_ctc.data import FongbeCTCDataModule
from fongbe_ctc.model import FongbeCTCLightningModule

logger = logging.getLogger(__name__)


def parse_step_from_ckpt(ckpt_path: str | Path | None) -> int:
    """Auto-parse ``step=<N>`` from a checkpoint filename, returning ``0`` if absent."""
    if not ckpt_path:
        return 0
    match = re.search(r"step=(\d+)", Path(str(ckpt_path)).name)
    return int(match.group(1)) if match else 0


def load_ctc_weights_from_ckpt(
    pl_module: FongbeCTCLightningModule,
    ckpt_path: str | Path,
) -> tuple[list[str], list[str]]:
    """Load model weights from a ``save_weights_only=True`` or full ``.ckpt`` without optimizer state."""
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: '{path}'")
    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    sd = payload["state_dict"] if isinstance(payload, Mapping) and "state_dict" in payload else payload
    if not isinstance(sd, Mapping):
        raise ValueError(f"Invalid checkpoint state_dict format in '{path}'.")

    target_keys = set(pl_module.state_dict().keys())
    cleaned: dict[str, torch.Tensor] = {}
    for key, val in sd.items():
        cand = str(key)
        if cand.startswith("module."):
            cand = cand[len("module.") :]
        if cand in target_keys:
            cleaned[cand] = val
        elif f"model.{cand}" in target_keys:
            cleaned[f"model.{cand}"] = val
        elif cand.startswith("model.") and cand[len("model.") :] in target_keys:
            cleaned[cand[len("model.") :]] = val
        else:
            cleaned[cand] = val

    incompatible = pl_module.load_state_dict(cleaned, strict=False)
    logger.info(
        "Loaded CTC weights from '%s' (missing=%d, unexpected=%d).",
        path,
        len(incompatible.missing_keys),
        len(incompatible.unexpected_keys),
    )
    return list(incompatible.missing_keys), list(incompatible.unexpected_keys)


def compute_batches_per_epoch(
    *,
    dataset_size: int | None = None,
    dataset_hours: float | None = None,
    batch_size: int = 4,
    world_size: int = 1,
    avg_sample_duration: float = 9.0,
) -> int | None:
    """Compute per-rank micro-batches per virtual epoch from sample count or total audio hours."""
    if dataset_size is not None:
        total_samples = max(1, int(dataset_size))
    elif dataset_hours is not None:
        total_samples = max(1, int(round((float(dataset_hours) * 3600.0) / max(0.5, float(avg_sample_duration)))))
    else:
        return None
    global_micro_batch = max(1, int(batch_size)) * max(1, int(world_size))
    return max(1, total_samples // global_micro_batch)


def build_ctc_trainer_and_model(
    *,
    vocab_dir: str | Path,
    exp_dir: str | Path = "/tmp/fongbe_ctc",
    run_name: str = "w2v-bert-2.0-fongbe-ctc",
    repo_id: str | None = "nolimitsxl/osusu-asr",
    path_in_repo: str = "ctc",
    model_name: str = "facebook/w2v-bert-2.0",
    model_family: str = "auto",
    model: torch.nn.Module | None = None,
    dataset_id: str = "nolimitsxl/fongbe-zindi",
    dataset_config: str | None = None,
    train_split: str = "train",
    val_split: str = "validation",
    filtered_ids_jsonl: str | Path | None = None,
    streaming: bool = False,
    batch_size: int = 4,
    val_batch_size: int | None = None,
    accumulate_grad_batches: int = 8,
    num_workers: int = 2,
    lr: float = 5e-5,
    weight_decay: float = 1e-3,
    warmup_ratio: float = 0.10,
    hold_ratio: float = 0.40,
    final_lr_scale: float = 0.05,
    mask_time_prob: float = 0.05,
    mask_feature_prob: float = 0.0,
    gradient_checkpointing: bool = True,
    freeze_feature_encoder: bool = False,
    use_8bit_adam: bool = False,
    max_epochs: int = 10,
    num_epochs: int | None = None,
    max_steps: int | None = None,
    batches_per_epoch: int | None = None,
    steps_per_epoch: int | None = None,
    dataset_size: int | None = None,
    dataset_hours: float | None = None,
    avg_sample_duration: float = 9.0,
    val_check_interval: float | int = 0.25,
    limit_val_batches: int | float | None = 200,
    log_every_n_steps: int = 50,
    enable_progress_bar: bool | None = None,
    save_top_k: int = 2,
    save_last: bool = True,
    save_weights_only: bool = False,
    init_from_ckpt: str | Path | None = None,
    ckpt_path: str | Path | None = None,
    resume_from_step: int | None = None,
    mini_warmup_steps: int = 100,
    min_duration: float = 0.3,
    max_duration: float = 45.0,
    seed: int = 42,
    accelerator: str | None = None,
    devices: int | str | None = None,
    precision: str | None = None,
    upload_on_val: bool = True,
    local_files_only: bool = False,
    train_records: Sequence[Mapping[str, Any]] | None = None,
    val_records: Sequence[Mapping[str, Any]] | None = None,
    load_dataset_fn: Any = None,
) -> tuple[Trainer, FongbeCTCLightningModule, FongbeCTCDataModule]:
    """Construct Kaggle 2x T4 DDP-ready Trainer, FongbeCTCLightningModule, and DataModule."""
    pl.seed_everything(int(seed), workers=True)
    exp_path = Path(exp_dir)
    exp_path.mkdir(parents=True, exist_ok=True)
    ckpt_dir = exp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    has_cuda = torch.cuda.is_available() and accelerator != "cpu"
    resolved_accel = accelerator or ("gpu" if has_cuda else "cpu")
    if devices is None:
        resolved_devices: int | str = torch.cuda.device_count() if has_cuda else 1
    else:
        resolved_devices = devices
    num_devices = (
        int(resolved_devices)
        if isinstance(resolved_devices, int)
        else (torch.cuda.device_count() if has_cuda else 1)
    )
    resolved_precision = precision or ("16-mixed" if resolved_accel == "gpu" else "32-true")
    strategy: Any = (
        DDPStrategy(find_unused_parameters=True, timeout=datetime.timedelta(minutes=20))
        if num_devices > 1 and resolved_accel in {"gpu", "cpu"}
        else "auto"
    )

    dm_kwargs: dict[str, Any] = {
        "vocab_dir": vocab_dir,
        "model_name": model_name,
        "model_family": model_family,
        "dataset_id": dataset_id,
        "dataset_config": dataset_config,
        "train_split": train_split,
        "val_split": val_split,
        "filtered_ids_jsonl": filtered_ids_jsonl,
        "batch_size": int(batch_size),
        "val_batch_size": val_batch_size,
        "num_workers": int(num_workers),
        "min_duration": float(min_duration),
        "max_duration": float(max_duration),
        "streaming": bool(streaming),
        "seed": int(seed),
        "local_files_only": local_files_only,
        "train_records": train_records,
        "val_records": val_records,
    }
    if load_dataset_fn is not None:
        dm_kwargs["load_dataset_fn"] = load_dataset_fn
    datamodule = FongbeCTCDataModule(**dm_kwargs)

    resolved_resume_step = (
        max(0, int(resume_from_step))
        if resume_from_step is not None
        else (parse_step_from_ckpt(init_from_ckpt) if ckpt_path is None else 0)
    )

    resolved_epochs = max(1, int(num_epochs if num_epochs is not None else max_epochs))
    resolved_batches_per_epoch = (
        max(1, int(batches_per_epoch))
        if batches_per_epoch is not None
        else compute_batches_per_epoch(
            dataset_size=dataset_size,
            dataset_hours=dataset_hours,
            batch_size=int(batch_size),
            world_size=max(1, num_devices),
            avg_sample_duration=avg_sample_duration,
        )
    )
    resolved_steps_per_epoch: int | None = None
    if steps_per_epoch is not None:
        resolved_steps_per_epoch = max(1, int(steps_per_epoch))
        if resolved_batches_per_epoch is None:
            resolved_batches_per_epoch = resolved_steps_per_epoch * max(1, int(accumulate_grad_batches))
    elif resolved_batches_per_epoch is not None:
        resolved_steps_per_epoch = max(1, resolved_batches_per_epoch // max(1, int(accumulate_grad_batches)))

    resolved_max_steps = int(max_steps) if max_steps is not None else -1
    if resolved_max_steps <= 0 and resolved_steps_per_epoch is not None:
        resolved_max_steps = resolved_epochs * resolved_steps_per_epoch

    limit_train_batches: int | None = None
    if streaming and train_records is None and resolved_steps_per_epoch is not None:
        limit_train_batches = int(resolved_steps_per_epoch) * max(1, int(accumulate_grad_batches))
    elif batches_per_epoch is not None and resolved_steps_per_epoch is not None:
        limit_train_batches = int(resolved_steps_per_epoch) * max(1, int(accumulate_grad_batches))

    resolved_val_check: float | int = val_check_interval
    if isinstance(val_check_interval, float) and 0.0 < val_check_interval <= 1.0:
        basis_batches = limit_train_batches if limit_train_batches is not None else resolved_batches_per_epoch
        if basis_batches is not None:
            if abs(val_check_interval - 0.25) < 1e-9:
                resolved_val_check = max(1, int(basis_batches) // 4)
            else:
                resolved_val_check = max(1, int(round(val_check_interval * int(basis_batches))))
        elif streaming and train_records is None and resolved_max_steps > 0:
            approx_spe = max(1, resolved_max_steps // resolved_epochs)
            resolved_val_check = max(1, int(round(val_check_interval * approx_spe * max(1, int(accumulate_grad_batches)))))

    lit_model = FongbeCTCLightningModule(
        tokenizer=datamodule.tokenizer,
        model=model,
        model_name=model_name,
        model_family=model_family,
        lr=float(lr),
        weight_decay=float(weight_decay),
        warmup_ratio=float(warmup_ratio),
        hold_ratio=float(hold_ratio),
        final_lr_scale=float(final_lr_scale),
        total_steps=resolved_max_steps if resolved_max_steps > 0 else None,
        resume_from_step=resolved_resume_step,
        mini_warmup_steps=int(mini_warmup_steps),
        mask_time_prob=float(mask_time_prob),
        mask_feature_prob=float(mask_feature_prob),
        gradient_checkpointing=bool(gradient_checkpointing),
        freeze_feature_encoder=bool(freeze_feature_encoder),
        use_8bit_adam=bool(use_8bit_adam),
        local_files_only=local_files_only,
    )

    if init_from_ckpt and ckpt_path is None:
        load_ctc_weights_from_ckpt(lit_model, init_from_ckpt)

    ckpt_cb = StepLastModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename=f"{run_name}--{{val_wer:.4f}}-{{step}}",
        monitor="val_wer",
        mode="min",
        save_weights_only=bool(save_weights_only),
        save_last=bool(save_last),
        save_top_k=int(save_top_k),
        save_on_train_epoch_end=False,
        enable_version_counter=False,
    )

    callbacks: list[pl.Callback] = [
        ckpt_cb,
        LearningRateMonitor(logging_interval="step"),
        PlainTextLoggingCallback(log_every_n_steps=int(log_every_n_steps)),
    ]
    if streaming:
        callbacks.extend([HFStreamCheckpointCallback(), HFStreamingEpochCallback()])
    if resolved_resume_step > 0:
        callbacks.insert(0, FastForwardLRSchedulerCallback(resume_from_step=resolved_resume_step))

    tb_logger = TensorBoardLogger(save_dir=str(exp_path), name="", version="")
    resolved_progress_bar = bool(enable_progress_bar) if enable_progress_bar is not None else False

    trainer_kwargs: dict[str, Any] = {
        "accelerator": resolved_accel,
        "devices": resolved_devices,
        "strategy": strategy,
        "precision": resolved_precision,
        "max_epochs": resolved_epochs,
        "max_steps": resolved_max_steps,
        "accumulate_grad_batches": int(accumulate_grad_batches),
        "gradient_clip_val": 1.0,
        "val_check_interval": resolved_val_check,
        "log_every_n_steps": int(log_every_n_steps),
        "enable_progress_bar": resolved_progress_bar,
        "num_sanity_val_steps": 0,
        "logger": tb_logger,
        "callbacks": callbacks,
    }
    if limit_train_batches is not None:
        trainer_kwargs["limit_train_batches"] = limit_train_batches
    if limit_val_batches is not None:
        trainer_kwargs["limit_val_batches"] = limit_val_batches

    trainer = Trainer(**trainer_kwargs)
    # Append after Trainer.__init__ so Lightning's _reorder_callbacks does not move ModelCheckpoint after the uploader.
    if repo_id and isinstance(getattr(trainer, "callbacks", None), list):
        trainer.callbacks.append(
            HFCheckpointSyncCallback(
                repo_id=repo_id,
                exp_dir=exp_path,
                path_in_repo=path_in_repo,
                upload_on_val=upload_on_val,
            )
        )
    return trainer, lit_model, datamodule


def train_ctc(*, ckpt_path: str | Path | None = None, **kwargs: Any) -> tuple[Trainer, FongbeCTCLightningModule]:
    """Build and execute a CTC training run, returning ``(trainer, lit_model)``."""
    trainer, lit_model, datamodule = build_ctc_trainer_and_model(ckpt_path=ckpt_path, **kwargs)
    resolved_ckpt_path = str(ckpt_path) if ckpt_path else None
    if resolved_ckpt_path:
        payload = torch.load(resolved_ckpt_path, map_location="cpu", weights_only=False)
        has_opt_state = isinstance(payload, Mapping) and bool(payload.get("optimizer_states"))
        if not has_opt_state:
            logger.warning(
                "Checkpoint '%s' lacks optimizer_states (weights-only); loading weights + fast-forwarding step.",
                resolved_ckpt_path,
            )
            load_ctc_weights_from_ckpt(lit_model, resolved_ckpt_path)
            step = parse_step_from_ckpt(resolved_ckpt_path)
            if step > 0:
                lit_model.resume_from_step = step
                if isinstance(getattr(trainer, "callbacks", None), list) and not any(
                    isinstance(cb, FastForwardLRSchedulerCallback) for cb in trainer.callbacks
                ):
                    trainer.callbacks.insert(0, FastForwardLRSchedulerCallback(resume_from_step=step))
            resolved_ckpt_path = None
    trainer.fit(lit_model, datamodule=datamodule, ckpt_path=resolved_ckpt_path)
    return trainer, lit_model


def _parse_val_check_interval(value: str) -> float | int:
    val = float(value)
    if val > 1.0:
        return int(val) if val.is_integer() else val
    return val


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Kaggle 2x T4 DDP trainer for Fongbe CTC models.")
    parser.add_argument("--vocab-dir", required=True, help="Directory with vocab.json & saved tokenizer/processor.")
    parser.add_argument("--exp-dir", default="/tmp/fongbe_ctc", help="Experiment directory for ckpts & TensorBoard.")
    parser.add_argument("--run-name", default="w2v-bert-2.0-fongbe-ctc")
    parser.add_argument("--repo-id", default=None, help="Optional HF Hub repo ID for periodic non-blocking uploads.")
    parser.add_argument("--path-in-repo", default="ctc")
    parser.add_argument("--model-name", default="facebook/w2v-bert-2.0")
    parser.add_argument("--model-family", default="auto", choices=("auto", "w2v-bert", "omniasr"))
    parser.add_argument("--dataset-id", default="nolimitsxl/fongbe-zindi")
    parser.add_argument("--dataset-config", default=None)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="validation")
    parser.add_argument("--filtered-ids-jsonl", default=None)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulate-grad-batches", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--warmup-ratio", type=float, default=0.10)
    parser.add_argument("--hold-ratio", type=float, default=0.40)
    parser.add_argument("--final-lr-scale", type=float, default=0.05)
    parser.add_argument("--mask-time-prob", type=float, default=0.05)
    parser.add_argument("--mask-feature-prob", type=float, default=0.0)
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--freeze-feature-encoder", action="store_true")
    parser.add_argument("--use-8bit-adam", action="store_true")
    parser.add_argument("--max-epochs", type=int, default=10)
    parser.add_argument("--num-epochs", type=int, default=None, help="Alias for --max-epochs in step-driven loops.")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batches-per-epoch", type=int, default=None)
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--dataset-size", type=int, default=None, help="Total training utterances for batches_per_epoch.")
    parser.add_argument("--dataset-hours", type=float, default=None, help="Total training hours for batches_per_epoch.")
    parser.add_argument("--avg-sample-duration", type=float, default=9.0)
    parser.add_argument("--val-check-interval", type=_parse_val_check_interval, default=0.25)
    parser.add_argument("--limit-val-batches", type=int, default=200)
    parser.add_argument("--log-every-n-steps", type=int, default=50)
    parser.add_argument("--save-top-k", type=int, default=2)
    parser.add_argument("--no-save-last", action="store_true")
    parser.add_argument("--save-weights-only", action="store_true")
    parser.add_argument("--no-progress-bar", action="store_true", help="Disable tqdm progress bar (disabled by default).")
    parser.add_argument("--progress-bar", action="store_true", help="Enable interactive progress bar when attached to a TTY.")
    parser.add_argument("--init-from-ckpt", default=None)
    parser.add_argument("--ckpt-path", default=None, help="Full .ckpt path (e.g. last.ckpt) to resume training cleanly.")
    parser.add_argument("--resume-from-step", type=int, default=None)
    parser.add_argument("--mini-warmup-steps", type=int, default=100)
    parser.add_argument("--max-duration", type=float, default=45.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    train_ctc(
        vocab_dir=args.vocab_dir,
        exp_dir=args.exp_dir,
        run_name=args.run_name,
        repo_id=args.repo_id,
        path_in_repo=args.path_in_repo,
        model_name=args.model_name,
        model_family=args.model_family,
        dataset_id=args.dataset_id,
        dataset_config=args.dataset_config,
        train_split=args.train_split,
        val_split=args.val_split,
        filtered_ids_jsonl=args.filtered_ids_jsonl,
        streaming=args.streaming,
        batch_size=args.batch_size,
        accumulate_grad_batches=args.accumulate_grad_batches,
        num_workers=args.num_workers,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        hold_ratio=args.hold_ratio,
        final_lr_scale=args.final_lr_scale,
        mask_time_prob=args.mask_time_prob,
        mask_feature_prob=args.mask_feature_prob,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        freeze_feature_encoder=args.freeze_feature_encoder,
        use_8bit_adam=args.use_8bit_adam,
        max_epochs=args.max_epochs,
        num_epochs=args.num_epochs,
        max_steps=args.max_steps,
        batches_per_epoch=args.batches_per_epoch,
        steps_per_epoch=args.steps_per_epoch,
        dataset_size=args.dataset_size,
        dataset_hours=args.dataset_hours,
        avg_sample_duration=args.avg_sample_duration,
        val_check_interval=args.val_check_interval,
        limit_val_batches=args.limit_val_batches,
        log_every_n_steps=args.log_every_n_steps,
        save_top_k=args.save_top_k,
        save_last=not args.no_save_last,
        save_weights_only=args.save_weights_only,
        enable_progress_bar=False if args.no_progress_bar else (bool(sys.stdout.isatty()) if args.progress_bar else False),
        init_from_ckpt=args.init_from_ckpt,
        ckpt_path=args.ckpt_path,
        resume_from_step=args.resume_from_step,
        mini_warmup_steps=args.mini_warmup_steps,
        max_duration=args.max_duration,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
