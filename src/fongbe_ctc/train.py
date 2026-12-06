"""OOM-safe, spike-free Kaggle 2x T4 DDP trainer for Fongbe CTC models."""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import datetime
import gc
import logging
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import lightning.pytorch as pl
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.strategies import DDPStrategy
import torch

from fongbe.callbacks.lr_fast_forward import FastForwardLRSchedulerCallback
from fongbe.callbacks.stream_callback import HFStreamCheckpointCallback, HFStreamingEpochCallback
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


class AsyncHFHubUploadCallback(pl.Callback):
    """Non-blocking rank-0 HF Hub uploader for weights-only checkpoints and TensorBoard logs."""

    def __init__(
        self,
        repo_id: str | None,
        exp_dir: str | Path,
        *,
        path_in_repo: str = "ctc",
        upload_on_val: bool = True,
        upload_every_n_val_checks: int = 1,
        upload_every_n_epochs: int = 1,
    ):
        super().__init__()
        self.repo_id = repo_id
        self.exp_dir = Path(exp_dir)
        self.path_in_repo = path_in_repo
        self.upload_on_val = bool(upload_on_val)
        self.upload_every_n_val_checks = max(1, int(upload_every_n_val_checks))
        self.upload_every_n_epochs = max(1, int(upload_every_n_epochs))
        self._val_checks = 0
        self._executor: ThreadPoolExecutor | None = None
        self._active_future: Future | None = None
        self._api = None

    def _get_api(self):
        if self._api is None:
            from huggingface_hub import HfApi

            self._api = HfApi()
        return self._api

    def _upload_sync(self) -> None:
        if not self.repo_id or not self.exp_dir.exists():
            return
        gc.collect()
        try:
            self._get_api().upload_folder(
                folder_path=str(self.exp_dir),
                repo_id=self.repo_id,
                repo_type="model",
                path_in_repo=self.path_in_repo or None,
                ignore_patterns=["*.tmp", "*-unfinished*"],
                delete_patterns=["checkpoints/*.ckpt"],
            )
            logger.info("HF Hub upload completed for '%s' -> '%s/%s'.", self.exp_dir, self.repo_id, self.path_in_repo)
        except Exception as exc:
            logger.warning("HF Hub upload skipped/failed for '%s': %s", self.exp_dir, exc)

    def _trigger_upload(self, trainer: pl.Trainer, *, blocking: bool = False) -> None:
        if not self.repo_id or not getattr(trainer, "is_global_zero", True) or not self.exp_dir.exists():
            return
        if blocking:
            if self._active_future is not None and not self._active_future.done():
                try:
                    self._active_future.result()
                except Exception:
                    pass
            self._upload_sync()
            return

        if self._active_future is not None and not self._active_future.done():
            return
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ctc-hf-upload")
        self._active_future = self._executor.submit(self._upload_sync)

    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        del pl_module
        if not self.upload_on_val or getattr(trainer, "sanity_checking", False):
            return
        self._val_checks += 1
        if self._val_checks % self.upload_every_n_val_checks == 0:
            self._trigger_upload(trainer, blocking=False)

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        del pl_module
        if (int(getattr(trainer, "current_epoch", 0)) + 1) % self.upload_every_n_epochs == 0:
            self._trigger_upload(trainer, blocking=False)

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        del pl_module
        self._trigger_upload(trainer, blocking=True)
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None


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
    max_steps: int | None = None,
    steps_per_epoch: int | None = None,
    val_check_interval: float | int = 0.5,
    limit_val_batches: int | float | None = None,
    log_every_n_steps: int = 25,
    save_top_k: int = 3,
    init_from_ckpt: str | Path | None = None,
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
        DDPStrategy(find_unused_parameters=False, timeout=datetime.timedelta(minutes=20))
        if num_devices > 1 and resolved_accel == "gpu"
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
        else parse_step_from_ckpt(init_from_ckpt)
    )

    resolved_max_steps = int(max_steps) if max_steps is not None else -1
    if resolved_max_steps <= 0 and steps_per_epoch is not None:
        resolved_max_steps = int(max_epochs) * int(steps_per_epoch)

    resolved_val_check: float | int = val_check_interval
    limit_train_batches: int | None = None
    if streaming and train_records is None:
        if steps_per_epoch is not None:
            limit_train_batches = int(steps_per_epoch) * int(accumulate_grad_batches)
            if isinstance(val_check_interval, float) and 0.0 < val_check_interval <= 1.0:
                resolved_val_check = max(1, int(round(val_check_interval * limit_train_batches)))
        elif isinstance(val_check_interval, float) and 0.0 < val_check_interval <= 1.0 and resolved_max_steps > 0:
            approx_spe = max(1, resolved_max_steps // max(1, int(max_epochs)))
            resolved_val_check = max(1, int(round(val_check_interval * approx_spe * int(accumulate_grad_batches))))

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

    if init_from_ckpt:
        load_ctc_weights_from_ckpt(lit_model, init_from_ckpt)

    ckpt_cb = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename=f"{run_name}--{{val_wer:.4f}}-{{step}}",
        monitor="val_wer",
        mode="min",
        save_weights_only=True,
        save_last=False,
        save_top_k=int(save_top_k),
    )

    callbacks: list[pl.Callback] = [
        ckpt_cb,
        LearningRateMonitor(logging_interval="step"),
    ]
    if streaming:
        callbacks.extend([HFStreamCheckpointCallback(), HFStreamingEpochCallback()])
    if resolved_resume_step > 0:
        callbacks.insert(0, FastForwardLRSchedulerCallback(resume_from_step=resolved_resume_step))
    if repo_id:
        callbacks.append(
            AsyncHFHubUploadCallback(
                repo_id=repo_id,
                exp_dir=exp_path,
                path_in_repo=path_in_repo,
                upload_on_val=upload_on_val,
            )
        )

    tb_logger = TensorBoardLogger(save_dir=str(exp_path), name="", version="")

    trainer_kwargs: dict[str, Any] = {
        "accelerator": resolved_accel,
        "devices": resolved_devices,
        "strategy": strategy,
        "precision": resolved_precision,
        "max_epochs": int(max_epochs),
        "max_steps": resolved_max_steps,
        "accumulate_grad_batches": int(accumulate_grad_batches),
        "gradient_clip_val": 1.0,
        "val_check_interval": resolved_val_check,
        "log_every_n_steps": int(log_every_n_steps),
        "num_sanity_val_steps": 0,
        "logger": tb_logger,
        "callbacks": callbacks,
    }
    if limit_train_batches is not None:
        trainer_kwargs["limit_train_batches"] = limit_train_batches
    if limit_val_batches is not None:
        trainer_kwargs["limit_val_batches"] = limit_val_batches

    trainer = Trainer(**trainer_kwargs)
    return trainer, lit_model, datamodule


def train_ctc(**kwargs: Any) -> tuple[Trainer, FongbeCTCLightningModule]:
    """Build and execute a CTC training run, returning ``(trainer, lit_model)``."""
    trainer, lit_model, datamodule = build_ctc_trainer_and_model(**kwargs)
    trainer.fit(lit_model, datamodule=datamodule)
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
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--val-check-interval", type=_parse_val_check_interval, default=0.5)
    parser.add_argument("--init-from-ckpt", default=None)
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
        max_steps=args.max_steps,
        steps_per_epoch=args.steps_per_epoch,
        val_check_interval=args.val_check_interval,
        init_from_ckpt=args.init_from_ckpt,
        resume_from_step=args.resume_from_step,
        mini_warmup_steps=args.mini_warmup_steps,
        max_duration=args.max_duration,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
