"""PyTorch Lightning callbacks for plain-text Kaggle logging and HF Hub checkpoint syncing."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import gc
import logging
from pathlib import Path
import time
from typing import Any, Mapping

import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
import torch

logger = logging.getLogger(__name__)


def _format_elapsed(seconds: float) -> str:
    total_sec = max(0, int(round(seconds)))
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h{minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


class PlainTextLoggingCallback(pl.Callback):
    """Print clean plain-text training and validation status lines on rank 0 (no ANSI codes)."""

    def __init__(self, log_every_n_steps: int = 50):
        super().__init__()
        self.log_every_n_steps = max(1, int(log_every_n_steps))
        self._start_time = time.perf_counter()
        self._last_logged_step = -1

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        del trainer, pl_module
        self._start_time = time.perf_counter()

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        del pl_module, batch, batch_idx
        if not getattr(trainer, "is_global_zero", True):
            return
        step = int(getattr(trainer, "global_step", 0))
        if step <= 0 or step == self._last_logged_step or step % self.log_every_n_steps != 0:
            return
        self._last_logged_step = step

        metrics = getattr(trainer, "callback_metrics", {}) or {}
        raw_loss = metrics.get("train_loss_step", metrics.get("train_loss"))
        if raw_loss is None:
            if isinstance(outputs, Mapping):
                raw_loss = outputs.get("loss")
            elif isinstance(outputs, torch.Tensor):
                raw_loss = outputs
        loss_val = (
            float(raw_loss.detach().item())
            if isinstance(raw_loss, torch.Tensor)
            else (float(raw_loss) if raw_loss is not None else float("nan"))
        )

        lr_val: float | None = None
        optimizers = getattr(trainer, "optimizers", None) or []
        if optimizers and getattr(optimizers[0], "param_groups", None):
            lr_val = float(optimizers[0].param_groups[0]["lr"])

        epoch = int(getattr(trainer, "current_epoch", 0))
        max_steps = int(getattr(trainer, "max_steps", -1) or -1)
        step_str = f"{step}/{max_steps}" if max_steps > 0 else str(step)
        lr_str = f"{lr_val:.2e}" if lr_val is not None else "n/a"
        elapsed_str = _format_elapsed(time.perf_counter() - self._start_time)

        print(
            f"[Epoch {epoch} | Step {step_str}] train_loss={loss_val:.3f} lr={lr_str} elapsed={elapsed_str}",
            flush=True,
        )

    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        del pl_module
        if not getattr(trainer, "is_global_zero", True) or getattr(trainer, "sanity_checking", False):
            return
        metrics = getattr(trainer, "callback_metrics", {}) or {}

        def _fmt(key: str) -> str:
            val = metrics.get(key)
            if val is None:
                return "n/a"
            fval = float(val.detach().item()) if isinstance(val, torch.Tensor) else float(val)
            return f"{fval:.3f}"

        epoch = int(getattr(trainer, "current_epoch", 0))
        step = int(getattr(trainer, "global_step", 0))
        print(
            f"[Val | Epoch {epoch} | Step {step}] "
            f"val_loss={_fmt('val_loss')} val_wer={_fmt('val_wer')} "
            f"val_zindi_w_wer={_fmt('val_zindi_w_wer')}",
            flush=True,
        )


class StepLastModelCheckpoint(ModelCheckpoint):
    """``ModelCheckpoint`` that always refreshes ``last.ckpt`` on every validation run."""

    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        super().on_validation_end(trainer, pl_module)
        if (
            self.save_last
            and not self._should_skip_saving_checkpoint(trainer)
            and not self._should_save_on_train_epoch_end(trainer)
            and self._last_global_step_saved != trainer.global_step
        ):
            monitor_candidates = self._monitor_candidates(trainer)
            self._save_last_checkpoint(trainer, monitor_candidates)


class HFCheckpointSyncCallback(pl.Callback):
    """Rank-0 HF Hub sync callback that uploads `last.ckpt` + best checkpoints and prunes superseded locals."""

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
        self._last_uploaded_step: int | None = None
        self._last_uploaded_ckpts: tuple[str, ...] | None = None
        self._last_uploaded_best: str | None = None

    def _get_api(self):
        if self._api is None:
            from huggingface_hub import HfApi

            self._api = HfApi()
        return self._api

    def _list_ckpts(self) -> list[str]:
        ckpt_dir = self.exp_dir / "checkpoints"
        if not ckpt_dir.is_dir():
            return []
        return sorted(p.name for p in ckpt_dir.glob("*.ckpt"))

    def _prune_superseded_local_ckpts(self, trainer: pl.Trainer) -> list[str]:
        """Remove local `.ckpt` files no longer referenced by `ModelCheckpoint` (`last.ckpt` + top-k)."""
        ckpt_dir = self.exp_dir / "checkpoints"
        if not ckpt_dir.is_dir():
            return []

        ckpt_cbs = list(getattr(trainer, "checkpoint_callbacks", []) or [])
        if not ckpt_cbs:
            ckpt_cbs = [cb for cb in (getattr(trainer, "callbacks", []) or []) if isinstance(cb, ModelCheckpoint)]
        if not ckpt_cbs:
            return []

        keep_names: set[str] = set()
        for cb in ckpt_cbs:
            if getattr(cb, "save_last", False):
                keep_names.add("last.ckpt")
            for attr in ("best_model_path", "last_model_path", "_last_checkpoint_saved"):
                val = getattr(cb, attr, None)
                if val:
                    keep_names.add(Path(str(val)).name)
            best_k = getattr(cb, "best_k_models", None) or {}
            for path_key in best_k:
                if path_key:
                    keep_names.add(Path(str(path_key)).name)

        pruned: list[str] = []
        for ckpt_file in sorted(ckpt_dir.glob("*.ckpt")):
            if ckpt_file.name not in keep_names:
                try:
                    ckpt_file.unlink(missing_ok=True)
                    pruned.append(ckpt_file.name)
                except OSError as exc:
                    logger.warning("Could not prune superseded checkpoint '%s': %s", ckpt_file, exc)
        if pruned:
            logger.info("Pruned superseded local checkpoints: %s", ", ".join(pruned))
        return pruned

    def _wait_pending(self) -> None:
        if self._active_future is not None and not self._active_future.done():
            try:
                self._active_future.result()
            except Exception:
                pass

    def _upload_sync(self, ckpt_names: list[str] | None = None, best_name: str | None = None) -> None:
        if not self.repo_id or not self.exp_dir.exists():
            return
        gc.collect()
        t0 = time.perf_counter()
        snapshot_ckpts = list(ckpt_names) if ckpt_names is not None else self._list_ckpts()
        try:
            self._get_api().upload_folder(
                folder_path=str(self.exp_dir),
                repo_id=self.repo_id,
                repo_type="model",
                path_in_repo=self.path_in_repo or None,
                ignore_patterns=["*.tmp", "*-unfinished*"],
                delete_patterns=["checkpoints/*.ckpt"] if snapshot_ckpts else None,
            )
            elapsed = time.perf_counter() - t0
            ckpt_desc = ", ".join(snapshot_ckpts) if snapshot_ckpts else "none"
            best_note = ""
            if best_name and best_name != self._last_uploaded_best:
                self._last_uploaded_best = best_name
                best_note = f" | new_best={best_name}"
            msg = (
                f"[HF Upload] Uploaded '{self.exp_dir}' -> '{self.repo_id}/{self.path_in_repo or ''}' "
                f"in {elapsed:.1f}s | ckpts: {ckpt_desc}{best_note}"
            )
            logger.info(msg)
            print(msg, flush=True)
        except Exception as exc:
            logger.warning("HF Hub upload skipped/failed for '%s': %s", self.exp_dir, exc)

    def _current_best_name(self, trainer: pl.Trainer) -> str | None:
        for cb in (getattr(trainer, "checkpoint_callbacks", []) or []):
            best_path = getattr(cb, "best_model_path", None)
            if best_path:
                return Path(str(best_path)).name
        return None

    def _trigger_upload(self, trainer: pl.Trainer, *, blocking: bool = False, wait_previous: bool = False) -> None:
        if not self.repo_id or not getattr(trainer, "is_global_zero", True) or not self.exp_dir.exists():
            return
        if blocking or wait_previous:
            self._wait_pending()

        self._prune_superseded_local_ckpts(trainer)
        ckpt_names = self._list_ckpts()
        best_name = self._current_best_name(trainer)
        step = getattr(trainer, "global_step", None)
        self._last_uploaded_step = int(step) if step is not None else None
        self._last_uploaded_ckpts = tuple(ckpt_names)

        if blocking:
            self._upload_sync(ckpt_names, best_name=best_name)
            return

        if not wait_previous and self._active_future is not None and not self._active_future.done():
            return
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ctc-hf-upload")
        self._active_future = self._executor.submit(self._upload_sync, ckpt_names, best_name)

    def on_validation_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        del pl_module
        if not getattr(trainer, "is_global_zero", True) or getattr(trainer, "sanity_checking", False):
            return
        # Ensure any previous background upload completes before ModelCheckpoint mutates checkpoints/.
        self._wait_pending()

    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        del pl_module
        if not getattr(trainer, "is_global_zero", True) or getattr(trainer, "sanity_checking", False):
            return
        if not self.upload_on_val:
            self._prune_superseded_local_ckpts(trainer)
            return
        self._val_checks += 1
        if self._val_checks % self.upload_every_n_val_checks == 0:
            self._trigger_upload(trainer, blocking=False, wait_previous=True)

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        del pl_module
        if not getattr(trainer, "is_global_zero", True):
            return
        step = getattr(trainer, "global_step", None)
        if step is not None and int(step) == self._last_uploaded_step:
            return
        if (int(getattr(trainer, "current_epoch", 0)) + 1) % self.upload_every_n_epochs == 0:
            self._trigger_upload(trainer, blocking=False, wait_previous=False)

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        del pl_module
        if getattr(trainer, "is_global_zero", True):
            self._wait_pending()
            self._prune_superseded_local_ckpts(trainer)
            cur_ckpts = tuple(self._list_ckpts())
            step = getattr(trainer, "global_step", None)
            already_synced = (
                step is not None
                and int(step) == self._last_uploaded_step
                and cur_ckpts == self._last_uploaded_ckpts
            )
            if not already_synced:
                self._trigger_upload(trainer, blocking=True, wait_previous=True)
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None


# Backwards-compatible alias for earlier callers/tests.
AsyncHFHubUploadCallback = HFCheckpointSyncCallback
