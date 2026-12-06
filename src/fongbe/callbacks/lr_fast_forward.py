"""Callback to fast-forward LR scheduler and global_step for LR-preserving warm starts."""

from __future__ import annotations

import logging
from typing import Any

import lightning.pytorch as pl

logger = logging.getLogger(__name__)


class FastForwardLRSchedulerCallback(pl.Callback):
    """Fast-forward LR schedulers and ``trainer.global_step`` once on ``on_train_start``."""

    def __init__(self, resume_from_step: int):
        super().__init__()
        self.resume_from_step = max(0, int(resume_from_step))
        self._applied = False

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        del pl_module
        if self._applied or self.resume_from_step <= 0:
            return
        self._applied = True

        # Advance Lightning's completed optimizer step counter so trainer.global_step
        # begins at resume_from_step (continuous TB curves, no step collision, stops at max_steps).
        fit_loop = getattr(trainer, "fit_loop", None)
        epoch_loop = getattr(fit_loop, "epoch_loop", None) if fit_loop is not None else None
        auto_opt = getattr(epoch_loop, "automatic_optimization", None) if epoch_loop is not None else None
        optim_progress = getattr(auto_opt, "optim_progress", None) if auto_opt is not None else None
        opt_step = getattr(optim_progress, "optimizer", None)
        step_tracker = getattr(opt_step, "step", None)
        total_tracker = getattr(step_tracker, "total", None)
        if total_tracker is not None and hasattr(total_tracker, "completed"):
            total_tracker.completed = self.resume_from_step

        applied_lrs: list[float] = []
        scheduler_configs = getattr(trainer, "lr_scheduler_configs", None) or []
        for sched_cfg in scheduler_configs:
            scheduler = getattr(sched_cfg, "scheduler", None)
            if scheduler is None:
                continue
            scheduler.last_epoch = self.resume_from_step
            if hasattr(scheduler, "_step_count"):
                scheduler._step_count = self.resume_from_step + 1

            had_flag = hasattr(scheduler, "_get_lr_called_within_step")
            if had_flag:
                scheduler._get_lr_called_within_step = True
            try:
                if hasattr(scheduler, "get_lr"):
                    new_lrs = list(scheduler.get_lr())
                elif hasattr(scheduler, "_get_closed_form_lr"):
                    new_lrs = list(scheduler._get_closed_form_lr())
                else:
                    new_lrs = [pg["lr"] for pg in scheduler.optimizer.param_groups]
            finally:
                if had_flag:
                    scheduler._get_lr_called_within_step = False

            for group, lr in zip(scheduler.optimizer.param_groups, new_lrs):
                group["lr"] = float(lr)
            scheduler._last_lr = [float(pg["lr"]) for pg in scheduler.optimizer.param_groups]
            applied_lrs.extend(scheduler._last_lr)

        if len(applied_lrs) >= 2:
            lr_summary = f"encoder_lr={applied_lrs[0]:.6e}, head_lr={applied_lrs[1]:.6e}"
        elif len(applied_lrs) == 1:
            lr_summary = f"lr={applied_lrs[0]:.6e}"
        else:
            lr_summary = "no lr_scheduler attached"

        msg = (
            f"FastForwardLRSchedulerCallback restored resume_from_step={self.resume_from_step} "
            f"(global_step={getattr(trainer, 'global_step', self.resume_from_step)}, "
            f"max_steps={getattr(trainer, 'max_steps', None)}): {lr_summary}"
        )
        logger.info(msg)
        if getattr(trainer, "is_global_zero", True):
            print(msg, flush=True)
