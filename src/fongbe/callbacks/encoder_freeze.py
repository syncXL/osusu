"""Callback to freeze encoder parameters during initial head warmup steps."""

from __future__ import annotations

import logging
from typing import Any

from lightning.pytorch.callbacks import Callback

logger = logging.getLogger(__name__)


class EncoderFreezeWarmupCallback(Callback):
    """Freeze ``pl_module.encoder`` during head warmup and unfreeze cleanly at ``freeze_steps``."""

    def __init__(self, freeze_steps: int = 500):
        super().__init__()
        self.freeze_steps = max(0, int(freeze_steps))
        self._encoder_frozen: bool | None = None
        self._frozen_params: list[Any] = []

    def _set_encoder_frozen(self, pl_module: Any, freeze: bool) -> None:
        encoder = getattr(pl_module, "encoder", None)
        if encoder is None:
            return
        if freeze:
            self._frozen_params = [p for p in encoder.parameters() if p.requires_grad]
            for param in self._frozen_params:
                param.requires_grad = False
                param.grad = None
            encoder.eval()
        else:
            targets = self._frozen_params or list(encoder.parameters())
            for param in targets:
                param.requires_grad = True
            self._frozen_params = []
            encoder.train()

    def _sync_freeze_state(self, trainer: Any, pl_module: Any) -> None:
        if self.freeze_steps <= 0:
            if self._encoder_frozen is True:
                self._set_encoder_frozen(pl_module, False)
            self._encoder_frozen = False
            return

        step = int(getattr(trainer, "global_step", 0))
        should_freeze = step < self.freeze_steps
        if self._encoder_frozen is not should_freeze:
            self._set_encoder_frozen(pl_module, should_freeze)
            self._encoder_frozen = should_freeze
            action = "Froze" if should_freeze else "Unfroze"
            logger.info(
                "%s encoder at global_step=%d (freeze_encoder_steps=%d).",
                action,
                step,
                self.freeze_steps,
            )

    def on_train_start(self, trainer: Any, pl_module: Any) -> None:
        self._sync_freeze_state(trainer, pl_module)

    def on_train_epoch_start(self, trainer: Any, pl_module: Any) -> None:
        self._sync_freeze_state(trainer, pl_module)

    def on_train_batch_start(self, trainer: Any, pl_module: Any, batch: Any, batch_idx: int) -> None:
        self._sync_freeze_state(trainer, pl_module)
