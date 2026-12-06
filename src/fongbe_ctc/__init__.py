"""Modular PyTorch Lightning CTC fine-tuning package for Fongbe ASR."""

from __future__ import annotations

import os

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

__all__ = [
    "FongbeCTCDataModule",
    "FongbeCTCLightningModule",
    "TriStageLRScheduler",
    "build_and_save_vocab",
    "normalize_ctc_text",
    "train_ctc",
]


def __getattr__(name: str):
    if name in {"build_and_save_vocab", "normalize_ctc_text"}:
        from fongbe_ctc import build_vocab

        return getattr(build_vocab, name)
    if name == "FongbeCTCDataModule":
        from fongbe_ctc.data import FongbeCTCDataModule

        return FongbeCTCDataModule
    if name in {"FongbeCTCLightningModule", "TriStageLRScheduler"}:
        from fongbe_ctc import model

        return getattr(model, name)
    if name == "train_ctc":
        from fongbe_ctc.train import train_ctc

        return train_ctc
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
