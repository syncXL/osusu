import logging
from typing import Any

import lightning.pytorch as pl

logger = logging.getLogger(__name__)

_DATASET_WRAPPER_ATTRS = ("dataset", "_dataset", "hf_dataset", "iterable_dataset")


def _iter_train_dataloaders(dl_container: Any, seen: set[int] | None = None) -> list[Any]:
    """Extract individual DataLoader objects from a DataLoader or Lightning CombinedLoader."""
    if dl_container is None:
        return []
    if seen is None:
        seen = set()
    if id(dl_container) in seen:
        return []
    seen.add(id(dl_container))

    flattened = getattr(dl_container, "flattened", None)
    if isinstance(flattened, (list, tuple)) and flattened:
        loaders: list[Any] = []
        for item in flattened:
            loaders.extend(_iter_train_dataloaders(item, seen))
        if loaders:
            return loaders

    iterables = getattr(dl_container, "iterables", None)
    if iterables is not None and iterables is not dl_container:
        loaders = _iter_train_dataloaders(iterables, seen)
        if loaders:
            return loaders

    if isinstance(dl_container, dict):
        loaders = []
        for v in dl_container.values():
            loaders.extend(_iter_train_dataloaders(v, seen))
        return loaders

    if isinstance(dl_container, (list, tuple)):
        loaders = []
        for v in dl_container:
            loaders.extend(_iter_train_dataloaders(v, seen))
        return loaders

    return [dl_container]


def _unwrap_hf_datasets(ds: Any, seen: set[int] | None = None) -> list[Any]:
    """Recursively unwrap NeMo / custom IterableDataset wrappers down to leaf HF datasets."""
    if ds is None:
        return []
    if seen is None:
        seen = set()
    if id(ds) in seen:
        return []
    seen.add(id(ds))

    children: list[Any] = []
    for attr in _DATASET_WRAPPER_ATTRS:
        child = getattr(ds, attr, None)
        if child is not None and child is not ds:
            children.append(child)

    if not children:
        return [ds]

    leaves: list[Any] = []
    for child in children:
        leaves.extend(_unwrap_hf_datasets(child, seen))
    return leaves


class HFStreamingEpochCallback(pl.Callback):
    """Advance HF IterableDataset epoch and clear stale `_starting_state_dict` on each epoch."""

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        del pl_module
        epoch = int(getattr(trainer, "current_epoch", 0))
        train_dl = getattr(trainer, "train_dataloader", None)
        if train_dl is None:
            return

        visited_leaves: set[int] = set()
        for dl in _iter_train_dataloaders(train_dl):
            root_ds = getattr(dl, "dataset", None)
            if root_ds is None and any(hasattr(dl, attr) for attr in ("set_epoch", "_starting_state_dict")):
                root_ds = dl
            for leaf_ds in _unwrap_hf_datasets(root_ds):
                if id(leaf_ds) in visited_leaves:
                    continue
                visited_leaves.add(id(leaf_ds))
                if hasattr(leaf_ds, "set_epoch"):
                    leaf_ds.set_epoch(epoch)
                if hasattr(leaf_ds, "_starting_state_dict") and leaf_ds._starting_state_dict is not None:
                    leaf_ds._starting_state_dict = None
                logger.info("HFStreamingEpochCallback updated stream to epoch=%d.", epoch)


class HFStreamCheckpointCallback(pl.Callback):
    def __init__(self):
        self._pending_state = None

    def _get_hf_dataset(self, trainer):
        dl = trainer.train_dataloader
        if dl is None:
            return None
        ds = getattr(dl, "dataset", None)
        while ds is not None and not (hasattr(ds, "state_dict") and hasattr(ds, "load_state_dict")):
            nxt = getattr(ds, "dataset", None)
            if nxt is ds:
                return None
            ds = nxt
        return ds

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if self._pending_state is None:
            self._pending_state = state_dict.get("hf_stream_state")

    def on_save_checkpoint(self, trainer: pl.Trainer, pl_module: pl.LightningModule, checkpoint: dict[str, Any]) -> None:
        hf_ds = self._get_hf_dataset(trainer)
        if hf_ds is not None and hasattr(hf_ds, "state_dict"):
            checkpoint["hf_stream_state"] = hf_ds.state_dict()

    def on_load_checkpoint(self, trainer: pl.Trainer, pl_module: pl.LightningModule, checkpoint: dict[str, Any]) -> None:
        self._pending_state = checkpoint.get("hf_stream_state")

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if self._pending_state is not None:
            hf_ds = self._get_hf_dataset(trainer)
            if hf_ds is not None and hasattr(hf_ds, "load_state_dict"):
                hf_ds.load_state_dict(self._pending_state)
                self._pending_state = None