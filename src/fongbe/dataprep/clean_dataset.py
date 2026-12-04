from __future__ import annotations

from typing import Any, Callable

import torch
from datasets import Audio, interleave_datasets, load_dataset
from datasets.distributed import split_dataset_by_node
from nemo.collections.asr.data.audio_to_text import _speech_collate_fn
from torch.utils.data import DataLoader, IterableDataset

from fongbe.dataprep.audio import decode_audio_sample
from fongbe.dataprep.filter_uncertain import (
    extract_sample_id,
    extract_transcript,
    load_filtered_ids,
)
from fongbe.dataprep.outlier_filter import StreamingTokenRateFilter, is_uncertain_sample
from fongbe.dataprep.text import encode_tones
from fongbe.finetune.model import DynamicDurationBatchDataset

CLEAN_DATASET_ID = "nolimitsxl/fongbe-zindi"
CLEAN_TRAIN_SPLIT = "train"
UNCERTAIN_TRAIN_SPLIT = "train_uncertain"
CLEAN_SPLIT_NUM_EXAMPLES = 64202


def build_clean_hf_stream(
    *,
    dataset_id: str = CLEAN_DATASET_ID,
    filtered_ids_jsonl: str | None = None,
    seed: int = 42,
    shuffle_buffer_size: int = 256,
    rank: int = 0,
    world_size: int = 1,
    load_dataset_fn: Callable[..., Any] = load_dataset,
) -> Any:
    """Build streaming ``nolimitsxl/fongbe-zindi`` train dataset optionally mixed with filtered ``train_uncertain``.

    Avoids local disk rewrites by filtering ``train_uncertain`` lazily in memory against
    the kept ID set, then interleaves both streams proportionally before shuffling and DDP sharding.
    """
    clean_ds = load_dataset_fn(dataset_id, split=CLEAN_TRAIN_SPLIT, streaming=True)
    if hasattr(clean_ds, "cast_column"):
        clean_ds = clean_ds.cast_column("audio", Audio(decode=False))

    mixed_ds = clean_ds
    if filtered_ids_jsonl:
        kept_ids = load_filtered_ids(filtered_ids_jsonl)
        if kept_ids:
            uncertain_ds = load_dataset_fn(dataset_id, split=UNCERTAIN_TRAIN_SPLIT, streaming=True)
            if hasattr(uncertain_ds, "cast_column"):
                uncertain_ds = uncertain_ds.cast_column("audio", Audio(decode=False))

            def _is_kept(sample: dict[str, Any]) -> bool:
                try:
                    sid, _ = extract_sample_id(sample)
                    if sid in kept_ids:
                        if isinstance(sample, dict):
                            sample["_is_uncertain"] = True
                        return True
                    return False
                except KeyError:
                    return False

            uncertain_ds = uncertain_ds.filter(_is_kept)
            if hasattr(uncertain_ds, "map"):
                uncertain_ds = uncertain_ds.map(lambda s: {**s, "_is_uncertain": True})

            total_est = CLEAN_SPLIT_NUM_EXAMPLES + len(kept_ids)
            probs = [
                CLEAN_SPLIT_NUM_EXAMPLES / float(total_est),
                len(kept_ids) / float(total_est),
            ]
            mixed_ds = interleave_datasets(
                [clean_ds, uncertain_ds],
                probabilities=probs,
                seed=seed,
                stopping_strategy="all_exhausted",
            )

    if shuffle_buffer_size and shuffle_buffer_size > 0 and hasattr(mixed_ds, "shuffle"):
        mixed_ds = mixed_ds.shuffle(seed=seed, buffer_size=shuffle_buffer_size)

    if world_size > 1:
        mixed_ds = split_dataset_by_node(mixed_ds, rank=rank, world_size=world_size)

    return mixed_ds


class CleanZindiNeMoDataset(IterableDataset):
    """Wraps a streaming HF dataset, encodes tones into ``v512`` format, and emits NeMo samples."""

    def __init__(
        self,
        dataset: Any,
        tokenizer: Any,
        *,
        sample_rate: int = 16000,
        uncertain_outlier_sigma: float | None = 2.0,
        outlier_calib_size: int = 512,
    ):
        super().__init__()
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.sample_rate = int(sample_rate)
        self.uncertain_outlier_sigma = uncertain_outlier_sigma
        self.outlier_calib_size = int(outlier_calib_size)
        tok_pad = getattr(tokenizer, "pad_id", 0)
        self.pad_id = int(tok_pad) if tok_pad is not None and int(tok_pad) >= 0 else 0
        self._uncertain_filter = (
            StreamingTokenRateFilter(
                sigma=float(uncertain_outlier_sigma),
                calib_size=self.outlier_calib_size,
                sample_rate=self.sample_rate,
                label="Train_uncertain",
            )
            if uncertain_outlier_sigma is not None and float(uncertain_outlier_sigma) > 0
            else None
        )

    def state_dict(self) -> dict[str, Any]:
        if hasattr(self.dataset, "state_dict"):
            return self.dataset.state_dict()
        return {}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if state_dict and hasattr(self.dataset, "load_state_dict"):
            self.dataset.load_state_dict(state_dict)

    def set_epoch(self, epoch: int) -> None:
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(epoch)

    def collate_fn(self, batch: list[dict[str, torch.Tensor]]):
        batch_list = [
            (
                b["audio_signal"],
                b["a_sig_length"],
                b["transcripts"],
                b["transcript_length"],
            )
            for b in batch
        ]
        return _speech_collate_fn(batch_list, pad_id=self.pad_id)

    def __iter__(self):
        for sample in self.dataset:
            try:
                raw_text = extract_transcript(sample)
                if "\ufffd" in raw_text:
                    continue
                encoded_text = encode_tones(raw_text)
                if not encoded_text:
                    continue
                token_ids = self.tokenizer.text_to_ids(encoded_text)
                if not token_ids:
                    continue
                wav, _ = decode_audio_sample(sample, target_sample_rate=self.sample_rate)
                if wav.size == 0:
                    continue
            except Exception:
                continue

            audio_t = torch.as_tensor(wav, dtype=torch.float32)
            tok_t = torch.as_tensor(token_ids, dtype=torch.long)
            emitted = {
                "audio_signal": audio_t,
                "a_sig_length": torch.tensor(audio_t.shape[0], dtype=torch.long),
                "transcripts": tok_t,
                "transcript_length": torch.tensor(tok_t.shape[0], dtype=torch.long),
            }
            if self._uncertain_filter is not None and is_uncertain_sample(sample) is True:
                yield from self._uncertain_filter.push(emitted)
            else:
                yield emitted

        if self._uncertain_filter is not None:
            yield from self._uncertain_filter.flush()


def create_clean_train_dataloader(
    tokenizer: Any,
    *,
    dataset_id: str = CLEAN_DATASET_ID,
    filtered_ids_jsonl: str | None = None,
    max_batch_duration: float = 48.0,
    max_batch_size: int = 2,
    max_duration: float = 60.0,
    min_duration: float = 0.3,
    sample_rate: int = 16000,
    sort_buffer_size: int = 32,
    shuffle_buffer_size: int = 256,
    seed: int = 42,
    rank: int = 0,
    world_size: int = 1,
    cycle: bool = True,
    uncertain_outlier_sigma: float | None = 2.0,
    outlier_calib_size: int = 512,
    load_dataset_fn: Callable[..., Any] = load_dataset,
) -> DataLoader:
    """Create a Kaggle-safe dynamic-duration training ``DataLoader`` on clean Zindi data."""
    hf_stream = build_clean_hf_stream(
        dataset_id=dataset_id,
        filtered_ids_jsonl=filtered_ids_jsonl,
        seed=seed,
        shuffle_buffer_size=shuffle_buffer_size,
        rank=rank,
        world_size=world_size,
        load_dataset_fn=load_dataset_fn,
    )
    clean_ds = CleanZindiNeMoDataset(
        hf_stream,
        tokenizer=tokenizer,
        sample_rate=sample_rate,
        uncertain_outlier_sigma=uncertain_outlier_sigma,
        outlier_calib_size=outlier_calib_size,
    )
    dynamic_ds = DynamicDurationBatchDataset(
        dataset=clean_ds,
        max_batch_duration=float(max_batch_duration),
        max_batch_size=int(max_batch_size),
        sample_rate=int(sample_rate),
        sort_buffer_size=int(sort_buffer_size),
        min_duration=float(min_duration),
        max_duration=float(max_duration),
        collate_fn=clean_ds.collate_fn,
        cycle=cycle,
    )
    return DataLoader(
        dynamic_ds,
        batch_size=None,
        num_workers=0,
        pin_memory=False,
    )
