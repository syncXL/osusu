"""PyTorch Lightning DataModule and dynamic feature collator for Fongbe CTC fine-tuning."""

from __future__ import annotations

import inspect
import logging
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from datasets import Audio, concatenate_datasets, load_dataset
from datasets.distributed import split_dataset_by_node
import lightning.pytorch as pl
from torch.utils.data import DataLoader, Dataset, IterableDataset
from transformers import (
    AutoFeatureExtractor,
    SeamlessM4TFeatureExtractor,
    Wav2Vec2BertProcessor,
    Wav2Vec2CTCTokenizer,
)
from transformers.feature_extraction_sequence_utils import SequenceFeatureExtractor
from transformers.feature_extraction_utils import BatchFeature

try:
    from transformers import OmniASRFeatureExtractor
except ImportError:

    class OmniASRFeatureExtractor(SequenceFeatureExtractor):
        """Fallback OmniASR feature extractor producing `(batch, 1, num_samples)` + `padding_mask`."""

        model_input_names = ["input_values", "padding_mask"]

        def __init__(
            self,
            feature_size: int = 1,
            sampling_rate: int = 16000,
            padding_value: float = 0.0,
            do_normalize: bool = True,
            return_attention_mask: bool = True,
            **kwargs: Any,
        ):
            super().__init__(
                feature_size=feature_size,
                sampling_rate=sampling_rate,
                padding_value=padding_value,
                **kwargs,
            )
            self.do_normalize = bool(do_normalize)
            self.return_attention_mask = bool(return_attention_mask)

        def __call__(
            self,
            raw_speech: np.ndarray | Sequence[float] | Sequence[np.ndarray] | Sequence[Sequence[float]],
            padding: bool | str = True,
            max_length: int | None = None,
            truncation: bool = False,
            sampling_rate: int | None = None,
            return_tensors: str | None = None,
            return_attention_mask: bool | None = None,
            return_padding_mask: bool | None = None,
            **kwargs: Any,
        ) -> BatchFeature:
            del sampling_rate, truncation, kwargs
            is_batched = (
                isinstance(raw_speech, (list, tuple))
                and len(raw_speech) > 0
                and isinstance(raw_speech[0], (np.ndarray, list, tuple, torch.Tensor))
            ) or (isinstance(raw_speech, np.ndarray) and raw_speech.ndim == 2)
            samples = list(raw_speech) if is_batched else [raw_speech]

            normed: list[np.ndarray] = []
            for wav in samples:
                arr = np.asarray(wav, dtype=np.float32).reshape(-1)
                if self.do_normalize and arr.size > 0:
                    mean = float(arr.mean())
                    var = float(np.var(arr))
                    arr = (arr - mean) / float(np.sqrt(var + 1e-7))
                if max_length is not None and arr.size > max_length:
                    arr = arr[:max_length]
                normed.append(arr)

            lengths = [arr.shape[0] for arr in normed]
            target_len = max(lengths) if padding else (lengths[0] if lengths else 0)
            if max_length is not None and padding == "max_length":
                target_len = max_length

            batch_size = len(normed)
            padded = np.full((batch_size, 1, target_len), float(self.padding_value), dtype=np.float32)
            mask = np.zeros((batch_size, target_len), dtype=bool)
            for idx, arr in enumerate(normed):
                cur_len = min(arr.shape[0], target_len)
                if cur_len > 0:
                    padded[idx, 0, :cur_len] = arr[:cur_len]
                    mask[idx, :cur_len] = True

            data: dict[str, Any] = {"input_values": padded}
            want_mask = (
                return_padding_mask
                if return_padding_mask is not None
                else (return_attention_mask if return_attention_mask is not None else self.return_attention_mask)
            )
            if want_mask:
                data["padding_mask"] = mask
            return BatchFeature(data, tensor_type=return_tensors)

from fongbe.dataprep.audio import decode_audio_sample
from fongbe.dataprep.filter_uncertain import (
    extract_sample_id,
    extract_transcript,
    load_filtered_ids,
)
from fongbe.dataprep.outlier_filter import (
    StreamingTokenRateFilter,
    compute_tokens_per_sec,
    is_uncertain_sample,
)
from fongbe_ctc.build_vocab import normalize_ctc_text

logger = logging.getLogger(__name__)


def infer_model_family(model_name_or_family: str) -> str:
    """Resolve ``'w2v-bert'`` vs ``'omniasr'`` from a model ID or explicit family flag."""
    low = str(model_name_or_family or "").strip().lower()
    if low in {"w2v-bert", "w2v_bert", "w2vbert"} or "w2v-bert" in low or "bert" in low:
        return "w2v-bert"
    if low in {"omniasr", "wav2vec2", "auto"} or "omniasr" in low or "wav2vec2" in low:
        return "omniasr"
    return "w2v-bert"


def load_ctc_processor_and_extractor(
    vocab_dir: str | Path,
    *,
    model_name: str = "facebook/w2v-bert-2.0",
    model_family: str = "auto",
    local_files_only: bool = True,
) -> tuple[Wav2Vec2CTCTokenizer, Any]:
    """Load saved ``Wav2Vec2CTCTokenizer`` and model-appropriate feature extractor."""
    vocab_path = Path(vocab_dir)
    if (vocab_path / "tokenizer_config.json").is_file() or (vocab_path / "vocab.json").is_file():
        tokenizer = Wav2Vec2CTCTokenizer.from_pretrained(
            str(vocab_path),
            local_files_only=True,
        )
    else:
        raise FileNotFoundError(f"Tokenizer/vocab files not found in '{vocab_path}'.")

    resolved_family = (
        infer_model_family(model_name)
        if model_family in {"auto", None, ""}
        else infer_model_family(model_family)
    )
    if resolved_family == "w2v-bert":
        if (vocab_path / "preprocessor_config.json").is_file():
            try:
                proc = Wav2Vec2BertProcessor.from_pretrained(str(vocab_path), local_files_only=True)
                return proc.tokenizer, proc.feature_extractor
            except Exception:
                pass
        try:
            fe = SeamlessM4TFeatureExtractor.from_pretrained(
                model_name, local_files_only=local_files_only
            )
        except Exception:
            fe = SeamlessM4TFeatureExtractor()
        return tokenizer, fe

    fe = None
    try:
        fe = OmniASRFeatureExtractor.from_pretrained(model_name, local_files_only=local_files_only)
    except Exception:
        try:
            loaded_fe = AutoFeatureExtractor.from_pretrained(model_name, local_files_only=local_files_only)
            if isinstance(loaded_fe, OmniASRFeatureExtractor):
                fe = loaded_fe
        except Exception:
            fe = None
    if fe is None:
        fe = OmniASRFeatureExtractor()
    return tokenizer, fe


class CTCDataCollator:
    """Dynamically extract acoustic features and pad inputs + labels (``-100`` for blank/pad)."""

    def __init__(
        self,
        feature_extractor: Any,
        tokenizer: Wav2Vec2CTCTokenizer,
        *,
        sampling_rate: int = 16000,
        include_rare_tones: bool = False,
    ):
        self.feature_extractor = feature_extractor
        self.tokenizer = tokenizer
        self.sampling_rate = int(sampling_rate)
        self.include_rare_tones = bool(include_rare_tones)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        waveforms = [np.asarray(item["waveform"], dtype=np.float32) for item in features]
        fe_kwargs: dict[str, Any] = {
            "sampling_rate": self.sampling_rate,
            "padding": True,
            "return_tensors": "pt",
        }
        try:
            fe_params = inspect.signature(self.feature_extractor.__call__).parameters
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in fe_params.values())
            if has_varkw or "return_attention_mask" in fe_params:
                fe_kwargs["return_attention_mask"] = True
            if "return_padding_mask" in fe_params:
                fe_kwargs["return_padding_mask"] = True
        except (TypeError, ValueError):
            fe_kwargs["return_attention_mask"] = True

        batch = self.feature_extractor(waveforms, **fe_kwargs)
        out: dict[str, torch.Tensor] = {k: v for k, v in batch.items()}

        if "input_ids" in features[0]:
            label_lists = [list(item["input_ids"]) for item in features]
        else:
            texts = [
                normalize_ctc_text(item["text"], include_rare_tones=self.include_rare_tones)
                for item in features
            ]
            label_lists = [self.tokenizer(t).input_ids for t in texts]

        max_label_len = max(len(ids) for ids in label_lists)
        labels = torch.full(
            (len(label_lists), max_label_len),
            fill_value=-100,
            dtype=torch.long,
        )
        for row_idx, ids in enumerate(label_lists):
            if ids:
                labels[row_idx, : len(ids)] = torch.tensor(ids, dtype=torch.long)

        out["labels"] = labels
        return out


class _CTCPreparedMapDataset(Dataset):
    """Map-style dataset decoding 16 kHz audio lazily and pre-validating normalized CTC labels."""

    def __init__(
        self,
        records: Any,
        tokenizer: Wav2Vec2CTCTokenizer,
        *,
        sample_rate: int = 16000,
        min_duration: float = 0.3,
        max_duration: float = 45.0,
        include_rare_tones: bool = False,
        uncertain_outlier_sigma: float | None = 2.0,
        global_outlier_sigma: float | None = None,
    ):
        self.sample_rate = int(sample_rate)
        self.min_duration = float(min_duration)
        self.max_duration = float(max_duration)
        self.tokenizer = tokenizer
        self.include_rare_tones = bool(include_rare_tones)

        # Keep records matching duration + non-empty transcript; collect uncertain token rates if present.
        prelim: list[tuple[Any, float, float, bool]] = []
        uncertain_rates: list[float] = []
        all_rates: list[float] = []
        dropped_dur = 0
        dropped_empty = 0

        for idx, rec in enumerate(records):
            try:
                raw_text = extract_transcript(rec)
            except KeyError:
                dropped_empty += 1
                continue
            if "\ufffd" in raw_text:
                dropped_empty += 1
                continue
            norm_text = normalize_ctc_text(raw_text, include_rare_tones=self.include_rare_tones)
            if not norm_text:
                dropped_empty += 1
                continue
            ids = tokenizer(norm_text).input_ids
            if not ids:
                dropped_empty += 1
                continue

            dur = rec.get("duration") if isinstance(rec, Mapping) else None
            if dur is None and isinstance(rec, Mapping) and isinstance(rec.get("audio"), Mapping):
                arr = rec["audio"].get("array")
                if arr is not None:
                    sr = int(rec["audio"].get("sampling_rate", self.sample_rate))
                    dur = len(arr) / float(max(1, sr))
            if dur is not None:
                dur_f = float(dur)
                if dur_f < self.min_duration or dur_f > self.max_duration:
                    dropped_dur += 1
                    continue
                rate = len(ids) / max(1e-6, dur_f)
            else:
                dur_f = 0.0
                rate = 0.0

            is_unc = bool(is_uncertain_sample(rec)) if isinstance(rec, Mapping) else False
            prelim.append((rec, dur_f, rate, is_unc))
            if dur_f > 0.0:
                all_rates.append(rate)
                if is_unc:
                    uncertain_rates.append(rate)

        self._items: list[Any] = []
        outlier_dropped = 0
        if uncertain_outlier_sigma and len(uncertain_rates) >= 2:
            mean_u = float(np.mean(uncertain_rates))
            std_u = float(np.std(uncertain_rates))
            for rec, dur_f, rate, is_unc in prelim:
                if is_unc and dur_f > 0.0 and std_u > 0.0 and abs(rate - mean_u) > uncertain_outlier_sigma * std_u:
                    outlier_dropped += 1
                    continue
                self._items.append(rec)
        elif global_outlier_sigma and len(all_rates) >= 2:
            mean_g = float(np.mean(all_rates))
            std_g = float(np.std(all_rates))
            for rec, dur_f, rate, _ in prelim:
                if dur_f > 0.0 and std_g > 0.0 and abs(rate - mean_g) > global_outlier_sigma * std_g:
                    outlier_dropped += 1
                    continue
                self._items.append(rec)
        else:
            self._items = [rec for rec, _, _, _ in prelim]

        logger.info(
            "CTC dataset prepared: kept=%d, dropped_duration=%d, dropped_empty=%d, dropped_outliers=%d",
            len(self._items),
            dropped_dur,
            dropped_empty,
            outlier_dropped,
        )

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self._items[idx]
        wav, _ = decode_audio_sample(sample, target_sample_rate=self.sample_rate)
        raw_text = extract_transcript(sample)
        norm_text = normalize_ctc_text(raw_text, include_rare_tones=self.include_rare_tones)
        ids = self.tokenizer(norm_text).input_ids
        return {"waveform": wav, "text": norm_text, "input_ids": ids}


class _CTCPreparedIterableDataset(IterableDataset):
    """Streaming dataset decoding 16 kHz audio lazily with duration and outlier filtering."""

    def __init__(
        self,
        dataset: Any,
        tokenizer: Wav2Vec2CTCTokenizer,
        *,
        sample_rate: int = 16000,
        min_duration: float = 0.3,
        max_duration: float = 45.0,
        include_rare_tones: bool = False,
        uncertain_outlier_sigma: float | None = 2.0,
        global_outlier_sigma: float | None = None,
        outlier_calib_size: int = 512,
        cycle: bool = False,
    ):
        super().__init__()
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.sample_rate = int(sample_rate)
        self.min_duration = float(min_duration)
        self.max_duration = float(max_duration)
        self.include_rare_tones = bool(include_rare_tones)
        self.cycle = bool(cycle)
        self._pass = 0
        self._unc_filter = (
            StreamingTokenRateFilter(
                sigma=float(uncertain_outlier_sigma),
                calib_size=int(outlier_calib_size),
                sample_rate=self.sample_rate,
                label="ctc_uncertain",
            )
            if uncertain_outlier_sigma and float(uncertain_outlier_sigma) > 0
            else None
        )
        self._global_filter = (
            StreamingTokenRateFilter(
                sigma=float(global_outlier_sigma),
                calib_size=int(outlier_calib_size),
                sample_rate=self.sample_rate,
                label="ctc_global",
            )
            if global_outlier_sigma and float(global_outlier_sigma) > 0
            else None
        )

    def state_dict(self) -> dict[str, Any]:
        hf_state = self.dataset.state_dict() if hasattr(self.dataset, "state_dict") else {}
        return {"pass": self._pass, "hf_state": hf_state}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if not isinstance(state_dict, dict):
            return
        if "hf_state" in state_dict:
            self._pass = int(state_dict.get("pass", 0))
            hf_state = state_dict["hf_state"]
        else:
            hf_state = state_dict
            self._pass = int(hf_state.get("epoch", 0)) if isinstance(hf_state, dict) else 0
        if hf_state and hasattr(self.dataset, "load_state_dict"):
            self.dataset.load_state_dict(hf_state)

    def set_epoch(self, epoch: int) -> None:
        self._pass = int(epoch)
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(epoch)

    def _to_item(self, sample: Any) -> tuple[dict[str, Any], float, bool] | None:
        try:
            raw_text = extract_transcript(sample)
            if "\ufffd" in raw_text:
                return None
            norm_text = normalize_ctc_text(raw_text, include_rare_tones=self.include_rare_tones)
            if not norm_text:
                return None
            ids = self.tokenizer(norm_text).input_ids
            if not ids:
                return None
            wav, _ = decode_audio_sample(sample, target_sample_rate=self.sample_rate)
            if wav.size == 0:
                return None
            dur = float(wav.shape[0]) / float(self.sample_rate)
            if dur < self.min_duration or dur > self.max_duration:
                return None
        except Exception:
            return None

        is_unc = bool(is_uncertain_sample(sample)) if isinstance(sample, Mapping) else False
        return (
            {
                "waveform": wav,
                "text": norm_text,
                "input_ids": ids,
                "a_sig_length": int(wav.shape[0]),
                "transcript_length": len(ids),
            },
            dur,
            is_unc,
        )

    def __iter__(self):
        while True:
            yielded_any = False
            for sample in self.dataset:
                parsed = self._to_item(sample)
                if parsed is None:
                    continue
                item, _, is_unc = parsed
                if is_unc and self._unc_filter is not None:
                    for out in self._unc_filter.push(item):
                        yielded_any = True
                        yield out
                elif not is_unc and self._global_filter is not None:
                    for out in self._global_filter.push(item):
                        yielded_any = True
                        yield out
                else:
                    yielded_any = True
                    yield item

            if self._unc_filter is not None:
                for out in self._unc_filter.flush():
                    yielded_any = True
                    yield out
            if self._global_filter is not None:
                for out in self._global_filter.flush():
                    yielded_any = True
                    yield out

            if not self.cycle or not yielded_any:
                break

            self._pass += 1
            if hasattr(self.dataset, "_starting_state_dict"):
                self.dataset._starting_state_dict = None
            if hasattr(self.dataset, "set_epoch"):
                self.dataset.set_epoch(self._pass)


class FongbeCTCDataModule(pl.LightningDataModule):
    """LightningDataModule loading Fongbe audio/transcripts for `w2v-bert-2.0` or `omniasr-ctc`."""

    def __init__(
        self,
        vocab_dir: str | Path,
        *,
        model_name: str = "facebook/w2v-bert-2.0",
        model_family: str = "auto",
        dataset_id: str = "nolimitsxl/fongbe-zindi",
        dataset_config: str | None = None,
        train_split: str = "train",
        val_split: str = "validation",
        filtered_ids_jsonl: str | Path | None = None,
        batch_size: int = 4,
        val_batch_size: int | None = None,
        num_workers: int = 2,
        pin_memory: bool | None = None,
        sample_rate: int = 16000,
        min_duration: float = 0.3,
        max_duration: float = 45.0,
        streaming: bool = True,
        shuffle_buffer_size: int = 256,
        seed: int = 42,
        include_rare_tones: bool = False,
        uncertain_outlier_sigma: float | None = 2.0,
        global_outlier_sigma: float | None = 3.0,
        local_files_only: bool = True,
        train_records: Sequence[Mapping[str, Any]] | None = None,
        val_records: Sequence[Mapping[str, Any]] | None = None,
        load_dataset_fn: Callable[..., Any] = load_dataset,
    ):
        super().__init__()
        self.vocab_dir = Path(vocab_dir)
        self.model_name = model_name
        self.model_family = model_family
        self.dataset_id = dataset_id
        self.dataset_config = dataset_config
        self.train_split = train_split
        self.val_split = val_split
        self.filtered_ids_jsonl = str(filtered_ids_jsonl) if filtered_ids_jsonl else None
        self.batch_size = int(batch_size)
        self.val_batch_size = int(val_batch_size or batch_size)
        self.num_workers = int(num_workers)
        self.pin_memory = (
            bool(pin_memory) if pin_memory is not None else (self.num_workers > 0 and torch.cuda.is_available())
        )
        self.sample_rate = int(sample_rate)
        self.min_duration = float(min_duration)
        self.max_duration = float(max_duration)
        self.streaming = bool(streaming)
        self.shuffle_buffer_size = int(shuffle_buffer_size)
        self.seed = int(seed)
        self.include_rare_tones = bool(include_rare_tones)
        self.uncertain_outlier_sigma = uncertain_outlier_sigma
        self.global_outlier_sigma = global_outlier_sigma
        self.local_files_only = bool(local_files_only)
        self.train_records = list(train_records) if train_records is not None else None
        self.val_records = list(val_records) if val_records is not None else None
        self.load_dataset_fn = load_dataset_fn

        self.tokenizer, self.feature_extractor = load_ctc_processor_and_extractor(
            self.vocab_dir,
            model_name=self.model_name,
            model_family=self.model_family,
            local_files_only=self.local_files_only,
        )
        self.collator = CTCDataCollator(
            self.feature_extractor,
            self.tokenizer,
            sampling_rate=self.sample_rate,
            include_rare_tones=self.include_rare_tones,
        )
        self.train_ds: Dataset | IterableDataset | None = None
        self.val_ds: Dataset | IterableDataset | None = None

    def _load_split(self, split: str, *, streaming: bool) -> Any:
        if self.dataset_config is not None:
            ds = self.load_dataset_fn(self.dataset_id, self.dataset_config, split=split, streaming=streaming)
        else:
            ds = self.load_dataset_fn(self.dataset_id, split=split, streaming=streaming)
        if hasattr(ds, "cast_column") and getattr(ds, "features", None) is not None and "audio" in ds.features:
            ds = ds.cast_column("audio", Audio(decode=False))
        return ds

    def setup(self, stage: str | None = None) -> None:
        del stage
        rank = int(getattr(self.trainer, "global_rank", 0)) if getattr(self, "trainer", None) else 0
        world_size = int(getattr(self.trainer, "world_size", 1)) if getattr(self, "trainer", None) else 1

        if self.train_records is not None:
            self.train_ds = _CTCPreparedMapDataset(
                self.train_records,
                self.tokenizer,
                sample_rate=self.sample_rate,
                min_duration=self.min_duration,
                max_duration=self.max_duration,
                include_rare_tones=self.include_rare_tones,
                uncertain_outlier_sigma=self.uncertain_outlier_sigma,
                global_outlier_sigma=self.global_outlier_sigma,
            )
        else:
            train_raw = self._load_split(self.train_split, streaming=self.streaming)
            if self.filtered_ids_jsonl:
                kept_ids = load_filtered_ids(self.filtered_ids_jsonl)
                if kept_ids:
                    unc_raw = self._load_split("train_uncertain", streaming=self.streaming)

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

                    unc_raw = unc_raw.filter(_is_kept)
                    if hasattr(unc_raw, "map"):
                        unc_raw = unc_raw.map(lambda s: {**s, "_is_uncertain": True})
                    if self.streaming:
                        from datasets import interleave_datasets

                        train_raw = interleave_datasets([train_raw, unc_raw], seed=self.seed)
                    else:
                        train_raw = concatenate_datasets([train_raw, unc_raw])

            if self.streaming:
                if self.shuffle_buffer_size > 0 and hasattr(train_raw, "shuffle"):
                    train_raw = train_raw.shuffle(seed=self.seed, buffer_size=self.shuffle_buffer_size)
                if world_size > 1:
                    train_raw = split_dataset_by_node(train_raw, rank=rank, world_size=world_size)
                self.train_ds = _CTCPreparedIterableDataset(
                    train_raw,
                    self.tokenizer,
                    sample_rate=self.sample_rate,
                    min_duration=self.min_duration,
                    max_duration=self.max_duration,
                    include_rare_tones=self.include_rare_tones,
                    uncertain_outlier_sigma=self.uncertain_outlier_sigma,
                    global_outlier_sigma=self.global_outlier_sigma,
                    cycle=True,
                )
            else:
                if hasattr(train_raw, "shuffle"):
                    train_raw = train_raw.shuffle(seed=self.seed)
                self.train_ds = _CTCPreparedMapDataset(
                    train_raw,
                    self.tokenizer,
                    sample_rate=self.sample_rate,
                    min_duration=self.min_duration,
                    max_duration=self.max_duration,
                    include_rare_tones=self.include_rare_tones,
                    uncertain_outlier_sigma=self.uncertain_outlier_sigma,
                    global_outlier_sigma=self.global_outlier_sigma,
                )

        if self.val_records is not None:
            self.val_ds = _CTCPreparedMapDataset(
                self.val_records,
                self.tokenizer,
                sample_rate=self.sample_rate,
                min_duration=0.0,
                max_duration=120.0,
                include_rare_tones=self.include_rare_tones,
                uncertain_outlier_sigma=None,
                global_outlier_sigma=None,
            )
        else:
            val_raw = self._load_split(self.val_split, streaming=self.streaming)
            if self.streaming:
                if world_size > 1:
                    val_raw = split_dataset_by_node(val_raw, rank=rank, world_size=world_size)
                self.val_ds = _CTCPreparedIterableDataset(
                    val_raw,
                    self.tokenizer,
                    sample_rate=self.sample_rate,
                    min_duration=0.0,
                    max_duration=120.0,
                    include_rare_tones=self.include_rare_tones,
                    uncertain_outlier_sigma=None,
                    global_outlier_sigma=None,
                )
            else:
                self.val_ds = _CTCPreparedMapDataset(
                    val_raw,
                    self.tokenizer,
                    sample_rate=self.sample_rate,
                    min_duration=0.0,
                    max_duration=120.0,
                    include_rare_tones=self.include_rare_tones,
                    uncertain_outlier_sigma=None,
                    global_outlier_sigma=None,
                )

    def train_dataloader(self) -> DataLoader:
        assert self.train_ds is not None
        is_iter = isinstance(self.train_ds, IterableDataset)
        gen = torch.Generator().manual_seed(self.seed) if not is_iter else None
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=not is_iter,
            generator=gen,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=self.collator,
            persistent_workers=self.num_workers > 0 and not is_iter,
        )

    def val_dataloader(self) -> DataLoader:
        assert self.val_ds is not None
        return DataLoader(
            self.val_ds,
            batch_size=self.val_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=self.collator,
            persistent_workers=self.num_workers > 0 and not isinstance(self.val_ds, IterableDataset),
        )
