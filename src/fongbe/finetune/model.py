from __future__ import annotations

import copy
import io
import os
import tarfile
import types
from typing import Any, Mapping

import soundfile as sf
import torch
from omegaconf import open_dict
from torch.utils.data import DataLoader, IterableDataset

from fongbe.dataprep.outlier_filter import StreamingTokenRateFilter
from nemo.collections.asr.data.huggingface import hf_audio_to_text
from nemo.collections.asr.losses.rnnt import RNNTLoss
from nemo.collections.asr.models import ASRModel
from nemo.utils import logging, model_utils

_orig_get_nested = hf_audio_to_text.get_nested_dict_value


def _decode_bytes_aware_nested_get(dictionary, key):
    # Decode raw audio bytes lazily when HF dataset uses Audio(decode=False)
    if key.startswith("audio.") and isinstance(dictionary.get("audio"), dict):
        audio = dictionary["audio"]
        if "array" not in audio and ("bytes" in audio or "path" in audio):
            raw_bytes = audio.get("bytes")
            wav, sr = sf.read(
                io.BytesIO(raw_bytes) if raw_bytes is not None else audio["path"],
                dtype="float32",
            )
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            audio["array"] = wav
            audio["sampling_rate"] = sr
    return _orig_get_nested(dictionary, key)


hf_audio_to_text.get_nested_dict_value = _decode_bytes_aware_nested_get


class DynamicDurationBatchDataset(IterableDataset):
    """Packs streaming utterances into length-sorted, padded-duration-bounded batches.

    Sorts small local windows (`sort_buffer_size`) by utterance duration so similar lengths
    pair together while keeping `max_dur_in_batch * len(batch) <= max_batch_duration` and
    `len(batch) <= max_batch_size` (emitting `bs=1` when a single clip exceeds half the budget).
    """

    def __init__(
        self,
        dataset,
        max_batch_duration: float = 60.0,
        max_batch_size: int = 2,
        sample_rate: int = 16000,
        sort_buffer_size: int = 32,
        min_duration: float | None = None,
        max_duration: float | None = None,
        collate_fn=None,
        cycle: bool = False,
        outlier_sigma: float | None = None,
        outlier_calib_size: int = 512,
        outlier_mean: float | None = None,
        outlier_std: float | None = None,
    ):
        super().__init__()
        self.dataset = dataset
        self.max_batch_duration = float(max_batch_duration)
        self.max_batch_size = int(max_batch_size)
        self.sample_rate = int(sample_rate)
        self.sort_buffer_size = max(1, int(sort_buffer_size))
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.collate_fn = collate_fn if collate_fn is not None else getattr(dataset, "collate_fn", None)
        self.cycle = bool(cycle)
        self.outlier_sigma = float(outlier_sigma) if outlier_sigma is not None and float(outlier_sigma) > 0 else None
        self.outlier_calib_size = max(2, int(outlier_calib_size))
        self._outlier_filter = (
            StreamingTokenRateFilter(
                sigma=self.outlier_sigma,
                calib_size=self.outlier_calib_size,
                sample_rate=self.sample_rate,
                mean=outlier_mean,
                std=outlier_std,
                label="stage1_stream",
            )
            if self.outlier_sigma is not None
            else None
        )
        self._pass = 0

    def _duration_sec(self, sample: Any) -> float:
        if isinstance(sample, dict):
            sig_len = sample.get("a_sig_length")
            if sig_len is None and "audio_signal" in sample:
                sig_len = len(sample["audio_signal"])
        else:
            sig_len = sample[1] if len(sample) > 1 else len(sample[0])
        if hasattr(sig_len, "item"):
            sig_len = sig_len.item()
        return float(sig_len) / self.sample_rate

    def _emit_sorted_batches(self, buf: list[tuple[float, Any]]):
        buf.sort(key=lambda pair: pair[0])
        batch: list[Any] = []
        batch_max_dur = 0.0
        for dur, sample in buf:
            new_max = max(batch_max_dur, dur)
            new_len = len(batch) + 1
            if batch and (new_len > self.max_batch_size or new_max * new_len > self.max_batch_duration):
                yield self.collate_fn(batch) if self.collate_fn is not None else batch
                batch = [sample]
                batch_max_dur = dur
            else:
                batch.append(sample)
                batch_max_dur = new_max
        if batch:
            yield self.collate_fn(batch) if self.collate_fn is not None else batch

    def __iter__(self):
        while True:
            buf: list[tuple[float, Any]] = []
            yielded_any = False
            for sample in self.dataset:
                dur = self._duration_sec(sample)
                if self.min_duration is not None and dur < self.min_duration:
                    continue
                if self.max_duration is not None and dur > self.max_duration:
                    continue
                if self._outlier_filter is not None:
                    kept_items = self._outlier_filter.push(sample)
                else:
                    kept_items = [sample]
                for kept in kept_items:
                    kept_dur = self._duration_sec(kept) if kept is not sample else dur
                    yielded_any = True
                    buf.append((kept_dur, kept))
                    if len(buf) >= self.sort_buffer_size:
                        yield from self._emit_sorted_batches(buf)
                        buf.clear()
            if self._outlier_filter is not None:
                for kept in self._outlier_filter.flush():
                    yielded_any = True
                    buf.append((self._duration_sec(kept), kept))
            if buf:
                yield from self._emit_sorted_batches(buf)

            if not self.cycle or not yielded_any:
                break

            self._pass += 1
            ds = self._resolve_stateful_dataset()
            if ds is not None:
                if hasattr(ds, "_starting_state_dict"):
                    ds._starting_state_dict = None
                if hasattr(ds, "set_epoch"):
                    ds.set_epoch(self._pass)

    def _resolve_stateful_dataset(self):
        ds = self.dataset
        while ds is not None and not (hasattr(ds, "state_dict") and hasattr(ds, "load_state_dict")):
            nxt = getattr(ds, "dataset", None)
            if nxt is ds:
                return None
            ds = nxt
        return ds

    def state_dict(self):
        ds = self._resolve_stateful_dataset()
        hf_state = ds.state_dict() if ds is not None else {}
        return {"pass": self._pass, "hf_state": hf_state}

    def load_state_dict(self, state_dict):
        if not isinstance(state_dict, dict):
            return
        if "hf_state" in state_dict:
            self._pass = int(state_dict.get("pass", 0))
            hf_state = state_dict["hf_state"]
        else:
            hf_state = state_dict
            self._pass = int(hf_state.get("epoch", 0)) if isinstance(hf_state, dict) else 0
        ds = self._resolve_stateful_dataset()
        if ds is not None and hf_state is not None:
            ds.load_state_dict(hf_state)


def _set_joint_fused_batch_size(asr_model, fused_batch_size: int = 1) -> None:
    """Enforce `fused_batch_size` on `asr_model.joint` and decoding/joint configs."""
    bs = int(fused_batch_size)
    for target in (
        getattr(asr_model.cfg, "joint", None),
        getattr(getattr(asr_model, "joint", None), "_cfg", None),
        getattr(asr_model.cfg, "decoding", None),
    ):
        if target is None:
            continue
        with open_dict(target):
            target.fused_batch_size = bs

    joint = getattr(asr_model, "joint", None)
    if joint is not None:
        if hasattr(joint, "set_fused_batch_size"):
            joint.set_fused_batch_size(bs)
        try:
            joint.fused_batch_size = bs
        except AttributeError:
            pass


def _apply_joint_config(asr_model, joint_cfg) -> None:
    if joint_cfg is None:
        return
    fused_bs = joint_cfg.get("fused_batch_size")
    fuse_loss_wer = joint_cfg.get("fuse_loss_wer")
    for target in (
        getattr(asr_model.cfg, "joint", None),
        getattr(getattr(asr_model, "joint", None), "_cfg", None),
    ):
        if target is None:
            continue
        with open_dict(target):
            if fused_bs is not None:
                target.fused_batch_size = fused_bs
            if fuse_loss_wer is not None:
                target.fuse_loss_wer = fuse_loss_wer
    if fused_bs is not None:
        _set_joint_fused_batch_size(asr_model, int(fused_bs))


def setup_differential_lr(asr_model, encoder_lr: float, head_lr: float):
    def _setup_optimizer_param_groups(self):
        enc_params = [p for p in self.encoder.parameters() if p.requires_grad]
        enc_ids = {id(p) for p in enc_params}
        head_params = [
            p for p in self.parameters()
            if p.requires_grad and id(p) not in enc_ids
        ]
        groups = []
        if enc_params:
            groups.append({"params": enc_params, "lr": float(encoder_lr)})
        if head_params:
            groups.append({"params": head_params, "lr": float(head_lr)})
        self._optimizer_param_groups = groups

    asr_model.setup_optimizer_param_groups = types.MethodType(_setup_optimizer_param_groups, asr_model)
    asr_model.setup_optimizer_param_groups()


def _strip_full_ckpt_prefixes(raw_state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    sd: Mapping[str, torch.Tensor] = raw_state_dict
    if "state_dict" in sd and isinstance(sd["state_dict"], Mapping):
        sd = sd["state_dict"]

    cleaned: dict[str, torch.Tensor] = {}
    for key, tensor in sd.items():
        k = key
        if k.startswith("module."):
            k = k[len("module.") :]
        if k.startswith("model."):
            k = k[len("model.") :]
        k = k.replace("._checkpoint_wrapped_module.", ".")
        k = k.replace("pre_encode.pre_encode.", "pre_encode.")
        cleaned[k] = tensor
    return cleaned


def load_full_state_dict_from_source(source_path: str) -> dict[str, torch.Tensor]:
    """Load full model weights (encoder + decoder + joint) from `.ckpt` or `.nemo`."""
    if not os.path.exists(source_path):
        raise FileNotFoundError(f"Checkpoint source file not found: '{source_path}'")

    if source_path.endswith(".nemo") or tarfile.is_tarfile(source_path):
        with tarfile.open(source_path, "r:*") as tar:
            ckpt_member = next(
                (m for m in tar.getmembers() if m.isfile() and os.path.basename(m.name) == "model_weights.ckpt"),
                None,
            )
            if ckpt_member is None:
                raise ValueError(f"No 'model_weights.ckpt' found inside NeMo archive '{source_path}'.")
            raw_bytes = tar.extractfile(ckpt_member).read()
            raw_sd = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=False)
    else:
        raw_sd = torch.load(source_path, map_location="cpu", weights_only=False)

    return _strip_full_ckpt_prefixes(raw_sd)


def extract_encoder_state_dict(raw_state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Extract `encoder.*` weights from a NeMo/Lightning checkpoint and strip prefixes."""
    cleaned = _strip_full_ckpt_prefixes(raw_state_dict)
    encoder_sd = {
        k[len("encoder.") :]: v
        for k, v in cleaned.items()
        if k.startswith("encoder.")
    }
    if not encoder_sd:
        raise ValueError("No 'encoder.*' weights found in checkpoint state dict.")
    return encoder_sd


def load_encoder_state_dict_from_source(source_path: str) -> dict[str, torch.Tensor]:
    """Load stripped encoder weights from a `.nemo` archive or Lightning `.ckpt` file."""
    if not os.path.exists(source_path):
        raise FileNotFoundError(f"Encoder source file not found: '{source_path}'")

    if source_path.endswith(".nemo") or tarfile.is_tarfile(source_path):
        with tarfile.open(source_path, "r:*") as tar:
            ckpt_member = next(
                (m for m in tar.getmembers() if m.isfile() and os.path.basename(m.name) == "model_weights.ckpt"),
                None,
            )
            if ckpt_member is None:
                raise ValueError(f"No 'model_weights.ckpt' found inside NeMo archive '{source_path}'.")
            raw_bytes = tar.extractfile(ckpt_member).read()
            raw_sd = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=False)
    else:
        raw_sd = torch.load(source_path, map_location="cpu", weights_only=False)

    return extract_encoder_state_dict(raw_sd)


def _restore_tdt_loss_and_decoding(asr_model) -> None:
    """Restore TDT loss, decoding strategy, and fused joint bindings after `change_vocabulary()`.

    NeMo's `EncDecRNNTBPEModel.change_vocabulary()` resets `asr_model.loss` to default
    plain RNN-T loss with `num_classes = num_classes_with_blank - 1` (ignoring `loss_name="tdt"`
    and `num_extra_outputs`). Rebuilding `RNNTLoss` from `asr_model.cfg.loss` and re-wiring
    `joint.set_loss` / `joint.set_wer` prevents silent non-TDT training and wrong blank indices.
    """
    loss_name, loss_kwargs = asr_model.extract_rnnt_loss_cfg(asr_model.cfg.get("loss", None))
    durations = list(loss_kwargs["durations"]) if loss_kwargs and "durations" in loss_kwargs else []
    num_classes = int(asr_model.joint.num_classes_with_blank) - 1
    if loss_name == "tdt":
        num_classes -= int(asr_model.joint.num_extra_outputs)

    asr_model.loss = RNNTLoss(
        num_classes=num_classes,
        loss_name=loss_name,
        loss_kwargs=copy.deepcopy(loss_kwargs) if loss_kwargs is not None else None,
        reduction=asr_model.cfg.get("rnnt_reduction", "mean_batch"),
    )
    asr_model.change_decoding_strategy(copy.deepcopy(asr_model.cfg.decoding), verbose=False)
    _set_joint_fused_batch_size(asr_model, 1)
    if getattr(asr_model.joint, "fuse_loss_wer", False):
        asr_model.joint.set_loss(asr_model.loss)
        asr_model.joint.set_wer(asr_model.wer)

    if loss_name == "tdt":
        vocab_size = int(asr_model.tokenizer.vocab_size)
        assert num_classes == vocab_size, (
            f"TDT num_classes mismatch after change_vocabulary(): "
            f"expected vocab_size={vocab_size}, got num_classes={num_classes}"
        )
        num_extra = int(asr_model.joint.num_extra_outputs)
        assert num_extra == len(durations), (
            f"TDT num_extra_outputs mismatch: joint has {num_extra}, "
            f"loss_kwargs['durations'] has {len(durations)} ({durations})"
        )
        loss_impl_name = type(asr_model.loss._loss).__name__
        assert "tdt" in loss_impl_name.lower(), (
            f"Expected TDT loss implementation after restore, got '{loss_impl_name}'"
        )
        logging.info(
            f"TDT loss restored: num_classes={num_classes}, "
            f"num_extra_outputs={num_extra}, durations={durations}"
        )


def setup_model_for_training(
    config,
    trainer=None,
    head_lr: float | None = None,
    init_encoder_from: str | None = None,
    init_from_ckpt: str | None = None,
    clean: bool = False,
    filtered_ids_jsonl: str | None = None,
    outlier_sigma: float | None = None,
    outlier_calib_size: int = 512,
):
    cfg = model_utils.convert_model_config_to_dict_config(config)
    model_source = cfg.get("init_from_nemo_model") or cfg.get("init_from_pretrained_model")
    if model_source and os.path.exists(str(model_source)) and str(model_source).endswith(".nemo"):
        asr_model = ASRModel.restore_from(str(model_source))
    else:
        asr_model = ASRModel.from_pretrained(model_name=cfg.init_from_pretrained_model)

    if trainer is not None:
        asr_model.set_trainer(trainer)

    _set_joint_fused_batch_size(asr_model, 1)

    if init_encoder_from:
        encoder_sd = load_encoder_state_dict_from_source(init_encoder_from)
        asr_model.encoder.load_state_dict(encoder_sd, strict=True)
        logging.info(
            f"Loaded {len(encoder_sd)} pretrained encoder tensors from '{init_encoder_from}'."
        )

    decoder_state = asr_model.decoder.state_dict()
    joint_state = asr_model.joint.state_dict()
    prev_vocab_size = asr_model.tokenizer.vocab_size

    # Copy fused_batch_size onto joint config before change_vocabulary rebuilds joint
    _apply_joint_config(asr_model, cfg.model.get("joint"))

    asr_model.change_vocabulary(
        new_tokenizer_dir=cfg.model.tokenizer.dir,
        new_tokenizer_type=cfg.model.tokenizer.type,
    )
    if asr_model.tokenizer.vocab_size == prev_vocab_size:
        asr_model.decoder.load_state_dict(decoder_state)
        asr_model.joint.load_state_dict(joint_state)

    _restore_tdt_loss_and_decoding(asr_model)

    if init_from_ckpt:
        full_sd = load_full_state_dict_from_source(init_from_ckpt)
        target_sd = asr_model.state_dict()
        # Exclude stale loss/wer state; keep encoder/decoder/joint/preprocessor weights
        to_load = {
            k: v
            for k, v in full_sd.items()
            if k in target_sd and not k.startswith(("loss.", "wer."))
        }
        missing = [
            k
            for k in target_sd
            if k.startswith(("encoder.", "decoder.", "joint.")) and k not in to_load
        ]
        if missing:
            raise RuntimeError(
                f"Checkpoint '{init_from_ckpt}' missing expected weights ({len(missing)}): {missing[:10]}"
            )
        asr_model.load_state_dict(to_load, strict=False)
        _restore_tdt_loss_and_decoding(asr_model)

    if hasattr(asr_model, "change_subsampling_conv_chunking_factor"):
        asr_model.change_subsampling_conv_chunking_factor(1)

    if "spec_augment" in cfg.model and cfg.model.spec_augment is not None:
        asr_model.spec_augmentation = asr_model.from_config_dict(cfg.model.spec_augment)

    if clean:
        from fongbe.dataprep.clean_dataset import create_clean_train_dataloader

        global_rank = int(getattr(trainer, "global_rank", 0)) if trainer is not None else 0
        world_size = int(getattr(trainer, "world_size", 1)) if trainer is not None else 1
        asr_model._train_dl = create_clean_train_dataloader(
            asr_model.tokenizer,
            filtered_ids_jsonl=filtered_ids_jsonl,
            max_batch_duration=float(cfg.model.train_ds.get("batch_duration", 48.0)),
            max_batch_size=int(cfg.model.train_ds.get("batch_size", 2)),
            max_duration=float(cfg.model.train_ds.get("max_duration", 60.0)),
            min_duration=float(cfg.model.train_ds.get("min_duration", 0.3)),
            sample_rate=int(cfg.model.train_ds.get("sample_rate", cfg.model.get("sample_rate", 16000))),
            sort_buffer_size=int(cfg.model.train_ds.get("sort_buffer_size", 32)),
            shuffle_buffer_size=int(cfg.model.train_ds.get("shuffle_n", 256)),
            rank=global_rank,
            world_size=world_size,
            cycle=True,
        )
    else:
        resolved_sigma = outlier_sigma if outlier_sigma is not None else cfg.get("outlier_sigma", None)
        if resolved_sigma is not None and float(resolved_sigma) <= 0:
            resolved_sigma = None
        asr_model.setup_training_data(cfg.model.train_ds)
        batch_duration = cfg.model.train_ds.get("batch_duration")
        if batch_duration is not None and asr_model._train_dl is not None:
            base_ds = asr_model._train_dl.dataset
            collate_fn = getattr(asr_model._train_dl, "collate_fn", None) or getattr(base_ds, "collate_fn", None)
            dynamic_ds = DynamicDurationBatchDataset(
                dataset=base_ds,
                max_batch_duration=float(batch_duration),
                max_batch_size=int(cfg.model.train_ds.get("batch_size", 2)),
                sample_rate=int(cfg.model.train_ds.get("sample_rate", cfg.model.get("sample_rate", 16000))),
                sort_buffer_size=int(cfg.model.train_ds.get("sort_buffer_size", 32)),
                min_duration=cfg.model.train_ds.get("min_duration"),
                max_duration=cfg.model.train_ds.get("max_duration"),
                collate_fn=collate_fn,
                cycle=True,
                outlier_sigma=resolved_sigma,
                outlier_calib_size=outlier_calib_size,
            )
            asr_model._train_dl = DataLoader(
                dynamic_ds,
                batch_size=None,
                num_workers=0,
                pin_memory=False,
            )

    asr_model.setup_validation_data(cfg.model.validation_ds)

    if head_lr is not None and float(head_lr) != float(cfg.model.optim.lr):
        setup_differential_lr(asr_model, encoder_lr=float(cfg.model.optim.lr), head_lr=float(head_lr))

    asr_model.setup_optimization(cfg.model.optim)
    return asr_model
