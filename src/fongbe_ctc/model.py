"""PyTorch Lightning CTC module and Tri-Stage LR scheduler for Fongbe ASR."""

from __future__ import annotations

import functools
import inspect
import logging
from typing import Any

import lightning.pytorch as pl
import torch
import torch.distributed as dist
import torch.utils.checkpoint
from transformers import AutoConfig, AutoModelForCTC, Wav2Vec2BertForCTC, Wav2Vec2CTCTokenizer

from fongbe.evaluation.metrics import compute_all_metrics
from fongbe_ctc.build_vocab import decode_ctc_prediction
from fongbe_ctc.data import infer_model_family

logger = logging.getLogger(__name__)


def tri_stage_lr_scale(
    step: int,
    *,
    total_steps: int,
    warmup_ratio: float = 0.10,
    hold_ratio: float = 0.40,
    final_lr_scale: float = 0.05,
    resume_from_step: int = 0,
    mini_warmup_steps: int = 100,
) -> float:
    """Compute Tri-Stage LR multiplier (10% warmup -> 40% hold -> 50% exp decay) with resume mini-warmup."""
    tot = max(1, int(total_steps))
    s = max(0, int(step))
    warmup_steps = int(round(float(warmup_ratio) * tot))
    if warmup_ratio > 0 and tot >= 2 and warmup_steps == 0:
        warmup_steps = 1
    hold_steps = int(round(float(hold_ratio) * tot))
    decay_steps = max(1, tot - warmup_steps - hold_steps)

    if warmup_steps > 0 and s < warmup_steps:
        base_scale = float(s + 1) / float(warmup_steps)
    elif s < warmup_steps + hold_steps:
        base_scale = 1.0
    else:
        decay_progress = min(1.0, float(s - (warmup_steps + hold_steps)) / float(decay_steps))
        base_scale = float(final_lr_scale) ** decay_progress

    res = max(0, int(resume_from_step))
    if res > 0 and mini_warmup_steps > 0:
        mini_scale = min(1.0, float(max(1, s - res + 1)) / float(mini_warmup_steps))
        return float(base_scale * mini_scale)
    return float(base_scale)


class TriStageLRScheduler(torch.optim.lr_scheduler.LRScheduler):
    """Tri-Stage LR scheduler (warmup -> constant hold -> exponential decay) + resume mini-warmup."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        total_steps: int,
        warmup_ratio: float = 0.10,
        hold_ratio: float = 0.40,
        final_lr_scale: float = 0.05,
        resume_from_step: int = 0,
        mini_warmup_steps: int = 100,
        last_epoch: int = -1,
    ):
        self.total_steps = max(1, int(total_steps))
        self.warmup_ratio = float(warmup_ratio)
        self.hold_ratio = float(hold_ratio)
        self.final_lr_scale = float(final_lr_scale)
        self.resume_from_step = max(0, int(resume_from_step))
        self.mini_warmup_steps = max(0, int(mini_warmup_steps))
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> list[float]:
        scale = tri_stage_lr_scale(
            self.last_epoch,
            total_steps=self.total_steps,
            warmup_ratio=self.warmup_ratio,
            hold_ratio=self.hold_ratio,
            final_lr_scale=self.final_lr_scale,
            resume_from_step=self.resume_from_step,
            mini_warmup_steps=self.mini_warmup_steps,
        )
        return [float(base_lr) * scale for base_lr in self.base_lrs]


def _load_hf_ctc_model(
    model_name: str,
    *,
    tokenizer: Wav2Vec2CTCTokenizer,
    model_family: str = "auto",
    mask_time_prob: float = 0.05,
    mask_feature_prob: float = 0.0,
    freeze_feature_encoder: bool = False,
    local_files_only: bool = False,
) -> torch.nn.Module:
    family = (
        infer_model_family(model_name)
        if model_family in {"auto", None, ""}
        else infer_model_family(model_family)
    )
    cfg = AutoConfig.from_pretrained(model_name, local_files_only=local_files_only)
    cfg.vocab_size = len(tokenizer)
    cfg.pad_token_id = int(tokenizer.pad_token_id)
    if hasattr(cfg, "blank_token_id"):
        cfg.blank_token_id = int(tokenizer.pad_token_id)
    cfg.ctc_loss_reduction = "mean"
    cfg.ctc_zero_infinity = True
    if hasattr(cfg, "mask_time_prob"):
        cfg.mask_time_prob = float(mask_time_prob)
    if hasattr(cfg, "mask_feature_prob"):
        cfg.mask_feature_prob = float(mask_feature_prob)
    if hasattr(cfg, "layerdrop"):
        cfg.layerdrop = 0.0
    if hasattr(cfg, "final_dropout"):
        cfg.final_dropout = 0.0
    if hasattr(cfg, "use_cache"):
        cfg.use_cache = False

    if family == "w2v-bert":
        # Full 24 layers (no truncation) for facebook/w2v-bert-2.0
        model = Wav2Vec2BertForCTC.from_pretrained(
            model_name,
            config=cfg,
            ignore_mismatched_sizes=True,
            local_files_only=local_files_only,
        )
    else:
        model = AutoModelForCTC.from_pretrained(
            model_name,
            config=cfg,
            ignore_mismatched_sizes=True,
            local_files_only=local_files_only,
        )

    if freeze_feature_encoder and hasattr(model, "freeze_feature_encoder"):
        model.freeze_feature_encoder()
    return model


class FongbeCTCLightningModule(pl.LightningModule):
    """LightningModule for Fongbe CTC fine-tuning (`w2v-bert-2.0` 24L or `omniasr-ctc-300m-v2`)."""

    def __init__(
        self,
        tokenizer: Wav2Vec2CTCTokenizer,
        *,
        model: torch.nn.Module | None = None,
        model_name: str = "facebook/w2v-bert-2.0",
        model_family: str = "auto",
        lr: float = 5e-5,
        weight_decay: float = 1e-3,
        warmup_ratio: float = 0.10,
        hold_ratio: float = 0.40,
        final_lr_scale: float = 0.05,
        total_steps: int | None = None,
        resume_from_step: int = 0,
        mini_warmup_steps: int = 100,
        mask_time_prob: float = 0.05,
        mask_feature_prob: float = 0.0,
        gradient_checkpointing: bool = True,
        freeze_feature_encoder: bool = False,
        use_8bit_adam: bool = False,
        local_files_only: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["tokenizer", "model"])
        self.tokenizer = tokenizer
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.warmup_ratio = float(warmup_ratio)
        self.hold_ratio = float(hold_ratio)
        self.final_lr_scale = float(final_lr_scale)
        self.total_steps = int(total_steps) if total_steps is not None else None
        self.resume_from_step = max(0, int(resume_from_step))
        self.mini_warmup_steps = max(0, int(mini_warmup_steps))
        self.use_8bit_adam = bool(use_8bit_adam)

        if model is not None:
            self.model = model
            self.model.config.ctc_loss_reduction = "mean"
            self.model.config.ctc_zero_infinity = True
            self.model.config.pad_token_id = int(tokenizer.pad_token_id)
            if hasattr(self.model.config, "blank_token_id"):
                self.model.config.blank_token_id = int(tokenizer.pad_token_id)
            self.model.config.vocab_size = len(tokenizer)
            if hasattr(self.model.config, "mask_time_prob"):
                self.model.config.mask_time_prob = float(mask_time_prob)
            if hasattr(self.model.config, "mask_feature_prob"):
                self.model.config.mask_feature_prob = float(mask_feature_prob)
        else:
            self.model = _load_hf_ctc_model(
                model_name,
                tokenizer=tokenizer,
                model_family=model_family,
                mask_time_prob=mask_time_prob,
                mask_feature_prob=mask_feature_prob,
                freeze_feature_encoder=freeze_feature_encoder,
                local_files_only=local_files_only,
            )

        checkpointed_modules = 0
        if gradient_checkpointing:
            if hasattr(self.model, "gradient_checkpointing_enable"):
                try:
                    self.model.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                except TypeError:
                    self.model.gradient_checkpointing_enable()

            ckpt_func = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
            for module in self.model.modules():
                if hasattr(module, "gradient_checkpointing"):
                    module.gradient_checkpointing = True
                    module._gradient_checkpointing_func = ckpt_func
                    checkpointed_modules += 1

        encoder_layers = self._find_encoder_layers()
        checkpointed_layers = (
            sum(1 for layer in encoder_layers if getattr(layer, "gradient_checkpointing", False))
            if encoder_layers is not None
            else checkpointed_modules
        )
        is_gc = bool(getattr(self.model, "is_gradient_checkpointing", False) or checkpointed_layers > 0)
        logger.info(
            "FongbeCTCLightningModule is_gradient_checkpointing=%s | Checkpointed layers: %d (modules=%d)",
            is_gc,
            checkpointed_layers,
            checkpointed_modules,
        )
        print(
            f"FongbeCTCLightningModule is_gradient_checkpointing={is_gc} | Checkpointed layers: {checkpointed_layers}",
            flush=True,
        )

        self._val_refs: list[str] = []
        self._val_preds: list[str] = []
        self._val_losses: list[float] = []

        # Ensure training=True after HF from_pretrained() (which defaults to eval mode).
        self.model.train()

    def on_train_epoch_start(self) -> None:
        self.model.train()

    def _find_encoder_layers(self):
        for backbone_attr in ("wav2vec2_bert", "wav2vec2", "hubert", "model"):
            backbone = getattr(self.model, backbone_attr, None)
            enc = getattr(backbone, "encoder", None) if backbone is not None else None
            layers = getattr(enc, "layers", None) if enc is not None else None
            if layers is not None:
                return layers
        enc = getattr(self.model, "encoder", None)
        return getattr(enc, "layers", None) if enc is not None else None

    def _supports_attention_mask(self) -> bool:
        cfg = getattr(self.model, "config", None)
        if getattr(cfg, "model_type", "") == "omniasr_ctc":
            return False
        try:
            params = inspect.signature(self.model.forward).parameters
        except (TypeError, ValueError):
            return True
        return "attention_mask" in params

    def forward(self, **inputs: torch.Tensor):
        allowed = {"input_features", "input_values", "padding_mask", "labels"}
        if self._supports_attention_mask():
            allowed.add("attention_mask")
        model_inputs = {
            k: v
            for k, v in inputs.items()
            if k in allowed
        }
        cfg = getattr(self.model, "config", None)
        if (
            getattr(cfg, "model_type", "") == "omniasr_ctc"
            and "input_values" in model_inputs
            and isinstance(model_inputs["input_values"], torch.Tensor)
            and model_inputs["input_values"].ndim == 2
        ):
            model_inputs["input_values"] = model_inputs["input_values"].unsqueeze(1)
        return self.model(**model_inputs)

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        del batch_idx
        outputs = self(**batch)
        loss = outputs.loss
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=False, sync_dist=False)
        return loss

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        del batch_idx
        outputs = self(**batch)
        loss = outputs.loss
        self._val_losses.append(float(loss.detach().item()))

        pred_ids = torch.argmax(outputs.logits.detach(), dim=-1).cpu()
        raw_preds = self.tokenizer.batch_decode(pred_ids)

        labels = batch["labels"].detach().clone().cpu()
        labels[labels == -100] = int(self.tokenizer.pad_token_id)
        raw_refs = self.tokenizer.batch_decode(labels, group_tokens=False)

        self._val_refs.extend(decode_ctc_prediction(r) for r in raw_refs)
        self._val_preds.extend(decode_ctc_prediction(h) for h in raw_preds)
        return loss

    def on_validation_epoch_end(self) -> None:
        refs = list(self._val_refs)
        preds = list(self._val_preds)
        losses = list(self._val_losses)
        self._val_refs.clear()
        self._val_preds.clear()
        self._val_losses.clear()

        if dist.is_available() and dist.is_initialized() and getattr(self.trainer, "world_size", 1) > 1:
            world_size = int(self.trainer.world_size)
            gathered_refs: list[list[str] | None] = [None] * world_size
            gathered_preds: list[list[str] | None] = [None] * world_size
            gathered_losses: list[list[float] | None] = [None] * world_size
            dist.all_gather_object(gathered_refs, refs)
            dist.all_gather_object(gathered_preds, preds)
            dist.all_gather_object(gathered_losses, losses)
            refs = [r for sub in gathered_refs if sub for r in sub]
            preds = [p for sub in gathered_preds if sub for p in sub]
            losses = [v for sub in gathered_losses if sub for v in sub]

        if not refs:
            return

        mean_loss = float(sum(losses) / max(1, len(losses)))
        metrics = compute_all_metrics(refs, preds)
        self.log("val_loss", mean_loss, prog_bar=True, sync_dist=False)
        self.log("val_wer", metrics["wer"], prog_bar=True, sync_dist=False)
        self.log("val_cer", metrics["cer"], prog_bar=False, sync_dist=False)
        self.log("val_zindi_w_wer", metrics["zindi_w_wer"], prog_bar=True, sync_dist=False)
        self.log("val_tone_error_rate", metrics["tone_error_rate"], prog_bar=False, sync_dist=False)

    def _ctc_head_param_ids(self) -> set[int]:
        head_ids: set[int] = set()
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if set(name.split(".")) & {"lm_head", "ctc_head", "proj"}:
                head_ids.add(id(param))

        vocab_len = len(self.tokenizer)
        final_vocab_linear: torch.nn.Linear | None = None
        for module in self.model.modules():
            if isinstance(module, torch.nn.Linear) and int(module.out_features) == vocab_len:
                final_vocab_linear = module
        if final_vocab_linear is not None:
            for param in final_vocab_linear.parameters():
                if param.requires_grad:
                    head_ids.add(id(param))
        return head_ids

    def configure_optimizers(self):
        head_ids = self._ctc_head_param_ids()
        base_params: list[torch.nn.Parameter] = []
        head_params: list[torch.nn.Parameter] = []
        for _, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if id(param) in head_ids:
                head_params.append(param)
            else:
                base_params.append(param)

        param_groups: list[dict[str, Any]] = []
        if base_params:
            param_groups.append({"params": base_params, "lr": self.lr, "weight_decay": self.weight_decay})
        if head_params:
            param_groups.append({"params": head_params, "lr": self.lr * 5.0, "weight_decay": self.weight_decay})
        if not param_groups:
            param_groups = [{"params": [], "lr": self.lr, "weight_decay": self.weight_decay}]

        if self.use_8bit_adam:
            try:
                from bitsandbytes.optim import AdamW8bit
            except ImportError as exc:
                raise ImportError(
                    "--use-8bit-adam requires 'bitsandbytes' to be installed."
                ) from exc
            optimizer = AdamW8bit(param_groups, lr=self.lr, weight_decay=self.weight_decay)
        else:
            optimizer = torch.optim.AdamW(param_groups, lr=self.lr, weight_decay=self.weight_decay)

        resolved_total = self.total_steps
        if resolved_total is None and getattr(self, "_trainer", None) is not None:
            max_steps = int(getattr(self.trainer, "max_steps", -1) or -1)
            if max_steps > 0:
                resolved_total = max_steps
            else:
                est = self.trainer.estimated_stepping_batches
                resolved_total = int(est) if est not in (None, float("inf")) else 1000
        resolved_total = max(1, int(resolved_total or 1000))

        scheduler = TriStageLRScheduler(
            optimizer,
            total_steps=resolved_total,
            warmup_ratio=self.warmup_ratio,
            hold_ratio=self.hold_ratio,
            final_lr_scale=self.final_lr_scale,
            resume_from_step=self.resume_from_step,
            mini_warmup_steps=self.mini_warmup_steps,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
