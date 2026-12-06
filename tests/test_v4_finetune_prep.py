import csv
import io
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf
import torch
import torch.nn as nn
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from nemo.utils.exp_manager import exp_manager
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

os.environ.setdefault("NUMBA_CUDA_USE_NVIDIA_BINDING", "0")

from fongbe.callbacks.encoder_freeze import EncoderFreezeWarmupCallback  # noqa: E402
from fongbe.dataprep.clean_dataset import CleanZindiNeMoDataset  # noqa: E402
from fongbe.dataprep.outlier_filter import filter_token_duration_outliers  # noqa: E402
from fongbe.finetune.model import DynamicDurationBatchDataset, setup_differential_lr  # noqa: E402
from fongbe.finetune.recipe import load_fongbe_cfg  # noqa: E402
from fongbe.finetune.train_fongbe import (  # noqa: E402
    FastForwardLRSchedulerCallback,
    parse_step_from_ckpt,
    train_fongbe,
)
from fongbe.finetune.weight_avg import (  # noqa: E402
    average_checkpoint_list,
    average_checkpoints,
    load_ckpt_state_dict,
)


def _wav_bytes(sec: float = 1.0, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(round(sec * sr)), dtype=np.float32), sr, format="WAV")
    return buf.getvalue()


def test_token_duration_outlier_filter_uncertain_vs_reliable_and_stage1_3sigma(caplog):
    caplog.set_level(logging.INFO)
    fake_tok = SimpleNamespace(
        pad_id=0,
        text_to_ids=lambda txt: [i + 1 for i, _ in enumerate(txt.split())],
    )

    # 1. Mixed Train_reliable (Certain) + Train_uncertain rows:
    #    - Preserves max_duration=45.0 strictly
    #    - Never applies +/-2*std outlier drop to Train_reliable; only drops empty/corrupted there
    #    - Drops mean +/- 2*std outliers ONLY from Train_uncertain and logs filtered count
    rows = [
        {"id": "rel_ok", "certainty": "Train_reliable", "duration": 2.0, "transcription": "a b c d e f g h i j"},  # 5 tok/s
        {"id": "rel_44_9", "certainty": "Train_reliable", "duration": 44.9, "transcription": "a b c d e"},
        {"id": "rel_too_long", "certainty": "Train_reliable", "duration": 45.1, "transcription": "a b c d"},
        {"id": "rel_empty", "certainty": "Train_reliable", "duration": 2.0, "transcription": "   "},
        {"id": "rel_corrupt", "certainty": "Train_reliable", "duration": 2.0, "transcription": "abc \ufffd def"},
        # Extreme speaking rate on Train_reliable MUST be preserved (50 tok/s)
        {"id": "rel_extreme_rate", "certainty": "Train_reliable", "duration": 1.0, "transcription": " ".join(["w"] * 50)},
    ]
    # Build 12 steady Train_uncertain rows around ~10 tok/s (9..11 tok/s) + 1 extreme 60 tok/s outlier + 1 46s clip
    for idx in range(12):
        n_tok = 10 + (idx % 3 - 1)  # 9, 10, 11 tok/s -> mean=10, std~0.82
        rows.append(
            {
                "id": f"unc_in_{idx}",
                "certainty": "Train_uncertain",
                "duration": 1.0,
                "transcription": " ".join(["u"] * n_tok),
            }
        )
    rows.extend(
        [
            {"id": "unc_44_9", "certainty": "Train_uncertain", "duration": 44.9, "transcription": " ".join(["u"] * 449)},  # 10 tok/s
            {"id": "unc_too_long", "certainty": "Train_uncertain", "duration": 45.5, "transcription": " ".join(["u"] * 455)},
            {"id": "unc_outlier_high", "certainty": "Train_uncertain", "duration": 1.0, "transcription": " ".join(["x"] * 80)},  # >> 2 sigma
            {"id": "unc_empty", "certainty": "Train_uncertain", "duration": 1.0, "transcription": ""},
        ]
    )

    kept, stats = filter_token_duration_outliers(
        rows,
        tokenizer=fake_tok,
        min_duration=0.3,
        max_duration=45.0,
        uncertain_sigma=2.0,
        label="zindi_mix",
    )
    kept_ids = {r["id"] for r in kept}
    assert "rel_ok" in kept_ids
    assert "rel_44_9" in kept_ids
    assert "rel_extreme_rate" in kept_ids  # Certain row NOT filtered by +/-2*std
    assert "rel_too_long" not in kept_ids  # max_duration=45.0 enforced
    assert "rel_empty" not in kept_ids and "rel_corrupt" not in kept_ids
    assert "unc_in_0" in kept_ids and "unc_44_9" in kept_ids
    assert "unc_outlier_high" not in kept_ids
    assert "unc_too_long" not in kept_ids
    assert "unc_empty" not in kept_ids
    assert stats["uncertain_outlier_dropped"] == 1
    assert stats["max_duration"] == 45.0
    assert "filtered 1/" in caplog.text and "Train_uncertain" in caplog.text

    # 2. Stage 1 on nolimitsxl/osusu (no certain/uncertain column) uses conservative +/-3*std
    cfg_s1 = load_fongbe_cfg(stage="stage1", smoke_test=False)
    cfg_s2 = load_fongbe_cfg(stage="stage2", smoke_test=False)
    assert cfg_s1.outlier_sigma == 3.0
    assert cfg_s2.outlier_sigma is None

    # 30 normal rows alternating 9 and 11 tok/s -> mean=10, std=1.0
    # Wait: adding 1 row at 12.4 tok/s (~2.4 sigma) and 1 row at 40 tok/s (> 3 sigma):
    osusu_rows = [
        {"id": f"o_{i}", "duration": 1.0, "transcription": " ".join(["a"] * (9 if i % 2 == 0 else 11))}
        for i in range(40)
    ]
    osusu_rows.append({"id": "o_44_9", "duration": 44.9, "transcription": " ".join(["a"] * 449)})
    osusu_rows.append({"id": "o_too_long", "duration": 45.2, "transcription": " ".join(["a"] * 452)})
    osusu_rows.append({"id": "o_extreme_3sigma", "duration": 1.0, "transcription": " ".join(["a"] * 60)})

    osusu_kept, osusu_stats = filter_token_duration_outliers(
        osusu_rows,
        tokenizer=fake_tok,
        max_duration=45.0,
        global_sigma=3.0,
        label="osusu_stage1",
    )
    osusu_ids = {r["id"] for r in osusu_kept}
    assert osusu_stats["sigma_used"] == 3.0
    assert osusu_stats["global_outlier_dropped"] == 1
    assert "o_44_9" in osusu_ids
    assert "o_too_long" not in osusu_ids
    assert "o_extreme_3sigma" not in osusu_ids

    # Streaming DynamicDurationBatchDataset Stage 1 +/-3*std with max_duration=45.0 preserved
    stream_items = [
        {
            "audio_signal": torch.zeros(16000),
            "a_sig_length": torch.tensor(16000),
            "transcripts": torch.ones(9 if i % 2 == 0 else 11, dtype=torch.long),
            "transcript_length": torch.tensor(9 if i % 2 == 0 else 11),
        }
        for i in range(20)
    ]
    stream_items.append(
        {
            "audio_signal": torch.zeros(int(44.9 * 16000)),
            "a_sig_length": torch.tensor(int(44.9 * 16000)),
            "transcripts": torch.ones(449, dtype=torch.long),
            "transcript_length": torch.tensor(449),
        }
    )
    stream_items.append(
        {
            "audio_signal": torch.zeros(16000),
            "a_sig_length": torch.tensor(16000),
            "transcripts": torch.ones(80, dtype=torch.long),
            "transcript_length": torch.tensor(80),
        }
    )
    dyn_ds = DynamicDurationBatchDataset(
        dataset=stream_items,
        max_batch_duration=60.0,
        max_batch_size=2,
        max_duration=45.0,
        sort_buffer_size=32,
        cycle=False,
        outlier_sigma=3.0,
        outlier_calib_size=22,
    )
    dyn_batches = list(dyn_ds)
    kept_tok_lens = [int(item["transcript_length"]) for b in dyn_batches for item in b]
    assert 449 in kept_tok_lens
    assert 80 not in kept_tok_lens
    assert dyn_ds._outlier_filter.outlier_dropped == 1

    # 3. CleanZindiNeMoDataset: filters +/-2*std only on _is_uncertain=True, leaves Train_reliable untouched
    wav1s = _wav_bytes(1.0)
    mixed_stream = [
        {"id": "c_extreme", "transcription": "a " * 39 + "a", "audio": {"bytes": wav1s}, "_is_uncertain": False},
        {"id": "c_corrupt", "transcription": "bad \ufffd", "audio": {"bytes": wav1s}, "_is_uncertain": False},
    ] + [
        {"id": f"u_{i}", "transcription": "a " * (9 if i % 2 == 0 else 11) + "a", "audio": {"bytes": wav1s}, "_is_uncertain": True}
        for i in range(12)
    ] + [
        {"id": "u_outlier", "transcription": "a " * 59 + "a", "audio": {"bytes": wav1s}, "_is_uncertain": True},
    ]
    clean_ds = CleanZindiNeMoDataset(
        mixed_stream,
        tokenizer=fake_tok,
        uncertain_outlier_sigma=2.0,
        outlier_calib_size=13,
    )
    emitted = list(clean_ds)
    emitted_tok_lens = [int(x["transcript_length"]) for x in emitted]
    assert 40 in emitted_tok_lens  # certain extreme rate kept
    assert 60 not in emitted_tok_lens  # uncertain +/-2*std outlier dropped
    assert len(emitted) == 13  # 1 certain + 12 uncertain inliers (corrupt certain + 1 uncertain outlier dropped)
    assert clean_ds._uncertain_filter.outlier_dropped == 1


def test_save_top_k_3_weights_only_single_last_ckpt_and_cwa(tmp_path):
    cfg = load_fongbe_cfg(stage="stage1", exp_dir=str(tmp_path / "exp"), smoke_test=True)
    ckpt_cfg = cfg.exp_manager.checkpoint_callback_params
    assert ckpt_cfg.save_top_k == 3
    assert ckpt_cfg.save_weights_only is True
    assert ckpt_cfg.save_last is False
    assert ckpt_cfg.monitor == "val_wer"

    class _DummyASRModule(LightningModule):
        def __init__(self, fill: float = 0.0):
            super().__init__()
            self.encoder = nn.Linear(4, 4, bias=False)
            self.decoder = nn.Linear(4, 4, bias=False)
            nn.init.constant_(self.encoder.weight, fill)
            nn.init.constant_(self.decoder.weight, fill)
            self.joint = SimpleNamespace(
                _cfg=None,
                set_fused_batch_size=MagicMock(),
                fused_batch_size=1,
            )
            self.cfg = OmegaConf.create({"joint": None, "decoding": None})
            self._val_scores = [0.50, 0.20, 0.40, 0.10, 0.30]
            self._val_idx = 0

        def forward(self, x):
            return self.decoder(self.encoder(x))

        def training_step(self, batch, batch_idx):
            loss = self(batch).sum()
            return loss

        def validation_step(self, batch, batch_idx):
            score = self._val_scores[min(self._val_idx, len(self._val_scores) - 1)]
            self._val_idx += 1
            self.log("val_wer", score, prog_bar=False)
            return torch.tensor(score)

        def configure_optimizers(self):
            return torch.optim.AdamW(self.parameters(), lr=1e-3)

        def save_to(self, path):
            torch.save(self.state_dict(), path)

    exp_dir = tmp_path / "exp_run"
    model = _DummyASRModule()
    trainer = Trainer(
        max_epochs=5,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
    )
    exp_cfg = OmegaConf.create(
        {
            "exp_dir": None,
            "explicit_log_dir": str(exp_dir),
            "name": "v4_test",
            "create_tensorboard_logger": False,
            "create_checkpoint_callback": True,
            "checkpoint_callback_params": {
                "monitor": "val_wer",
                "mode": "min",
                "save_top_k": 3,
                "save_weights_only": True,
                "save_last": False,
                "always_save_nemo": False,
                "save_nemo_on_train_end": False,
                "filename": "v4_test--{val_wer:.4f}-{epoch}",
            },
            "resume_if_exists": False,
            "resume_ignore_no_checkpoint": True,
            "create_wandb_logger": False,
        }
    )
    exp_manager(trainer, exp_cfg)
    ckpt_dir = Path(trainer.checkpoint_callback.dirpath)
    trainer.callbacks.append(
        ModelCheckpoint(
            dirpath=str(ckpt_dir),
            filename="last",
            monitor=None,
            save_top_k=1,
            save_last=False,
            save_weights_only=False,
            enable_version_counter=False,
            save_on_train_epoch_end=False,
        )
    )

    train_dl = DataLoader([torch.ones(2, 4)], batch_size=None)
    val_dl = DataLoader([torch.ones(2, 4)], batch_size=None)
    trainer.fit(model, train_dataloaders=train_dl, val_dataloaders=val_dl)

    all_ckpts = sorted(ckpt_dir.glob("*.ckpt"))
    last_ckpts = [p for p in all_ckpts if p.name == "last.ckpt"]
    topk_ckpts = [p for p in all_ckpts if p.name != "last.ckpt"]
    assert len(last_ckpts) == 1
    assert len(topk_ckpts) == 3  # Only top-3 retained (0.10, 0.20, 0.30)

    # Full last.ckpt contains optimizer_states for 12h resume
    last_payload = torch.load(last_ckpts[0], map_location="cpu", weights_only=False)
    assert last_payload.get("optimizer_states")

    # Top-K checkpoints use save_weights_only=True (no optimizer states)
    for p in topk_ckpts:
        payload = torch.load(p, map_location="cpu", weights_only=False)
        assert "state_dict" in payload
        assert not payload.get("optimizer_states")
        loaded_sd = load_ckpt_state_dict(p)
        assert "encoder.weight" in loaded_sd and "decoder.weight" in loaded_sd

    # Verify CWA loads save_weights_only=True checkpoints cleanly without optimizer states
    skel = _DummyASRModule()
    avg_model, _ = average_checkpoint_list(
        topk_ckpts,
        recalibrate_bn=False,
        asr_model=skel,
    )
    expected_enc = sum(load_ckpt_state_dict(p)["encoder.weight"] for p in topk_ckpts) / 3.0
    assert torch.allclose(avg_model.encoder.weight, expected_enc, atol=1e-6)

    # Also verify pairwise average_checkpoints works cleanly on weights-only ckpts
    pair_model, _ = average_checkpoints(
        topk_ckpts[0],
        topk_ckpts[1],
        alpha=0.5,
        recalibrate_bn=False,
        asr_model=_DummyASRModule(),
    )
    expected_pair = 0.5 * (
        load_ckpt_state_dict(topk_ckpts[0])["encoder.weight"]
        + load_ckpt_state_dict(topk_ckpts[1])["encoder.weight"]
    )
    assert torch.allclose(pair_model.encoder.weight, expected_pair, atol=1e-6)


def test_differential_lr_cosine_min_lr_and_encoder_freeze_unfreeze(tmp_path):
    # 1. Verify train_fongbe wires freeze_encoder_steps, differential LRs, top-3/last ckpt, and DDP find_unused_parameters
    captured_cfg = {}

    def fake_setup(config, trainer=None, head_lr=None):
        captured_cfg["config"] = config
        captured_cfg["head_lr"] = head_lr
        m = MagicMock()
        m.encoder.layers = []
        return m

    fake_trainer = MagicMock(callbacks=[])
    with (
        patch("fongbe.finetune.train_fongbe.hydra.utils.instantiate", return_value="mock_ddp") as mock_inst,
        patch("fongbe.finetune.train_fongbe.Trainer", return_value=fake_trainer) as mock_trainer_cls,
        patch("fongbe.finetune.train_fongbe.exp_manager"),
        patch("fongbe.finetune.train_fongbe.setup_model_for_training", side_effect=fake_setup),
    ):
        train_fongbe(
            model_name="dummy/cpt",
            exp_dir=str(tmp_path / "exp_v4"),
            repo_id="dummy/repo",
            stage="stage1",
            encoder_lr=6e-5,
            head_lr=4e-4,
            min_lr=1e-6,
            warmup_steps=400,
            freeze_encoder_steps=400,
            save_top_k=3,
            save_weights_only=True,
            save_last=True,
        )

    assert mock_inst.call_args.kwargs["find_unused_parameters"] is True
    init_cb_types = [type(c).__name__ for c in mock_trainer_cls.call_args.kwargs["callbacks"]]
    assert "EncoderFreezeWarmupCallback" in init_cb_types
    freeze_cb = next(c for c in mock_trainer_cls.call_args.kwargs["callbacks"] if isinstance(c, EncoderFreezeWarmupCallback))
    assert freeze_cb.freeze_steps == 400
    assert captured_cfg["config"].model.optim.lr == 6e-5
    assert captured_cfg["config"].model.optim.sched.name == "CosineAnnealing"
    assert captured_cfg["config"].model.optim.sched.min_lr == 1e-6
    assert captured_cfg["head_lr"] == 4e-4
    cb_types = [type(c).__name__ for c in fake_trainer.callbacks]
    assert "ModelCheckpoint" in cb_types
    assert cb_types[-1] == "HFHubUploadCallback"

    # 2. Verify live Trainer execution freezes encoder for steps 0..2 and unfreezes at global_step >= 3
    class _FreezeTrackModule(LightningModule):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(4, 4, bias=False)
            self.decoder = nn.Linear(4, 4, bias=False)
            self.joint = nn.Linear(4, 2, bias=False)
            nn.init.constant_(self.encoder.weight, 1.0)
            nn.init.constant_(self.decoder.weight, 1.0)
            nn.init.constant_(self.joint.weight, 1.0)
            self._optimizer_param_groups = None
            self.history = []

        def setup_optimizer_param_groups(self):
            self._optimizer_param_groups = [{"params": list(self.parameters()), "lr": 1e-3}]

        def training_step(self, batch, batch_idx):
            self.history.append(
                {
                    "step": int(self.trainer.global_step),
                    "enc_req_grad": self.encoder.weight.requires_grad,
                    "enc_training": self.encoder.training,
                    "enc_val": float(self.encoder.weight[0, 0].item()),
                    "dec_val": float(self.decoder.weight[0, 0].item()),
                }
            )
            return self.joint(self.decoder(self.encoder(batch))).sum()

        def configure_optimizers(self):
            self.setup_optimizer_param_groups()
            opt = torch.optim.SGD(self._optimizer_param_groups, lr=5e-5)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=5, eta_min=1e-6)
            return [opt], [{"scheduler": sched, "interval": "step"}]

    module = _FreezeTrackModule()
    setup_differential_lr(module, encoder_lr=5e-5, head_lr=4e-4)

    trainer = Trainer(
        max_steps=5,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        callbacks=[EncoderFreezeWarmupCallback(freeze_steps=3)],
    )
    dl = DataLoader([torch.ones(2, 4) for _ in range(5)], batch_size=None)
    trainer.fit(module, train_dataloaders=dl)

    assert len(module.history) == 5
    # Steps 0, 1, 2: encoder frozen & weights stay constant at 1.0 while decoder updates
    for entry in module.history[:3]:
        assert entry["enc_req_grad"] is False
        assert entry["enc_training"] is False
        assert entry["enc_val"] == pytest.approx(1.0)
    assert module.history[2]["dec_val"] != pytest.approx(1.0)

    # Steps 3, 4: encoder automatically unfrozen and weights begin updating (step 4 differs from step 3)
    assert module.history[3]["enc_req_grad"] is True
    assert module.history[3]["enc_training"] is True
    assert module.history[4]["enc_req_grad"] is True
    assert module.history[4]["enc_val"] != pytest.approx(1.0)


def test_save_last_false_preemption_disabled_and_val_check_interval(tmp_path):
    # (a) PreemptionCallback disabled across stages + val_check_interval aligned with batch size
    for stg in ("stage1", "stage2"):
        cfg = load_fongbe_cfg(stage=stg, exp_dir=str(tmp_path / stg), save_last=False)
        assert cfg.exp_manager.create_preemption_callback is False
        assert cfg.exp_manager.checkpoint_callback_params.save_last is False
        assert cfg.exp_manager.checkpoint_callback_params.save_top_k == 3
        assert cfg.exp_manager.checkpoint_callback_params.save_weights_only is True

    cfg_s2_even = load_fongbe_cfg(stage="stage2", max_epochs=3, steps_per_epoch=200)
    assert cfg_s2_even.trainer.limit_train_batches == 200 * 16
    assert cfg_s2_even.trainer.val_check_interval == 100 * 16
    assert cfg_s2_even.trainer.limit_train_batches % cfg_s2_even.trainer.val_check_interval == 0

    cfg_s2_odd = load_fongbe_cfg(stage="stage2", max_epochs=3, steps_per_epoch=101)
    assert cfg_s2_odd.trainer.limit_train_batches == 101 * 16
    assert cfg_s2_odd.trainer.val_check_interval == 101 * 16

    # (b) save_last=False disables dedicated last.ckpt ModelCheckpoint callback in train_fongbe()
    fake_trainer = MagicMock(callbacks=[])
    fake_model = MagicMock()
    fake_model.encoder.layers = []
    with (
        patch("fongbe.finetune.train_fongbe.hydra.utils.instantiate", return_value="mock_ddp"),
        patch("fongbe.finetune.train_fongbe.Trainer", return_value=fake_trainer),
        patch("fongbe.finetune.train_fongbe.exp_manager"),
        patch("fongbe.finetune.train_fongbe.setup_model_for_training", return_value=fake_model),
    ):
        train_fongbe(
            model_name="dummy/model",
            exp_dir=str(tmp_path / "exp_no_last"),
            repo_id="dummy/repo",
            stage="stage2",
            save_last=False,
        )

    ckpt_cbs = [c for c in fake_trainer.callbacks if isinstance(c, ModelCheckpoint)]
    assert ckpt_cbs == []

    # (c) exp_manager creates zero PreemptionCallback when create_preemption_callback=False
    cfg_real = load_fongbe_cfg(stage="stage2", exp_dir=str(tmp_path / "exp_mgr"), smoke_test=True, save_last=False)
    real_trainer = Trainer(
        max_steps=1,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
    )
    exp_manager(real_trainer, cfg_real.exp_manager)
    cb_names = [type(c).__name__ for c in real_trainer.callbacks]
    assert "PreemptionCallback" not in cb_names


def test_resume_from_step_parsing_and_fast_forward_cosine_annealing(tmp_path, caplog):
    from nemo.core.optim.lr_scheduler import CosineAnnealing, _cosine_annealing

    caplog.set_level(logging.INFO)

    # (a) parse_step_from_ckpt auto-parses step=<N> cleanly
    assert parse_step_from_ckpt("/tmp/parakeet-tdt-0.6b-fongbe-stage1--val_wer=0.1450-step=4176.ckpt") == 4176
    assert parse_step_from_ckpt("checkpoints/model-step=8352.ckpt") == 8352
    assert parse_step_from_ckpt("/tmp/no_step_here.ckpt") == 0
    assert parse_step_from_ckpt(None) == 0

    # (b) train_fongbe wires FastForwardLRSchedulerCallback(4176) automatically from init_from_ckpt filename
    ckpt_file = tmp_path / "parakeet--val_wer=0.1234-step=4176.ckpt"
    ckpt_file.write_bytes(b"placeholder")
    fake_trainer = MagicMock(callbacks=[])
    fake_model = MagicMock()
    fake_model.encoder.layers = []
    with (
        patch("fongbe.finetune.train_fongbe.hydra.utils.instantiate", return_value="mock_ddp"),
        patch("fongbe.finetune.train_fongbe.Trainer", return_value=fake_trainer) as mock_trainer_cls,
        patch("fongbe.finetune.train_fongbe.exp_manager"),
        patch("fongbe.finetune.train_fongbe.setup_model_for_training", return_value=fake_model),
    ):
        train_fongbe(
            model_name="dummy/model",
            exp_dir=str(tmp_path / "exp_ff"),
            repo_id="dummy/repo",
            stage="stage1",
            init_from_ckpt=str(ckpt_file),
            encoder_lr=6e-5,
            head_lr=4e-4,
            warmup_steps=500,
            max_epochs=3,
            steps_per_epoch=4176,
            save_last=False,
        )

    assert mock_trainer_cls.call_args.kwargs["max_steps"] == 12528
    ff_cbs = [
        c for c in mock_trainer_cls.call_args.kwargs["callbacks"]
        if isinstance(c, FastForwardLRSchedulerCallback)
    ]
    assert len(ff_cbs) == 1 and ff_cbs[0].resume_from_step == 4176

    # (c) Live Lightning + NeMo CosineAnnealing check: exact LR at step 4176 & continuous global_step
    resume_step = 4176
    warmup = 500
    total_max_steps = 12528
    min_lr = 1e-6
    enc_lr = 6e-5
    head_lr = 4e-4

    expected_enc_lr = _cosine_annealing(enc_lr, step=resume_step - warmup, max_steps=total_max_steps - warmup, min_lr=min_lr)
    expected_head_lr = _cosine_annealing(head_lr, step=resume_step - warmup, max_steps=total_max_steps - warmup, min_lr=min_lr)

    class _CosineModule(LightningModule):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(4, 4, bias=False)
            self.decoder = nn.Linear(4, 4, bias=False)
            self.joint = nn.Linear(4, 2, bias=False)
            self._optimizer_param_groups = None
            self.recorded = []

        def setup_optimizer_param_groups(self):
            self._optimizer_param_groups = [{"params": list(self.parameters())}]

        def training_step(self, batch, batch_idx):
            opt = self.optimizers()
            self.recorded.append(
                {
                    "global_step": int(self.trainer.global_step),
                    "enc_lr": float(opt.param_groups[0]["lr"]),
                    "head_lr": float(opt.param_groups[1]["lr"]),
                    "enc_frozen": not self.encoder.weight.requires_grad,
                }
            )
            return self.joint(self.decoder(self.encoder(batch))).sum()

        def configure_optimizers(self):
            self.setup_optimizer_param_groups()
            opt = torch.optim.AdamW(self._optimizer_param_groups, lr=enc_lr)
            sched = CosineAnnealing(
                opt,
                warmup_steps=warmup,
                max_steps=total_max_steps,
                min_lr=min_lr,
            )
            return [opt], [{"scheduler": sched, "interval": "step"}]

    mod = _CosineModule()
    setup_differential_lr(mod, encoder_lr=enc_lr, head_lr=head_lr)

    # Set max_steps=4178 so Trainer stops 2 steps after resume_step=4176 while keeping scheduler max_steps=12528
    # by verifying total_max_steps on CosineAnnealing above and global_step progression cleanly.
    live_trainer = Trainer(
        max_steps=resume_step + 2,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        callbacks=[
            FastForwardLRSchedulerCallback(resume_from_step=resume_step),
            EncoderFreezeWarmupCallback(freeze_steps=400),
        ],
    )
    live_trainer.fit(mod, train_dataloaders=DataLoader([torch.ones(2, 4) for _ in range(5)], batch_size=None))

    assert len(mod.recorded) == 2
    assert mod.recorded[0]["global_step"] == 4176
    assert mod.recorded[1]["global_step"] == 4177
    assert live_trainer.global_step == 4178
    assert mod.recorded[0]["enc_frozen"] is False  # global_step 4176 >= freeze_steps 400
    assert mod.recorded[0]["enc_lr"] == pytest.approx(expected_enc_lr, rel=1e-6)
    assert mod.recorded[0]["head_lr"] == pytest.approx(expected_head_lr, rel=1e-6)
    assert "resume_from_step=4176" in caplog.text
    assert "encoder_lr=" in caplog.text and "head_lr=" in caplog.text
