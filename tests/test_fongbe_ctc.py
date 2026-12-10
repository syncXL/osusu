import csv
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from lightning.pytorch.callbacks import ModelCheckpoint
import numpy as np
import pytest
import soundfile as sf
import torch
from transformers import (
    Wav2Vec2BertConfig,
    Wav2Vec2BertForCTC,
    Wav2Vec2BertProcessor,
    Wav2Vec2Config,
    Wav2Vec2ForCTC,
)

from fongbe.callbacks.lr_fast_forward import FastForwardLRSchedulerCallback
from fongbe.dataprep.text import tonal_target
from fongbe_ctc.build_vocab import (
    build_and_save_vocab,
    decode_ctc_prediction,
    normalize_ctc_text,
)
from fongbe_ctc.callbacks import HFCheckpointSyncCallback, PlainTextLoggingCallback
from fongbe_ctc.data import CTCDataCollator, FongbeCTCDataModule, _CTCPreparedIterableDataset
from fongbe_ctc.model import (
    FongbeCTCLightningModule,
    TriStageLRScheduler,
    _load_hf_ctc_model,
    tri_stage_lr_scale,
)
from fongbe_ctc.train import (
    AsyncHFHubUploadCallback,
    build_ctc_trainer_and_model,
    compute_batches_per_epoch,
    parse_step_from_ckpt,
    train_ctc,
)


def _wav_bytes(sec: float = 1.0, sr: int = 16000, stereo: bool = False) -> bytes:
    n = int(round(sec * sr))
    arr = np.sin(np.linspace(0.0, 20.0, n, dtype=np.float32)) * 0.05
    if stereo:
        arr = np.stack([arr, arr * 0.5], axis=1)
    buf = io.BytesIO()
    sf.write(buf, arr, sr, format="WAV")
    return buf.getvalue()


def test_build_vocab_preserves_tones_no_zero_and_roundtrips(tmp_path):
    rel_csv = tmp_path / "Train_reliable.csv"
    with rel_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "transcription"])
        w.writerow(["r1", "Un nɔ́ à ɖu nǔ!"])
        w.writerow(["r2", "Égbé zǎnzǎn ɔ́, Afi yá wǔ 2026."])

    reg_csv = tmp_path / "Train_religious.csv"
    with reg_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "transcription"])
        w.writerow(["b1", "Mǐ ná yi kɔ́xojí kpóɖé."])

    vocab_dir = tmp_path / "ctc_vocab"
    vocab, processor = build_and_save_vocab(
        vocab_dir,
        csv_paths=[rel_csv, reg_csv],
    )

    # Check vocab.json + processor saved & reloaded offline
    assert (vocab_dir / "vocab.json").is_file()
    loaded_vocab = json.loads((vocab_dir / "vocab.json").read_text(encoding="utf-8"))
    assert loaded_vocab == vocab
    for tok in ("1", "2", "3", "|", "[UNK]", "[PAD]"):
        assert tok in vocab
    assert "0" not in vocab  # No unnecessary 0 tone tokens added

    reloaded_proc = Wav2Vec2BertProcessor.from_pretrained(str(vocab_dir), local_files_only=True)
    assert reloaded_proc.tokenizer.pad_token_id == vocab["[PAD]"]
    assert reloaded_proc.tokenizer.word_delimiter_token == "|"

    # Separated tone normalization + round-trip back to tonal_target() space
    samples = [
        "Un nɔ́ à ɖu nǔ!",
        "Mǐ ná yi kɔ́xojí kpóɖé.",
        "Égbé zǎnzǎn ɔ́, Afi yá wǔ!",
    ]
    for s in samples:
        norm = normalize_ctc_text(s)
        assert "0" not in norm
        ids = reloaded_proc.tokenizer(norm).input_ids
        assert reloaded_proc.tokenizer.unk_token_id not in ids
        decoded_ctc = reloaded_proc.tokenizer.decode(ids)
        assert decoded_ctc == norm
        restored = decode_ctc_prediction(decoded_ctc)
        assert tonal_target(restored) == tonal_target(s)


def test_build_vocab_from_txt_files_via_api_and_cli(tmp_path):
    from fongbe_ctc.build_vocab import main as build_vocab_main

    txt_file = tmp_path / "transcripts.txt"
    txt_file.write_text(
        "\n  Un nɔ́ à ɖu nǔ!  \n\n\tMǐ ná yi kɔ́xojí.\n   \n",
        encoding="utf-8",
    )

    api_dir = tmp_path / "vocab_api"
    vocab_api, _ = build_and_save_vocab(api_dir, txt_paths=[txt_file])
    for tok in ("u", "n", "ɔ", "ɖ", "k", "x", "1", "2", "3", "|", "[UNK]", "[PAD]"):
        assert tok in vocab_api
    assert "0" not in vocab_api
    assert (api_dir / "vocab.json").is_file()

    cli_dir = tmp_path / "vocab_cli"
    rc = build_vocab_main(["--output-dir", str(cli_dir), "--txt", str(txt_file)])
    assert rc == 0
    cli_vocab = json.loads((cli_dir / "vocab.json").read_text(encoding="utf-8"))
    assert cli_vocab == vocab_api
    cli_proc = Wav2Vec2BertProcessor.from_pretrained(str(cli_dir), local_files_only=True)
    assert cli_proc.tokenizer.decode(cli_proc.tokenizer("un nɔ1 a2 ɖu nu3").input_ids) == "un nɔ1 a2 ɖu nu3"


def test_tri_stage_lr_scheduler_and_resume_mini_warmup():
    param = torch.nn.Parameter(torch.zeros(2, 2))
    opt_main = torch.optim.AdamW([param], lr=1e-4)
    sched_main = TriStageLRScheduler(
        opt_main,
        total_steps=1000,
        warmup_ratio=0.10,
        hold_ratio=0.40,
        final_lr_scale=0.05,
    )

    lrs_main = []
    for step in range(1001):
        lrs_main.append(opt_main.param_groups[0]["lr"])
        opt_main.step()
        sched_main.step()

    # Phase 1: 10% linear warmup (steps 0..99)
    assert lrs_main[0] == pytest.approx(1e-4 * (1 / 100), rel=1e-6)
    assert lrs_main[49] == pytest.approx(1e-4 * (50 / 100), rel=1e-6)
    assert lrs_main[99] == pytest.approx(1e-4, rel=1e-6)

    # Phase 2: 40% constant hold (steps 100..499)
    for s in (100, 250, 400, 499):
        assert lrs_main[s] == pytest.approx(1e-4, rel=1e-6)

    # Phase 3: 50% exponential decay (steps 500..1000 down to final_lr_scale=0.05)
    assert lrs_main[500] == pytest.approx(1e-4, rel=1e-6)
    assert lrs_main[750] == pytest.approx(1e-4 * (0.05 ** 0.5), rel=1e-5)
    assert lrs_main[1000] == pytest.approx(1e-4 * 0.05, rel=1e-6)

    # Resuming at step 600 applies 100-step linear mini-warmup before rejoining main decay curve
    opt_res = torch.optim.AdamW([param], lr=1e-4)
    sched_res = TriStageLRScheduler(
        opt_res,
        total_steps=1000,
        warmup_ratio=0.10,
        hold_ratio=0.40,
        final_lr_scale=0.05,
        resume_from_step=600,
        mini_warmup_steps=100,
    )
    fake_trainer = SimpleNamespace(
        fit_loop=SimpleNamespace(
            epoch_loop=SimpleNamespace(
                automatic_optimization=SimpleNamespace(
                    optim_progress=SimpleNamespace(
                        optimizer=SimpleNamespace(step=SimpleNamespace(total=SimpleNamespace(completed=0)))
                    )
                )
            )
        ),
        lr_scheduler_configs=[SimpleNamespace(scheduler=sched_res)],
        global_step=0,
        max_steps=1000,
        is_global_zero=True,
    )
    ff_cb = FastForwardLRSchedulerCallback(resume_from_step=600)
    ff_cb.on_train_start(fake_trainer, None)
    assert (
        fake_trainer.fit_loop.epoch_loop.automatic_optimization.optim_progress.optimizer.step.total.completed
        == 600
    )

    # Step 600: scale = 1/100 * base(600)
    assert opt_res.param_groups[0]["lr"] == pytest.approx(lrs_main[600] * (1.0 / 100.0), rel=1e-6)

    # Step through 601..705 and compare against main curve
    resumed_lrs = {600: opt_res.param_groups[0]["lr"]}
    for cur_step in range(601, 706):
        opt_res.step()
        sched_res.step()
        resumed_lrs[cur_step] = opt_res.param_groups[0]["lr"]

    assert resumed_lrs[649] == pytest.approx(lrs_main[649] * (50.0 / 100.0), rel=1e-6)
    assert resumed_lrs[699] == pytest.approx(lrs_main[699] * 1.0, rel=1e-6)
    assert resumed_lrs[700] == pytest.approx(lrs_main[700], rel=1e-6)
    assert resumed_lrs[705] == pytest.approx(lrs_main[705], rel=1e-6)
    assert tri_stage_lr_scale(600, total_steps=1000, resume_from_step=600, mini_warmup_steps=100) == pytest.approx(
        tri_stage_lr_scale(600, total_steps=1000) * 0.01, rel=1e-6
    )


def test_ctc_datamodule_collator_w2v_bert_and_omniasr(tmp_path):
    vocab_dir = tmp_path / "vocab"
    build_and_save_vocab(
        vocab_dir,
        texts=["Un nɔ́ à ɖu nǔ kpó mǐ.", "Égbé zǎnzǎn Afi"],
    )

    wav16 = _wav_bytes(1.0, sr=16000)
    wav8_stereo = _wav_bytes(1.2, sr=8000, stereo=True)
    train_records = [
        {"id": "t1", "audio": {"bytes": wav16}, "transcription": "Un nɔ́ ɖu nǔ", "duration": 1.0},
        {"id": "t2", "audio": {"bytes": wav8_stereo}, "transcription": "Mǐ ná yi", "duration": 1.2},
        {"id": "t_long", "audio": {"bytes": wav16}, "transcription": "Un nɔ́", "duration": 50.0},  # > max_duration
        {"id": "t_empty", "audio": {"bytes": wav16}, "transcription": "   ", "duration": 1.0},
    ]
    val_records = [
        {"id": "v1", "audio": {"bytes": wav16}, "transcription": "Un nɔ́ ɖu nǔ", "duration": 1.0},
    ]

    dm_bert = FongbeCTCDataModule(
        vocab_dir,
        model_name="facebook/w2v-bert-2.0",
        batch_size=2,
        num_workers=0,
        max_duration=45.0,
        streaming=False,
        global_outlier_sigma=None,
        local_files_only=True,
        train_records=train_records,
        val_records=val_records,
    )
    dm_bert.setup()
    batch_bert = next(iter(dm_bert.train_dataloader()))
    assert "input_features" in batch_bert
    assert batch_bert["input_features"].ndim == 3
    assert batch_bert["input_features"].shape[0] == 2
    assert (batch_bert["labels"] == -100).any()

    dm_omni = FongbeCTCDataModule(
        vocab_dir,
        model_name="hf-audio/omniasr-ctc-300m-v2",
        model_family="omniasr",
        batch_size=2,
        num_workers=0,
        max_duration=45.0,
        streaming=False,
        global_outlier_sigma=None,
        local_files_only=True,
        train_records=train_records,
        val_records=val_records,
    )
    dm_omni.setup()
    batch_omni = next(iter(dm_omni.train_dataloader()))
    assert "input_values" in batch_omni
    assert "padding_mask" in batch_omni
    assert batch_omni["input_values"].shape == (2, 1, int(1.2 * 16000))
    assert batch_omni["padding_mask"].shape == (2, int(1.2 * 16000))
    assert (batch_omni["labels"] == -100).any()


def test_ctc_1_batch_smoke_save_weights_only_and_resume_global_step(tmp_path, capsys):
    assert parse_step_from_ckpt("w2v-bert-2.0-fongbe-ctc--val_wer=0.1234-step=400.ckpt") == 400
    assert parse_step_from_ckpt(None) == 0

    vocab_dir = tmp_path / "vocab"
    vocab, processor = build_and_save_vocab(
        vocab_dir,
        texts=["un nɔ́ à ɖu nǔ kpóɖé"],
    )

    wav1 = _wav_bytes(1.0, sr=16000)
    wav2 = _wav_bytes(1.1, sr=16000)
    train_records = [
        {"id": "tr1", "audio": {"bytes": wav1}, "transcription": "un nɔ́", "duration": 1.0},
        {"id": "tr2", "audio": {"bytes": wav2}, "transcription": "ɖu nǔ", "duration": 1.1},
    ]
    val_records = [
        {"id": "va1", "audio": {"bytes": wav1}, "transcription": "un nɔ́", "duration": 1.0},
        {"id": "va2", "audio": {"bytes": wav2}, "transcription": "ɖu nǔ", "duration": 1.1},
    ]

    tiny_cfg = Wav2Vec2BertConfig(
        vocab_size=len(vocab),
        pad_token_id=vocab["[PAD]"],
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        conv_kernel_size=3,
        add_adapter=True,
        adapter_kernel_size=3,
        adapter_stride=2,
        num_adapter_layers=1,
        ctc_loss_reduction="mean",
        ctc_zero_infinity=True,
    )
    tiny_model = Wav2Vec2BertForCTC(tiny_cfg)

    exp_dir = tmp_path / "exp_ctc"
    mock_api = MagicMock()
    with patch("huggingface_hub.HfApi", return_value=mock_api):
        trainer, lit_model, dm = build_ctc_trainer_and_model(
            vocab_dir=vocab_dir,
            exp_dir=exp_dir,
            run_name="smoke-w2v-bert",
            repo_id="nolimitsxl/osusu-asr",
            model=tiny_model,
            model_name="facebook/w2v-bert-2.0",
            batch_size=2,
            accumulate_grad_batches=1,
            num_workers=0,
            lr=1e-4,
            max_epochs=1,
            max_steps=1,
            val_check_interval=1.0,
            save_top_k=3,
            save_last=False,
            save_weights_only=True,
            streaming=False,
            train_records=train_records,
            val_records=val_records,
            local_files_only=True,
            accelerator="cpu",
            devices=1,
        )
        assert lit_model.model.training is True
        assert lit_model.model.is_gradient_checkpointing is True
        assert lit_model.model.wav2vec2_bert.encoder.layers[0].gradient_checkpointing is True
        assert all(layer.gradient_checkpointing is True for layer in lit_model.model.wav2vec2_bert.encoder.layers)
        trainer.fit(lit_model, datamodule=dm)

    assert torch.isfinite(trainer.callback_metrics["train_loss"])
    assert "val_wer" in trainer.callback_metrics
    assert "val_cer" in trainer.callback_metrics
    assert "val_zindi_w_wer" in trainer.callback_metrics
    assert trainer.progress_bar_callback is None
    ckpt_idx = next(i for i, cb in enumerate(trainer.callbacks) if isinstance(cb, ModelCheckpoint))
    upload_idx = next(i for i, cb in enumerate(trainer.callbacks) if isinstance(cb, AsyncHFHubUploadCallback))
    assert ckpt_idx < upload_idx
    mock_api.upload_folder.assert_called()
    assert mock_api.upload_folder.call_args.kwargs["folder_path"] == str(exp_dir)
    assert mock_api.upload_folder.call_args.kwargs["delete_patterns"] == ["checkpoints/*.ckpt"]

    # Check save_weights_only=True & save_last=False -> top-k ckpt has state_dict without optimizer_states
    ckpts = list((exp_dir / "checkpoints").glob("*.ckpt"))
    assert len(ckpts) == 1
    assert "last.ckpt" not in [p.name for p in ckpts]
    ckpt_payload = torch.load(ckpts[0], map_location="cpu", weights_only=False)
    assert "state_dict" in ckpt_payload
    assert not ckpt_payload.get("optimizer_states")

    # Also verify full 24-layer config isn't truncated in _load_hf_ctc_model for facebook/w2v-bert-2.0
    full_24_cfg = Wav2Vec2BertConfig(hidden_size=32, num_hidden_layers=24, num_attention_heads=4, intermediate_size=64)
    with (
        patch("fongbe_ctc.model.AutoConfig.from_pretrained", return_value=full_24_cfg),
        patch("fongbe_ctc.model.Wav2Vec2BertForCTC.from_pretrained", side_effect=lambda *a, **k: Wav2Vec2BertForCTC(k["config"])),
    ):
        loaded_24 = _load_hf_ctc_model("facebook/w2v-bert-2.0", tokenizer=processor.tokenizer, local_files_only=True)
    assert loaded_24.config.num_hidden_layers == 24

    # Verify omniasr AutoModelForCTC loading path works cleanly too
    omni_cfg = Wav2Vec2Config(vocab_size=32, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64)
    with (
        patch("fongbe_ctc.model.AutoConfig.from_pretrained", return_value=omni_cfg),
        patch("fongbe_ctc.model.AutoModelForCTC.from_pretrained", side_effect=lambda *a, **k: Wav2Vec2ForCTC(k["config"])),
    ):
        loaded_omni = _load_hf_ctc_model("hf-audio/omniasr-ctc-300m-v2", tokenizer=processor.tokenizer, model_family="omniasr", local_files_only=True)
    assert isinstance(loaded_omni, Wav2Vec2ForCTC)

    # Verify warm-start resume auto-parses step=N, fast-forwards global_step, and runs 100-step mini-warmup
    resume_ckpt = tmp_path / "smoke-w2v-bert--val_wer=0.5000-step=400.ckpt"
    ckpts[0].replace(resume_ckpt)
    trainer2, lit2, dm2 = build_ctc_trainer_and_model(
        vocab_dir=vocab_dir,
        exp_dir=exp_dir,
        run_name="smoke-w2v-bert",
        repo_id=None,
        model=Wav2Vec2BertForCTC(tiny_cfg),
        model_name="facebook/w2v-bert-2.0",
        batch_size=2,
        accumulate_grad_batches=1,
        num_workers=0,
        lr=1e-4,
        max_epochs=10,
        max_steps=402,
        val_check_interval=1.0,
        init_from_ckpt=str(resume_ckpt),
        mini_warmup_steps=100,
        streaming=False,
        train_records=train_records,
        val_records=val_records,
        local_files_only=True,
        accelerator="cpu",
        devices=1,
    )
    assert lit2.resume_from_step == 400
    trainer2.fit(lit2, datamodule=dm2)
    assert trainer2.global_step == 402
    captured_stdout = capsys.readouterr().out
    assert "\x1b[" not in captured_stdout
    assert "FongbeCTCLightningModule is_gradient_checkpointing=True" in captured_stdout
    assert "Checkpointed layers: 2" in captured_stdout
    assert "[Val | Epoch 0 | Step 1]" in captured_stdout
    assert "val_loss=" in captured_stdout
    assert "val_wer=" in captured_stdout
    assert "val_zindi_w_wer=" in captured_stdout
    assert "[HF Upload] Uploaded" in captured_stdout
    assert ckpts[0].name in captured_stdout

    # Verify multi-GPU DDP config sets find_unused_parameters=True (masked_spec_embed safety)
    with patch("fongbe_ctc.train.Trainer", return_value=MagicMock()) as mock_ddp_trainer:
        build_ctc_trainer_and_model(
            vocab_dir=vocab_dir,
            exp_dir=tmp_path / "exp_ddp_check",
            repo_id=None,
            model=Wav2Vec2BertForCTC(tiny_cfg),
            model_name="facebook/w2v-bert-2.0",
            streaming=False,
            train_records=train_records,
            val_records=val_records,
            local_files_only=True,
            accelerator="gpu",
            devices=2,
        )
    ddp_strategy = mock_ddp_trainer.call_args.kwargs["strategy"]
    assert ddp_strategy._ddp_kwargs["find_unused_parameters"] is True


def test_plain_text_logging_and_hf_ckpt_upload_callback(tmp_path, capsys):
    import threading

    cb = PlainTextLoggingCallback(log_every_n_steps=50)
    fake_opt = SimpleNamespace(param_groups=[{"lr": 5e-5}])
    fake_trainer = SimpleNamespace(
        is_global_zero=True,
        sanity_checking=False,
        current_epoch=0,
        global_step=49,
        max_steps=2088,
        callback_metrics={"train_loss": torch.tensor(2.860)},
        optimizers=[fake_opt],
    )
    cb.on_train_start(fake_trainer, None)
    cb.on_train_batch_end(fake_trainer, None, None, None, 0)
    assert capsys.readouterr().out == ""

    # Non-rank-0 must stay silent even at step 50
    fake_trainer.global_step = 50
    fake_trainer.is_global_zero = False
    cb.on_train_batch_end(fake_trainer, None, None, None, 1)
    assert capsys.readouterr().out == ""

    # Rank 0 at step 50 prints single clean plain-text line with no ANSI codes
    fake_trainer.is_global_zero = True
    cb.on_train_batch_end(fake_trainer, None, None, None, 2)
    out = capsys.readouterr().out
    assert "\x1b[" not in out
    assert "[Epoch 0 | Step 50/2088] train_loss=2.860 lr=5.00e-05 elapsed=" in out

    # AsyncHFHubUploadCallback must wait on prior in-flight upload during on_validation_end
    exp_dir = tmp_path / "exp_upload"
    ckpt_dir = exp_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    first_release = threading.Event()
    calls: list[list[str]] = []

    def _upload_folder(**kwargs):
        cur_ckpts = sorted(p.name for p in (Path(kwargs["folder_path"]) / "checkpoints").glob("*.ckpt"))
        calls.append(cur_ckpts)
        if len(calls) == 1:
            first_release.wait(timeout=2.0)

    mock_api = MagicMock()
    mock_api.upload_folder.side_effect = _upload_folder
    up_cb = AsyncHFHubUploadCallback(repo_id="org/repo", exp_dir=exp_dir, path_in_repo="ctc", upload_on_val=True)
    up_cb._api = mock_api

    val_trainer = SimpleNamespace(is_global_zero=True, sanity_checking=False, current_epoch=0)
    (ckpt_dir / "step=100.ckpt").write_bytes(b"ckpt1")
    up_cb.on_train_epoch_end(val_trainer, None)  # starts background upload #1 (blocked on first_release)

    (ckpt_dir / "step=200.ckpt").write_bytes(b"ckpt2")
    release_timer = threading.Timer(0.05, first_release.set)
    release_timer.start()
    up_cb.on_validation_end(val_trainer, None)  # waits for upload #1, then schedules upload #2 with step=200.ckpt
    up_cb.on_train_end(val_trainer, None)

    assert len(calls) >= 2
    assert "step=200.ckpt" in calls[-1]
    upload_out = capsys.readouterr().out
    assert "[HF Upload] Uploaded" in upload_out
    assert "step=200.ckpt" in upload_out


def test_streaming_cycle_limit_train_batches_and_sync_dist_false(tmp_path):
    vocab_dir = tmp_path / "vocab_stream"
    vocab, processor = build_and_save_vocab(vocab_dir, texts=["un nɔ́ à ɖu nǔ"])

    class _FakeHFStream:
        def __init__(self, items):
            self.items = list(items)
            self.epoch_history = []
            self._starting_state_dict = {"epoch": 0, "idx": 1}

        def cast_column(self, *a, **k):
            return self

        def shuffle(self, *a, **k):
            return self

        def set_epoch(self, ep):
            self.epoch_history.append(ep)

        def state_dict(self):
            return {"epoch": self.epoch_history[-1] if self.epoch_history else 0}

        def load_state_dict(self, sd):
            self._starting_state_dict = dict(sd)

        def __iter__(self):
            return iter(self.items)

    wav1 = _wav_bytes(0.6, sr=16000)
    wav2 = _wav_bytes(0.7, sr=16000)
    raw_items = [
        {"id": "s1", "audio": {"bytes": wav1}, "transcription": "un nɔ́"},
        {"id": "s2", "audio": {"bytes": wav2}, "transcription": "ɖu nǔ"},
    ]
    fake_stream = _FakeHFStream(raw_items)
    iter_ds = _CTCPreparedIterableDataset(
        fake_stream,
        processor.tokenizer,
        min_duration=0.1,
        max_duration=10.0,
        uncertain_outlier_sigma=None,
        global_outlier_sigma=None,
        cycle=True,
    )
    it = iter(iter_ds)
    first_five = [next(it)["text"] for _ in range(5)]
    assert len(first_five) == 5
    assert fake_stream.epoch_history[:2] == [1, 2]
    assert fake_stream._starting_state_dict is None

    # Verify training_step sets sync_dist=False for train_loss
    tiny_cfg = Wav2Vec2BertConfig(
        vocab_size=len(vocab),
        pad_token_id=vocab["[PAD]"],
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        conv_kernel_size=3,
        add_adapter=True,
        adapter_kernel_size=3,
        adapter_stride=2,
        num_adapter_layers=1,
    )
    lit = FongbeCTCLightningModule(
        tokenizer=processor.tokenizer,
        model=Wav2Vec2BertForCTC(tiny_cfg),
        gradient_checkpointing=False,
    )
    log_calls = []
    lit.log = lambda name, value, **kwargs: log_calls.append((name, kwargs))
    fake_batch = {
        "input_features": torch.randn(1, 20, 160),
        "attention_mask": torch.ones(1, 20, dtype=torch.long),
        "labels": torch.tensor([[1, 2]], dtype=torch.long),
    }
    lit.training_step(fake_batch, 0)
    assert len(log_calls) == 1
    assert log_calls[0][0] == "train_loss"
    assert log_calls[0][1]["sync_dist"] is False
    assert log_calls[0][1]["on_step"] is True

    # Verify limit_train_batches = steps_per_epoch * accumulate_grad_batches & 25% val config
    assert compute_batches_per_epoch(dataset_size=400, batch_size=4, world_size=2) == 50
    assert compute_batches_per_epoch(dataset_hours=10.0, batch_size=4, world_size=2, avg_sample_duration=9.0) == 500
    with patch("fongbe_ctc.train.Trainer", return_value=MagicMock()) as mock_trainer:
        build_ctc_trainer_and_model(
            vocab_dir=vocab_dir,
            exp_dir=tmp_path / "exp_limit",
            repo_id=None,
            model=Wav2Vec2BertForCTC(tiny_cfg),
            streaming=True,
            steps_per_epoch=25,
            accumulate_grad_batches=4,
            num_epochs=2,
            local_files_only=True,
            accelerator="gpu",
            devices=2,
        )
    kw = mock_trainer.call_args.kwargs
    assert kw["limit_train_batches"] == 100
    assert kw["max_steps"] == 50
    assert kw["val_check_interval"] == 25
    assert kw["limit_val_batches"] == 200
    ckpt_cbs = [cb for cb in kw["callbacks"] if isinstance(cb, ModelCheckpoint)]
    assert len(ckpt_cbs) == 1
    assert ckpt_cbs[0].save_top_k == 2
    assert ckpt_cbs[0].save_last is True
    assert ckpt_cbs[0]._save_on_train_epoch_end is False


def test_2rank_ddp_streaming_25pct_validation_sync_and_resume(tmp_path):
    """Run an actual 2-process DDP smoke test with uneven streaming shards, batches_per_epoch=20, num_epochs=1, limit_val_batches=4."""
    import subprocess
    import sys

    vocab_dir = tmp_path / "vocab_ddp"
    build_and_save_vocab(vocab_dir, texts=["un nɔ́ à ɖu nǔ"])
    exp_dir = tmp_path / "exp_ddp_2rank"

    script = tmp_path / "run_ddp_smoke.py"
    script.write_text(
        f"""
import io
import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import soundfile as sf
from datasets import Dataset, IterableDataset
from transformers import Wav2Vec2BertConfig, Wav2Vec2BertForCTC
import fongbe_ctc.data as ctc_data
from fongbe_ctc.train import build_ctc_trainer_and_model, train_ctc

def make_wav(sec):
    arr = np.sin(np.linspace(0.0, 12.0, int(sec * 16000), dtype=np.float32)) * 0.05
    buf = io.BytesIO()
    sf.write(buf, arr, 16000, format="WAV")
    return buf.getvalue()

w1, w2 = make_wav(0.5), make_wav(0.6)
# Deliberately uneven across 2 shards (3 on one shard, 7 on the other) to exercise infinite cycling!
shard_rows = [
    {{"id": f"u{{i}}", "audio": {{"bytes": w1 if i % 2 == 0 else w2}}, "transcription": "un nɔ́" if i % 2 == 0 else "ɖu nǔ"}}
    for i in range(10)
]
val_rows = [
    {{"id": f"v{{i}}", "audio": {{"bytes": w1 if i % 2 == 0 else w2}}, "transcription": "un nɔ́" if i % 2 == 0 else "ɖu nǔ"}}
    for i in range(8)
]

def fake_split_by_node(ds, rank, world_size):
    rows = list(ds)
    # Force strongly skewed train shards (7 vs 3) and balanced val shards (4 vs 4).
    if len(rows) == 10:
        sub = rows[:7] if rank == 0 else rows[7:]
    else:
        mid = len(rows) // 2
        sub = rows[:mid] if rank == 0 else rows[mid:]
    return IterableDataset.from_generator(lambda: (r for r in sub))

def fake_load_dataset(dataset_id, *args, split="train", streaming=False, **kwargs):
    rows = shard_rows if "train" in split else val_rows
    return IterableDataset.from_generator(lambda: (r for r in rows))

vocab_dir = Path({str(vocab_dir)!r})
exp_dir = Path({str(exp_dir)!r})
vocab = json.loads((vocab_dir / "vocab.json").read_text())
cfg = Wav2Vec2BertConfig(
    vocab_size=len(vocab),
    pad_token_id=vocab["[PAD]"],
    hidden_size=16,
    num_hidden_layers=1,
    num_attention_heads=2,
    intermediate_size=32,
    conv_kernel_size=3,
    add_adapter=True,
    adapter_kernel_size=3,
    adapter_stride=2,
    num_adapter_layers=1,
    ctc_loss_reduction="mean",
    ctc_zero_infinity=True,
)

val_steps = []
orig_on_val_end = None
from fongbe_ctc.callbacks import HFCheckpointSyncCallback
orig_cb_val_end = HFCheckpointSyncCallback.on_validation_end

def wrapped_val_end(self, trainer, pl_module):
    if getattr(trainer, "is_global_zero", True) and not getattr(trainer, "sanity_checking", False):
        val_steps.append(int(trainer.global_step))
    return orig_cb_val_end(self, trainer, pl_module)

mock_api = MagicMock()
with (
    patch.object(ctc_data, "split_dataset_by_node", side_effect=fake_split_by_node),
    patch("huggingface_hub.HfApi", return_value=mock_api),
    patch.object(HFCheckpointSyncCallback, "on_validation_end", wrapped_val_end),
):
    trainer, lit_model = train_ctc(
        vocab_dir=vocab_dir,
        exp_dir=exp_dir,
        run_name="ddp-smoke",
        repo_id="nolimitsxl/osusu-asr",
        model=Wav2Vec2BertForCTC(cfg),
        model_name="facebook/w2v-bert-2.0",
        batch_size=1,
        val_batch_size=1,
        accumulate_grad_batches=1,
        num_workers=0,
        lr=1e-4,
        num_epochs=1,
        batches_per_epoch=20,
        val_check_interval=0.25,
        limit_val_batches=4,
        save_top_k=2,
        save_last=True,
        save_weights_only=False,
        streaming=True,
        load_dataset_fn=fake_load_dataset,
        local_files_only=True,
        accelerator="cpu",
        devices=2,
    )
    if trainer.is_global_zero:
        assert trainer.global_step == 20, f"expected 20 got {{trainer.global_step}}"
        assert val_steps == [5, 10, 15, 20], f"expected [5, 10, 15, 20] got {{val_steps}}"
        assert mock_api.upload_folder.call_count == 4, f"expected 4 uploads got {{mock_api.upload_folder.call_count}}"
        ckpts = sorted(p.name for p in (exp_dir / "checkpoints").glob("*.ckpt"))
        assert "last.ckpt" in ckpts, ckpts
        assert len(ckpts) <= 3, f"expected last + <=2 top-k, got {{ckpts}}"

    # Verify seamless resume from last.ckpt via ckpt_path to 2 virtual epochs (step 40)
    val_steps_resumed = []
    def wrapped_val_end2(self, tr, pm):
        if getattr(tr, "is_global_zero", True) and not getattr(tr, "sanity_checking", False):
            val_steps_resumed.append(int(tr.global_step))
        return orig_cb_val_end(self, tr, pm)

    with patch.object(HFCheckpointSyncCallback, "on_validation_end", wrapped_val_end2):
        trainer2, _ = train_ctc(
            vocab_dir=vocab_dir,
            exp_dir=exp_dir,
            run_name="ddp-smoke",
            repo_id="nolimitsxl/osusu-asr",
            model=Wav2Vec2BertForCTC(cfg),
            model_name="facebook/w2v-bert-2.0",
            batch_size=1,
            val_batch_size=1,
            accumulate_grad_batches=1,
            num_workers=0,
            lr=1e-4,
            num_epochs=2,
            batches_per_epoch=20,
            val_check_interval=0.25,
            limit_val_batches=4,
            save_top_k=2,
            save_last=True,
            save_weights_only=False,
            ckpt_path=str(exp_dir / "checkpoints" / "last.ckpt"),
            streaming=True,
            load_dataset_fn=fake_load_dataset,
            local_files_only=True,
            accelerator="cpu",
            devices=2,
        )
        if trainer2.is_global_zero:
            assert trainer2.global_step == 40, f"expected 40 got {{trainer2.global_step}}"
            assert val_steps_resumed == [25, 30, 35, 40], f"expected [25, 30, 35, 40] got {{val_steps_resumed}}"
print("DDP_SMOKE_OK")
""",
        encoding="utf-8",
    )
    proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\\n{proc.stdout}\\nSTDERR:\\n{proc.stderr}"
    assert "DDP_SMOKE_OK" in proc.stdout


def test_layerdrop_zero_differential_lm_head_lr_and_safe_delete_patterns(tmp_path):
    vocab_dir = tmp_path / "vocab_lr"
    vocab, processor = build_and_save_vocab(vocab_dir, texts=["un nɔ́ à ɖu nǔ"])

    cfg_with_drop = Wav2Vec2BertConfig(
        vocab_size=len(vocab),
        pad_token_id=vocab["[PAD]"],
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        conv_kernel_size=3,
        add_adapter=True,
        adapter_kernel_size=3,
        adapter_stride=2,
        num_adapter_layers=1,
        layerdrop=0.1,
        final_dropout=0.1,
    )
    with (
        patch("fongbe_ctc.model.AutoConfig.from_pretrained", return_value=cfg_with_drop),
        patch(
            "fongbe_ctc.model.Wav2Vec2BertForCTC.from_pretrained",
            side_effect=lambda *a, **k: Wav2Vec2BertForCTC(k["config"]),
        ),
    ):
        loaded = _load_hf_ctc_model("facebook/w2v-bert-2.0", tokenizer=processor.tokenizer, local_files_only=True)
    assert loaded.config.layerdrop == 0.0
    assert loaded.config.final_dropout == 0.0

    lit = FongbeCTCLightningModule(
        tokenizer=processor.tokenizer,
        model=loaded,
        lr=5e-5,
        weight_decay=1e-3,
        total_steps=100,
        gradient_checkpointing=False,
    )
    opt_cfg = lit.configure_optimizers()
    opt = opt_cfg["optimizer"]
    sched = opt_cfg["lr_scheduler"]["scheduler"]

    assert len(opt.param_groups) == 2
    head_ids = {id(p) for p in lit.model.lm_head.parameters()}
    base_group, head_group = opt.param_groups
    assert all(id(p) not in head_ids for p in base_group["params"])
    assert {id(p) for p in head_group["params"]} == head_ids
    assert sched.base_lrs[0] == pytest.approx(5e-5)
    assert sched.base_lrs[1] == pytest.approx(2.5e-4)
    assert head_group["lr"] == pytest.approx(base_group["lr"] * 5.0)
    assert base_group["weight_decay"] == pytest.approx(1e-3)
    assert head_group["weight_decay"] == pytest.approx(1e-3)

    # Verify TriStageLRScheduler preserves 5x ratio across warmup and hold
    for _ in range(10):
        opt.step()
        sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(5e-5)
    assert opt.param_groups[1]["lr"] == pytest.approx(2.5e-4)

    # Verify _upload_sync does not wipe remote checkpoints when local checkpoints/ is empty
    exp_dir = tmp_path / "exp_safe_del"
    ckpt_dir = exp_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mock_api = MagicMock()
    sync_cb = HFCheckpointSyncCallback(repo_id="org/repo", exp_dir=exp_dir, path_in_repo="ctc")
    sync_cb._api = mock_api

    sync_cb._upload_sync()
    assert mock_api.upload_folder.call_args.kwargs["delete_patterns"] is None

    (ckpt_dir / "last.ckpt").write_bytes(b"ckpt")
    sync_cb._upload_sync()
    assert mock_api.upload_folder.call_args.kwargs["delete_patterns"] == ["checkpoints/*.ckpt"]


def test_omniasr_blank_token_id_strips_attention_mask_and_5x_head_lr(tmp_path):
    vocab_dir = tmp_path / "vocab_omni"
    vocab, processor = build_and_save_vocab(vocab_dir, texts=["un nɔ́ à ɖu nǔ"])
    pad_id = int(processor.tokenizer.pad_token_id)

    class _DummyOmniConfig:
        model_type = "omniasr_ctc"
        vocab_size = 10
        pad_token_id = 0
        blank_token_id = 0
        ctc_loss_reduction = "sum"
        ctc_zero_infinity = False
        mask_time_prob = 0.0
        mask_feature_prob = 0.0

    class _DummyOmniModel(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.backbone = torch.nn.Linear(8, 16)
            self.proj = torch.nn.Linear(16, len(vocab))
            self.seen_kwargs = None

        def forward(self, input_values, labels=None):
            self.seen_kwargs = {"input_values": input_values, "labels": labels}
            logits = self.proj(torch.tanh(self.backbone(input_values)))
            return SimpleNamespace(logits=logits, loss=logits.sum() * 0.0)

    # Path 1: _load_hf_ctc_model sets blank_token_id == tokenizer.pad_token_id
    omni_cfg = _DummyOmniConfig()
    with (
        patch("fongbe_ctc.model.AutoConfig.from_pretrained", return_value=omni_cfg),
        patch(
            "fongbe_ctc.model.AutoModelForCTC.from_pretrained",
            side_effect=lambda *a, **k: _DummyOmniModel(k["config"]),
        ),
    ):
        loaded_omni = _load_hf_ctc_model(
            "hf-audio/omniasr-ctc-300m-v2",
            tokenizer=processor.tokenizer,
            model_family="omniasr",
            local_files_only=True,
        )
    assert loaded_omni.config.blank_token_id == pad_id
    assert loaded_omni.config.pad_token_id == pad_id

    # Path 2: pre-built model passed directly into FongbeCTCLightningModule
    prebuilt_cfg = _DummyOmniConfig()
    prebuilt_model = _DummyOmniModel(prebuilt_cfg)
    lit = FongbeCTCLightningModule(
        tokenizer=processor.tokenizer,
        model=prebuilt_model,
        lr=4e-5,
        total_steps=100,
        gradient_checkpointing=False,
    )
    assert lit.model.config.blank_token_id == pad_id

    # forward() must omit attention_mask (no TypeError when passing batch with attention_mask)
    batch_with_mask = {
        "input_values": torch.randn(2, 10, 8),
        "attention_mask": torch.ones(2, 10, dtype=torch.long),
        "labels": torch.tensor([[1, 2], [2, 1]], dtype=torch.long),
    }
    out = lit(**batch_with_mask)
    assert out.logits.shape == (2, 10, len(vocab))
    assert prebuilt_model.seen_kwargs is not None
    assert "attention_mask" not in prebuilt_model.seen_kwargs

    # Even if forward() accepts **kwargs, model_type == "omniasr_ctc" must still strip attention_mask
    class _OmniKwargsModel(_DummyOmniModel):
        def forward(self, input_values, attention_mask=None, **kwargs):
            if attention_mask is not None:
                raise TypeError("got multiple values for keyword argument 'attention_mask'")
            return super().forward(input_values=input_values, labels=kwargs.get("labels"))

    lit_kw = FongbeCTCLightningModule(
        tokenizer=processor.tokenizer,
        model=_OmniKwargsModel(_DummyOmniConfig()),
        lr=4e-5,
        total_steps=100,
        gradient_checkpointing=False,
    )
    lit_kw(**batch_with_mask)

    # 5x LR head param group must match proj / ctc_head / final linear head
    opt = lit.configure_optimizers()["optimizer"]
    sched = lit.configure_optimizers()["lr_scheduler"]["scheduler"]
    assert len(opt.param_groups) == 2
    assert sched.base_lrs == pytest.approx([4e-5, 2e-4])
    assert {id(p) for p in opt.param_groups[1]["params"]} == {id(p) for p in prebuilt_model.proj.parameters()}

    class _CustomHeadModel(_DummyOmniModel):
        def __init__(self, config):
            torch.nn.Module.__init__(self)
            self.config = config
            self.backbone = torch.nn.Linear(8, 16)
            self.classifier = torch.nn.Linear(16, len(vocab))

    custom_model = _CustomHeadModel(_DummyOmniConfig())
    lit_custom = FongbeCTCLightningModule(
        tokenizer=processor.tokenizer,
        model=custom_model,
        lr=3e-5,
        total_steps=100,
        gradient_checkpointing=False,
    )
    sched_custom = lit_custom.configure_optimizers()["lr_scheduler"]["scheduler"]
    opt_custom = sched_custom.optimizer
    assert sched_custom.base_lrs == pytest.approx([3e-5, 1.5e-4])
    assert {id(p) for p in opt_custom.param_groups[1]["params"]} == {
        id(p) for p in custom_model.classifier.parameters()
    }


def test_omniasr_1step_forward_backward_conv1d_and_2d_safeguard(tmp_path):
    vocab_dir = tmp_path / "vocab_omni_fb"
    vocab, processor = build_and_save_vocab(vocab_dir, texts=["Un nɔ́ à ɖu nǔ kpó mǐ."])
    pad_id = int(processor.tokenizer.pad_token_id)

    wav1 = _wav_bytes(0.8, sr=16000)
    wav2 = _wav_bytes(1.0, sr=16000)
    train_records = [
        {"id": "o1", "audio": {"bytes": wav1}, "transcription": "un nɔ́", "duration": 0.8},
        {"id": "o2", "audio": {"bytes": wav2}, "transcription": "ɖu nǔ", "duration": 1.0},
    ]
    val_records = [train_records[0]]
    dm = FongbeCTCDataModule(
        vocab_dir,
        model_name="hf-audio/omniasr-ctc-300m-v2",
        model_family="omniasr",
        batch_size=2,
        num_workers=0,
        max_duration=45.0,
        streaming=False,
        global_outlier_sigma=None,
        local_files_only=True,
        train_records=train_records,
        val_records=val_records,
    )
    dm.setup()
    batch = next(iter(dm.train_dataloader()))
    assert batch["input_values"].shape == (2, 1, 16000)
    assert "padding_mask" in batch

    try:
        from transformers import OmniASRConfig, OmniASRForCTC

        omni_cfg = OmniASRConfig(
            vocab_size=len(vocab),
            pad_token_id=pad_id,
            blank_token_id=pad_id,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=64,
        )
        omni_model = OmniASRForCTC(omni_cfg)
    except ImportError:
        class _ConvSubsamplingOmniForCTC(torch.nn.Module):
            def __init__(self, vocab_size: int, blank_id: int):
                super().__init__()
                self.config = SimpleNamespace(
                    model_type="omniasr_ctc",
                    vocab_size=vocab_size,
                    pad_token_id=blank_id,
                    blank_token_id=blank_id,
                    ctc_loss_reduction="mean",
                    ctc_zero_infinity=True,
                )
                # Explicit in_channels=1 Conv1d subsampling matching OmniASRForCTC (batch, 1, samples)
                self.conv = torch.nn.Sequential(
                    torch.nn.Conv1d(1, 16, kernel_size=10, stride=5),
                    torch.nn.GELU(),
                    torch.nn.Conv1d(16, 16, kernel_size=8, stride=4),
                    torch.nn.GELU(),
                )
                self.ctc_head = torch.nn.Linear(16, vocab_size)

            def forward(self, input_values: torch.Tensor, padding_mask: torch.Tensor | None = None, labels: torch.Tensor | None = None):
                del padding_mask
                feats = self.conv(input_values).transpose(1, 2)  # (B, T_out, 16)
                logits = self.ctc_head(feats)
                loss = None
                if labels is not None:
                    log_probs = torch.nn.functional.log_softmax(logits, dim=-1).transpose(0, 1)
                    in_lens = torch.full((logits.shape[0],), logits.shape[1], dtype=torch.long, device=logits.device)
                    target_mask = labels != -100
                    tgt_lens = target_mask.sum(dim=-1)
                    flat_targets = labels[target_mask]
                    loss = torch.nn.functional.ctc_loss(
                        log_probs,
                        flat_targets,
                        in_lens,
                        tgt_lens,
                        blank=int(self.config.blank_token_id),
                        reduction="mean",
                        zero_infinity=True,
                    )
                return SimpleNamespace(logits=logits, loss=loss)

        omni_model = _ConvSubsamplingOmniForCTC(vocab_size=len(vocab), blank_id=pad_id)

    lit = FongbeCTCLightningModule(
        tokenizer=processor.tokenizer,
        model=omni_model,
        lr=4e-5,
        total_steps=10,
        gradient_checkpointing=False,
    )
    opt = lit.configure_optimizers()["optimizer"]
    opt.zero_grad()
    loss = lit.training_step(batch, 0)
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in lit.model.parameters())

    # Verify 2D input_values safeguard auto-unsqueezes to (2, 1, samples) and omits attention_mask
    out_2d = lit(
        input_values=batch["input_values"].squeeze(1),
        padding_mask=batch["padding_mask"],
        attention_mask=torch.ones(2, 16000, dtype=torch.long),
        labels=batch["labels"],
    )
    assert out_2d.logits.shape[0] == 2
    assert torch.isfinite(out_2d.loss)
