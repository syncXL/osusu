import csv
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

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
from fongbe_ctc.data import CTCDataCollator, FongbeCTCDataModule
from fongbe_ctc.model import (
    FongbeCTCLightningModule,
    TriStageLRScheduler,
    _load_hf_ctc_model,
    tri_stage_lr_scale,
)
from fongbe_ctc.train import (
    build_ctc_trainer_and_model,
    parse_step_from_ckpt,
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
    assert batch_omni["input_values"].ndim == 2
    assert batch_omni["input_values"].shape == (2, int(1.2 * 16000))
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
    mock_api.upload_folder.assert_called()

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
    assert "FongbeCTCLightningModule is_gradient_checkpointing=True" in captured_stdout
    assert "Checkpointed layers: 2" in captured_stdout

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
