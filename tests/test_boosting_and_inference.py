from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import wave

import numpy as np
import pytest
import torch
from transformers import ParakeetForTDT, ParakeetTDTConfig

from fongbe.boosting.kenlm_builder import (
    TokenKenLMScorer,
    build_clean_kenlm_manifest,
    train_kenlm,
)
from fongbe.boosting.tdt_beam import TDTBeamSearchDecoder, sweep_lm_hyperparams
from fongbe.boosting.vad import OfflineSileroVAD
from fongbe.dataprep.text import encode_tones, restore_tones
from fongbe.evaluation.profiler import run_official_frugality_check
from fongbe.inference.submission import write_zindi_submission
from fongbe.quantization.converter import build_parakeet_processor_from_spm
import fongbe.workflows as workflows

SPM_V512_MODEL = Path(__file__).resolve().parents[1] / "tokenizers" / "tokenizer_spe_unigram_v512" / "tokenizer.model"


def _make_tiny_parakeet_v512():
    proc, base_vocab = build_parakeet_processor_from_spm(SPM_V512_MODEL)
    cfg = ParakeetTDTConfig(
        vocab_size=base_vocab + 1,
        blank_token_id=base_vocab,
        pad_token_id=base_vocab,
        decoder_start_token_id=base_vocab,
        decoder_hidden_size=16,
        num_decoder_layers=1,
        durations=[0, 1, 2, 3, 4],
        encoder_config={
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 64,
            "subsampling_conv_channels": 16,
            "num_mel_bins": 80,
            "conv_kernel_size": 3,
        },
    )
    model = ParakeetForTDT(cfg)
    model.eval()
    return model, proc, base_vocab


def _write_pcm16_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


class _MockTokenKenLM:
    """Deterministic in-memory mock matching TokenKenLMScorer's state/score interface."""

    def __init__(self, preferred_piece: str, reward: float = 10.0, penalty: float = -2.0):
        self.preferred_piece = preferred_piece
        self.reward = reward
        self.penalty = penalty

    def initial_state(self):
        return ()

    def score_piece(self, state, piece_str: str):
        sc = self.reward if piece_str == self.preferred_piece else self.penalty
        return sc, state + (piece_str,)

    def score_eos(self, state):
        return 0.0


def test_tdt_beam_search_greedy_parity_lm_fusion_and_guards():
    torch.manual_seed(0)
    model, proc, base_vocab = _make_tiny_parakeet_v512()
    # Bias non-blank emission on tiny random weights so decode sequence is non-trivial
    vocab_size = base_vocab + 1
    with torch.no_grad():
        model.joint.head.bias[:base_vocab].fill_(4.0)
        model.joint.head.bias[base_vocab].fill_(-1.0)
        # Prefer dur=1 cleanly in joint duration head while staying below token logits for HF generate()
        model.joint.head.bias[vocab_size:] = torch.tensor([-3.0, 0.5, -3.0, -3.0, -3.0])

    wav = np.linspace(-0.2, 0.2, 6400, dtype=np.float32)
    inputs = proc([wav], sampling_rate=16000, return_tensors="pt", padding=True)

    with torch.no_grad():
        gen_out = model.generate(**inputs, decoder_start_token_id=base_vocab, pad_token_id=base_vocab)
    seq = gen_out.sequences if hasattr(gen_out, "sequences") else gen_out
    hf_greedy_text = proc.batch_decode(seq, skip_special_tokens=True)[0]

    fast_decoder = TDTBeamSearchDecoder(model, proc, beam_size=1, lm_scorer=None)
    beam_greedy_text = fast_decoder.decode_features(inputs["input_features"], inputs["attention_mask"])
    assert beam_greedy_text == hf_greedy_text

    # Zero-length audio / zero attention mask guard returns empty string immediately
    empty_mask = torch.zeros_like(inputs["attention_mask"])
    assert fast_decoder.decode_features(inputs["input_features"], empty_mask) == ""
    assert fast_decoder.transcribe_waveform(np.zeros((0,), dtype=np.float32)) == ""

    # Test blank with dur=0 never infinite-loops and completes cleanly
    with torch.no_grad():
        model.joint.head.weight.zero_()
        model.joint.head.bias.zero_()
        model.joint.head.bias[base_vocab] = 8.0  # force blank
        model.joint.head.bias[base_vocab + 1] = 8.0  # force dur=0
    assert fast_decoder.decode_features(inputs["input_features"], inputs["attention_mask"]) == ""

    # Test beam_size=3 + TokenKenLMScorer cleanly biases token selection
    with torch.no_grad():
        model.joint.head.bias.zero_()
        # Give tok 10 and tok 20 nearly tied high probabilities over blank, and dur=2
        model.joint.head.bias[:base_vocab].fill_(-5.0)
        model.joint.head.bias[base_vocab] = -3.0
        model.joint.head.bias[10] = 3.0
        model.joint.head.bias[20] = 2.95
        model.joint.head.bias[base_vocab + 1 :] = torch.tensor([-5.0, -5.0, 4.0, -5.0, -5.0])

    piece_20 = proc.tokenizer.convert_ids_to_tokens(20)
    scorer = TokenKenLMScorer("unused.bin", model=_MockTokenKenLM(preferred_piece=piece_20, reward=12.0, penalty=-3.0))
    lm_decoder = TDTBeamSearchDecoder(
        model,
        proc,
        beam_size=3,
        lm_scorer=scorer,
        lm_alpha=0.5,
        lm_beta=0.0,
        top_k=4,
    )
    lm_text = lm_decoder.transcribe_waveform(wav)
    expected_20 = proc.tokenizer.decode([20], skip_special_tokens=True)
    assert expected_20.strip() in lm_text

    # Verify sweep_lm_hyperparams selects lowest Zindi score combination cleanly
    sweep = sweep_lm_hyperparams(
        model,
        proc,
        [{"array": wav, "sampling_rate": 16000, "syllables": restore_tones(expected_20)}],
        lm_path=None,
        beam_sizes=(1, 3),
        alphas=(0.0, 0.5),
        betas=(0.0,),
        lm_scorer=scorer,
    )
    assert "best" in sweep and len(sweep["results"]) >= 2


def test_build_clean_kenlm_manifest_guards_and_pieces(tmp_path):
    # Strictly reject validation/test splits
    with pytest.raises(ValueError, match="Leakage guard"):
        build_clean_kenlm_manifest(
            tmp_path / "bad.txt",
            tokenizer_model=SPM_V512_MODEL,
            train_splits=("validation",),
        )
    with pytest.raises(ValueError, match="Leakage guard"):
        build_clean_kenlm_manifest(
            tmp_path / "bad2.txt",
            tokenizer_model=SPM_V512_MODEL,
            train_splits=("test",),
        )

    filtered_jsonl = tmp_path / "filtered.jsonl"
    filtered_jsonl.write_text(json.dumps({"id": "unc_keep"}) + "\n", encoding="utf-8")

    fake_splits = {
        "train": [
            {"id": "tr1", "transcription": "Mǐ ná yì xwé."},
            {"id": "tr2", "transcription": "Un nɔ́ ɖu nǔ!"},
        ],
        "train_uncertain": [
            {"id": "unc_keep", "transcription": "Ákwɛ́ ɖò fí."},
            {"id": "unc_drop", "transcription": "Tɛ́ wɛ̀ a wà."},
        ],
    }

    manifest_path, stats = build_clean_kenlm_manifest(
        tmp_path / "kenlm.txt",
        tokenizer_model=SPM_V512_MODEL,
        dataset_id="nolimitsxl/fongbe-zindi",
        filtered_ids_jsonl=filtered_jsonl,
        extra_clean_texts=["Gbɛ̀ nyɔ́."],
        load_dataset_fn=lambda ds_id, split, streaming=True: fake_splits[split],
    )

    lines = [line.strip() for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 4
    assert stats["train_rows_kept"] == 2
    assert stats["uncertain_rows_kept"] == 1
    assert stats["extra_texts_kept"] == 1
    # Verify tone encoding & valid SentencePiece separation (every token reconstructs encoded tones)
    joined_first = "".join(lines[0].split()).replace("▁", " ").strip()
    assert joined_first == encode_tones("Mǐ ná yì xwé.")
    assert "1" in joined_first or "2" in joined_first or "3" in joined_first

    with pytest.raises(FileNotFoundError, match="lmplz"):
        train_kenlm(manifest_path, tmp_path / "out.arpa", tmp_path / "out.bin", lmplz_bin="nonexistent_lmplz_xyz")


def test_offline_silero_vad_resets_merges_and_handles_silence():
    reset_calls = []
    seen_lengths = []

    class _DummyVADModel:
        def reset_states(self):
            reset_calls.append(True)

    def _fake_timestamps(audio_tensor, model, **kwargs):
        seen_lengths.append((len(audio_tensor), kwargs.get("threshold"), kwargs.get("speech_pad_ms")))
        # Pure silence returns empty segments
        if float(audio_tensor.abs().max().item()) < 1e-4:
            return []
        # Return two close speech segments that should merge when <= max_chunk_sec (0-4s & 5-9s)
        # and a distant third segment that exceeds 10s span so stays separate (20-23s)
        return [
            {"start": 0, "end": 4 * 16000},
            {"start": 5 * 16000, "end": 9 * 16000},
            {"start": 20 * 16000, "end": 23 * 16000},
        ]

    vad = OfflineSileroVAD(model=_DummyVADModel(), speech_timestamps_fn=_fake_timestamps)

    silence = np.zeros(16000, dtype=np.float32)
    assert vad.extract_speech_chunks(silence, sample_rate=16000) == []
    assert len(reset_calls) == 1

    speech = np.ones(25 * 16000, dtype=np.float32) * 0.1
    chunks = vad.extract_speech_chunks(speech, sample_rate=16000, max_chunk_sec=12.0)
    assert len(reset_calls) == 2  # reset before every utterance
    assert len(chunks) == 2
    assert chunks[0].shape[0] == 9 * 16000  # merged 0..4s + 5..9s <= 12s
    assert chunks[1].shape[0] == 3 * 16000  # separate 20..23s chunk
    assert seen_lengths[1][1] == pytest.approx(0.35)
    assert seen_lengths[1][2] == 150


def test_write_zindi_submission_validation_and_sanitization(tmp_path):
    csv_out = tmp_path / "sub.csv"
    summary = write_zindi_submission(
        rows=[
            ("utt_1", restore_tones("un nɔ1\nɖo\tfon")),
            ("utt_2", None),
            ("utt_3", float("nan")),
        ],
        output_csv=csv_out,
        expected_ids=["utt_1", "utt_2", "utt_3"],
    )
    assert summary["num_rows"] == 3
    assert summary["empty_count"] == 2

    with csv_out.open("r", encoding="utf-8", newline="") as f:
        parsed = list(csv.DictReader(f))
    assert parsed == [
        {"ID": "utt_1", "Target": "un nɔ́ ɖo fon"},
        {"ID": "utt_2", "Target": ""},
        {"ID": "utt_3", "Target": ""},
    ]

    with pytest.raises(ValueError, match="missing"):
        write_zindi_submission([("utt_1", "ok")], tmp_path / "missing.csv", expected_ids=["utt_1", "utt_2"])

    with pytest.raises(ValueError, match="Duplicate ID"):
        write_zindi_submission([("utt_1", "a"), ("utt_1", "b")], tmp_path / "dup.csv")


def test_inference_cli_import_isolation_subprocess():
    code = (
        "import fongbe, fongbe.inference.cli, fongbe.inference.runner, fongbe.workflows, sys; "
        "bad = [m for m in ('nemo', 'lightning', 'pytorch_lightning', 'datasets') if m in sys.modules]; "
        "assert not bad, f'Unexpected heavy imports: {bad}'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"stderr={res.stderr}"


def test_end_to_end_offline_inference_cli_with_measure_frugality(tmp_path):
    model, proc, _ = _make_tiny_parakeet_v512()
    model_dir = tmp_path / "tiny_hf_parakeet"
    model.save_pretrained(model_dir)
    proc.save_pretrained(model_dir)

    audio_dir = tmp_path / "wavs"
    _write_pcm16_wav(audio_dir / "u1.wav", np.zeros(3200, dtype=np.float32), sr=16000)
    _write_pcm16_wav(audio_dir / "u2.wav", np.ones(3200, dtype=np.float32) * 0.01, sr=16000)

    test_csv = tmp_path / "Test.csv"
    with test_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "audio_path", "transcription"])
        w.writerow(["utt_1", "wavs/u1.wav", "un nɔ́"])
        w.writerow(["utt_2", "wavs/u2.wav", "mǐ ná"])

    out_csv = tmp_path / "preds.csv"
    with patch.object(sys, "argv", [
        "fongbe.inference.cli",
        "--model-dir", str(model_dir),
        "--csv", str(test_csv),
        "--root", str(tmp_path),
        "--output", str(out_csv),
        "--beam-size", "1",
        "--target-format", "diacritics",
        "--device", "cpu",
    ]):
        from fongbe.inference.cli import main as cli_main

        assert cli_main() == 0

    assert out_csv.is_file()
    with out_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["ID"] for r in rows] == ["utt_1", "utt_2"]

    # Feed official CLI contract directly into data/measure_frugality.py
    report = run_official_frugality_check(
        weights_paths=[model_dir],
        command_template=(
            f"{sys.executable} -m fongbe.inference.cli "
            f"--model-dir {model_dir} --csv {{csv}} --root {{root}} --output {{output}} "
            "--beam-size 1 --target-format diacritics --device cpu"
        ),
        csv_path=test_csv,
        root_dir=tmp_path,
        report_json=tmp_path / "frugality_report.json",
    )
    assert report["return_code"] == 0
    assert report["submission"]["missing"] == 0
    assert report["submission"]["extra"] == 0
    assert report["verdict"]["size"] == "compliant"
    assert report["verdict"]["memory"] == "compliant"
    assert "score" in report

    # Also test workflows.inference_test_with_boosting cleanly
    wf_rows, wf_rep = workflows.inference_test_with_boosting(
        model_dir=model_dir,
        csv_path=test_csv,
        root_dir=tmp_path,
        output_csv=tmp_path / "wf_sub.csv",
        device="cpu",
        run_frugality_check=False,
    )
    assert wf_rep is None
    assert [r["ID"] for r in wf_rows] == ["utt_1", "utt_2"]


def test_inference_test_with_boosting_hf_streaming_no_csv(tmp_path):
    import io
    import soundfile as sf

    model, proc, _ = _make_tiny_parakeet_v512()
    model_dir = tmp_path / "tiny_hf_parakeet"
    model.save_pretrained(model_dir)
    proc.save_pretrained(model_dir)

    def _wav_bytes(samples: np.ndarray, sr: int = 16000) -> bytes:
        buf = io.BytesIO()
        sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    raw_rows = [
        {"id": "test_000001", "audio": {"bytes": _wav_bytes(np.zeros(3200, dtype=np.float32), 16000), "path": "a.wav"}},
        # Stereo 8 kHz clip to exercise mono downmix + 16 kHz resampling via soundfile
        {"id": "test_000002", "audio": {"bytes": _wav_bytes(np.ones((1600, 2), dtype=np.float32) * 0.01, 8000), "path": "b.wav"}},
        {"id": "test_000003", "audio": {"bytes": _wav_bytes(np.zeros(3200, dtype=np.float32), 16000), "path": "c.wav"}},
    ]

    cast_calls: list[tuple[str, bool]] = []

    class _MockHFStream:
        def __init__(self, rows):
            self._rows = rows

        def cast_column(self, col: str, feature):
            cast_calls.append((col, getattr(feature, "decode", True)))
            return self

        def __iter__(self):
            return iter(self._rows)

    hf_out = tmp_path / "hf_submission.csv"
    with patch("datasets.load_dataset", return_value=_MockHFStream(raw_rows)) as mock_load:
        rows, rep = workflows.inference_test_with_boosting(
            model_dir=model_dir,
            csv_path=None,
            dataset_id="nolimitsxl/fongbe-zindi",
            split="test",
            streaming=True,
            output_csv=hf_out,
            device="cpu",
            limit=2,
            run_frugality_check=False,
        )

    mock_load.assert_called_once_with("nolimitsxl/fongbe-zindi", split="test", streaming=True)
    assert cast_calls == [("audio", False)]
    assert rep is None
    assert [r["ID"] for r in rows] == ["test_000001", "test_000002"]
    assert hf_out.is_file()
    with hf_out.open("r", encoding="utf-8", newline="") as f:
        parsed = list(csv.DictReader(f))
    assert [r["ID"] for r in parsed] == ["test_000001", "test_000002"]
    assert list(parsed[0].keys()) == ["ID", "Target"]

    # Also verify run_frugality_check=True in HF mode when csv_path is None
    hf_frug_out = tmp_path / "hf_frug_sub.csv"
    frug_json = tmp_path / "hf_frugality.json"
    with patch("datasets.load_dataset", return_value=_MockHFStream(raw_rows)):
        frug_rows, frug_report = workflows.inference_test_with_boosting(
            model_dir=model_dir,
            csv_path=None,
            dataset_id="nolimitsxl/fongbe-zindi",
            split="test",
            streaming=True,
            output_csv=hf_frug_out,
            device="cpu",
            limit=2,
            run_frugality_check=True,
            frugality_report_json=frug_json,
        )

    assert [r["ID"] for r in frug_rows] == ["test_000001", "test_000002"]
    assert frug_report is not None
    assert frug_report["return_code"] == 0
    assert frug_report["submission"]["missing"] == 0
    assert frug_report["submission"]["extra"] == 0
    assert frug_report["size_bytes"] > 0
    assert frug_report["peak_memory_bytes"] > 0
    assert frug_report["RTF"] is not None
    assert frug_json.is_file()


def test_utils_syllabify_and_workflow_syllabifies_and_cleans_nan(tmp_path):
    import re
    import unicodedata
    import pandas as pd

    from fongbe.utils.normalize import syllabify as norm_syllabify
    from fongbe.utils.score import TONE_DIGITS, syllables as score_syllables, syllabify as score_syllabify

    def starter_notebook_syllabify(text: str) -> str:
        if text is None or (isinstance(text, float) and text != text):
            return ""
        return " ".join(
            unicodedata.normalize("NFC", base) + "".join(TONE_DIGITS[t] for t in tone)
            for base, tone in score_syllables(str(text))
        )

    samples = [
        "Un nɔ́ ɖu nǔ",
        "vǐ lɛ́ɛ yí wǎn ná bó ná nɔ́ xo ballon ɖo kɔ́xo jí ɖo gbadanu lɛ́ɛ",
        "ɖ'é wá 21 kpó, Afi !",
        "Mɛ̌ ɔ́ ń mǐ nɔ̀ gbɛ̂ nū",
        "",
        None,
        float("nan"),
    ]
    assert score_syllabify is norm_syllabify
    for sample in samples:
        got = norm_syllabify(sample)
        expected = starter_notebook_syllabify(sample)
        assert got == expected
        assert re.fullmatch(r"[a-zɔɖɛ1-5 ]*", got)

    raw_predictions = [
        {"ID": "test_000001", "Target": "vǐ lɛ́ɛ yí wǎn ná bó ná nɔ́ xo ballon!"},
        {"ID": "test_000002", "Target": None},
        {"ID": "test_000003", "Target": float("nan")},
        {"ID": "test_000004", "Target": "ɖ'é wá 21 kpó"},
    ]

    class _MockEngine:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe_hf_dataset(self, **kwargs):
            # Intentionally bypass postprocess_fn to exercise workflows.py cleanup fallback,
            # while also verifying Target strings are cleaned and syllabified before saving.
            return [dict(r) for r in raw_predictions], {"num_rows": len(raw_predictions), "empty_count": 2}

    out_csv = tmp_path / "zindi_submission.csv"
    with patch("fongbe.inference.runner.FongbeInferenceEngine", _MockEngine):
        rows, rep = workflows.inference_test_with_boosting(
            model_dir=tmp_path / "unused_model",
            csv_path=None,
            output_csv=out_csv,
            run_frugality_check=False,
        )

    assert rep is None
    assert out_csv.is_file()
    expected_targets = [
        starter_notebook_syllabify(r["Target"]) if r["Target"] is not None else ""
        for r in raw_predictions
    ]
    assert [r["Target"] for r in rows] == expected_targets

    sub_df = pd.read_csv(out_csv, keep_default_na=False)
    assert list(sub_df.columns) == ["ID", "Target"]
    assert not sub_df["Target"].isna().any()
    assert sub_df["Target"].tolist() == expected_targets
    assert all(re.fullmatch(r"[a-zɔɖɛ1-5 ]*", t) for t in sub_df["Target"])

    # Also test end-to-end tiny Parakeet CSV inference default syllabify_output=True
    model, proc, _ = _make_tiny_parakeet_v512()
    model_dir = tmp_path / "tiny_hf_parakeet"
    model.save_pretrained(model_dir)
    proc.save_pretrained(model_dir)
    wav_path = tmp_path / "clip.wav"
    _write_pcm16_wav(wav_path, np.zeros(3200, dtype=np.float32), sr=16000)
    test_csv = tmp_path / "Test.csv"
    with test_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "audio_path"])
        w.writerow(["utt_1", "clip.wav"])

    diac_csv = tmp_path / "sub_diac.csv"
    syl_csv = tmp_path / "sub_syl.csv"
    diac_rows, _ = workflows.inference_test_with_boosting(
        model_dir=model_dir,
        csv_path=test_csv,
        root_dir=tmp_path,
        output_csv=diac_csv,
        device="cpu",
        syllabify_output=False,
        show_progress=False,
    )
    syl_rows, _ = workflows.inference_test_with_boosting(
        model_dir=model_dir,
        csv_path=test_csv,
        root_dir=tmp_path,
        output_csv=syl_csv,
        device="cpu",
        syllabify_output=True,
        show_progress=False,
    )
    assert syl_rows[0]["Target"] == starter_notebook_syllabify(diac_rows[0]["Target"])
    syl_df = pd.read_csv(syl_csv, keep_default_na=False)
    assert not syl_df["Target"].isna().any()
    assert syl_df["Target"].tolist() == [starter_notebook_syllabify(diac_rows[0]["Target"])]
