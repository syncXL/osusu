from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from fongbe.boosting.kenlm_builder import TokenKenLMScorer
from fongbe.boosting.tdt_beam import TDTBeamSearchDecoder
from fongbe.boosting.vad import OfflineSileroVAD
from fongbe.dataprep.audio import _resample_waveform
from fongbe.dataprep.text import format_for_submission
from fongbe.inference.submission import write_zindi_submission


class FongbeInferenceEngine:
    """Lightweight offline ASR inference engine for quantized or FP HF Parakeet models.

    Avoids importing ``nemo``, ``lightning``, ``pytorch_lightning``, or ``datasets`` at
    module import time so cold-start latency and peak RSS stay minimal under ``measure_frugality.py``.
    """

    def __init__(
        self,
        model_dir: str | Path,
        *,
        lm_path: str | Path | None = None,
        beam_size: int = 1,
        lm_alpha: float = 0.3,
        lm_beta: float = 0.0,
        use_vad: bool = False,
        vad_onnx_path: str | Path | None = None,
        device: str | None = None,
        single_thread: bool | None = None,
        local_files_only: bool = True,
        max_symbols_per_step: int = 10,
        duration_temperature: float = 1.0,
        vad: OfflineSileroVAD | None = None,
        lm_scorer: TokenKenLMScorer | None = None,
    ):
        resolved_dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        enforce_single = (
            bool(single_thread)
            if single_thread is not None
            else (resolved_dev.type == "cpu" and os.environ.get("OMP_NUM_THREADS") == "1")
        )
        if enforce_single:
            torch.set_num_threads(1)

        self.device = resolved_dev
        model_path = Path(model_dir)
        is_nemo_or_ckpt = model_path.suffix in (".nemo", ".ckpt") and model_path.is_file()

        if is_nemo_or_ckpt:
            from fongbe.quantization.converter import load_parakeet_model_and_processor

            dtype = torch.float16 if resolved_dev.type == "cuda" else torch.float32
            model, processor = load_parakeet_model_and_processor(
                model_path,
                dtype=dtype,
                local_files_only=local_files_only,
            )
        else:
            from transformers import AutoModelForTDT, AutoProcessor

            use_local = bool(local_files_only or model_path.is_dir())
            load_kwargs: dict[str, Any] = {"local_files_only": use_local}
            cfg_file = model_path / "config.json" if model_path.is_dir() else None
            has_quant_cfg = bool(
                cfg_file and cfg_file.is_file() and '"quantization_config"' in cfg_file.read_text(encoding="utf-8")
            )
            if not has_quant_cfg:
                load_kwargs["dtype"] = torch.float16 if resolved_dev.type == "cuda" else torch.float32

            model = AutoModelForTDT.from_pretrained(str(model_dir), **load_kwargs)
            processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=use_local)

        model.to(resolved_dev)
        model.eval()
        self.model = model
        self.processor = processor
        self.target_sr = int(getattr(processor.feature_extractor, "sampling_rate", 16000))

        self.vad: OfflineSileroVAD | None = vad
        if use_vad and self.vad is None:
            self.vad = OfflineSileroVAD(vad_onnx_path=vad_onnx_path)

        self.lm_scorer: TokenKenLMScorer | None = lm_scorer
        if lm_path is not None and self.lm_scorer is None:
            self.lm_scorer = TokenKenLMScorer(lm_path)

        self.decoder = TDTBeamSearchDecoder(
            model=self.model,
            processor=self.processor,
            beam_size=int(beam_size),
            lm_scorer=self.lm_scorer,
            lm_alpha=float(lm_alpha),
            lm_beta=float(lm_beta),
            max_symbols_per_step=int(max_symbols_per_step),
            duration_temperature=float(duration_temperature),
        )

    def transcribe_waveform(self, wav: np.ndarray, sr: int = 16000) -> str:
        """Transcribe a single mono/stereo audio array with optional VAD chunking + TDT/LM search."""
        arr = np.asarray(wav, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1).astype(np.float32, copy=False)
        if arr.size == 0:
            return ""
        if int(sr) != self.target_sr:
            arr = _resample_waveform(arr, int(sr), self.target_sr)

        if self.vad is not None:
            chunks = self.vad.extract_speech_chunks(arr, sample_rate=self.target_sr)
            if not chunks:
                return ""
            parts = [self.decoder.transcribe_waveform(chunk, sample_rate=self.target_sr) for chunk in chunks]
            return " ".join(p.strip() for p in parts if p and p.strip()).strip()

        return self.decoder.transcribe_waveform(arr, sample_rate=self.target_sr).strip()

    def transcribe_csv(
        self,
        csv_path: str | Path,
        root_dir: str | Path | None,
        output_csv: str | Path,
        *,
        target_format: str = "diacritics",
        batch_size: int = 1,
        limit: int | None = None,
    ) -> tuple[list[dict[str, str]], dict[str, Any]]:
        """Transcribe an input CSV (`id, audio_path`) and write formatted Zindi ``ID,Target`` output CSV."""
        del batch_size  # Utterance-by-utterance streaming keeps peak RSS minimal.
        src_csv = Path(csv_path)
        if not src_csv.is_file():
            raise FileNotFoundError(f"Input CSV not found: '{src_csv}'")
        root = Path(root_dir) if root_dir is not None else src_csv.resolve().parent

        with src_csv.open("r", encoding="utf-8-sig", newline="") as f:
            raw_rows = list(csv.DictReader(f))
        if limit is not None:
            raw_rows = raw_rows[: int(limit)]
        if not raw_rows:
            summary = write_zindi_submission([], output_csv, expected_ids=[])
            return [], summary

        first_keys = set(raw_rows[0].keys())
        id_key = "ID" if "ID" in first_keys else "id"
        if id_key not in first_keys or "audio_path" not in first_keys:
            raise KeyError(
                f"Input CSV '{src_csv}' must contain 'id'/'ID' and 'audio_path', got {sorted(first_keys)}"
            )

        expected_ids: list[str] = []
        submission_pairs: list[tuple[str, str]] = []
        formatted_rows: list[dict[str, str]] = []

        for row in raw_rows:
            row_id = str(row[id_key])
            expected_ids.append(row_id)

            rel_audio = Path(str(row["audio_path"]))
            audio_file = rel_audio if rel_audio.is_absolute() else (root / rel_audio)
            wav, sr = sf.read(str(audio_file), dtype="float32")
            raw_pred = self.transcribe_waveform(np.asarray(wav, dtype=np.float32), sr=int(sr))
            formatted = format_for_submission(raw_pred, target_format=target_format)
            submission_pairs.append((row_id, formatted))
            formatted_rows.append({"ID": row_id, "Target": formatted})

        summary = write_zindi_submission(submission_pairs, output_csv, expected_ids=expected_ids)
        return formatted_rows, summary
