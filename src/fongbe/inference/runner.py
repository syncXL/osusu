from __future__ import annotations

import csv
import io
import os
from pathlib import Path
import time
from typing import Any, Callable
import wave

import numpy as np
import soundfile as sf

from fongbe.dataprep.audio import _resample_waveform
from fongbe.dataprep.text import format_for_submission
from fongbe.inference.onnx_backend import OnnxTDTBackend, is_onnx_model_dir
from fongbe.inference.submission import _sanitize_cell, write_zindi_submission


class FongbeInferenceEngine:
    """Lightweight offline ASR inference engine for ONNX INT8, TorchAO INT8, or FP Parakeet models.

    Auto-detects ONNX model directories (presence of ``encoder-model*.onnx``) and routes
    to ``OnnxTDTBackend`` without importing ``torch`` or ``transformers`` so peak RSS
    stays minimal under ``measure_frugality.py``.
    """

    def __init__(
        self,
        model_dir: str | Path,
        *,
        subfolder: str | None = None,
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
        vad: Any = None,
        lm_scorer: Any = None,
    ):
        model_path = Path(model_dir)
        resolved_onnx_dir = model_path / subfolder if (subfolder and model_path.is_dir()) else model_path
        is_onnx = is_onnx_model_dir(resolved_onnx_dir) or (
            subfolder is not None and not model_path.exists() and "onnx" in str(subfolder).lower()
        )

        enforce_single = (
            bool(single_thread)
            if single_thread is not None
            else (os.environ.get("OMP_NUM_THREADS") == "1" or (device or "cpu") == "cpu")
        )

        if is_onnx:
            self.backend = OnnxTDTBackend(
                model_dir=model_dir,
                subfolder=subfolder,
                lm_path=lm_path,
                beam_size=beam_size,
                lm_alpha=lm_alpha,
                lm_beta=lm_beta,
                use_vad=use_vad,
                vad_onnx_path=vad_onnx_path,
                single_thread=enforce_single,
                local_files_only=local_files_only,
                max_symbols_per_step=max_symbols_per_step,
                duration_temperature=duration_temperature,
                vad=vad,
                lm_scorer=lm_scorer,
            )
            self.is_onnx = True
            self.target_sr = self.backend.target_sr
            self.model = None
            self.processor = None
            self.vad = self.backend.vad
            self.lm_scorer = self.backend.lm_scorer
            self.decoder = None
            self.device = "cpu"
            return

        import torch

        from fongbe.boosting.kenlm_builder import TokenKenLMScorer
        from fongbe.boosting.tdt_beam import TDTBeamSearchDecoder
        from fongbe.boosting.vad import OfflineSileroVAD

        resolved_dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if enforce_single and resolved_dev.type == "cpu":
            torch.set_num_threads(1)

        self.is_onnx = False
        self.backend = None
        self.device = resolved_dev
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

        self.vad = vad
        if use_vad and self.vad is None:
            self.vad = OfflineSileroVAD(vad_onnx_path=vad_onnx_path)

        self.lm_scorer = lm_scorer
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
        if self.is_onnx and self.backend is not None:
            return self.backend.transcribe_waveform(wav, sr=int(sr))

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

    def transcribe_file(self, audio_path: str | Path) -> str:
        """Lazily read and transcribe a single audio file via ``soundfile``."""
        wav, sr = sf.read(str(audio_path), dtype="float32")
        return self.transcribe_waveform(np.asarray(wav, dtype=np.float32), sr=int(sr))

    @staticmethod
    def _infer_stream_total(stream: Any, split: str, limit: int | None) -> int | None:
        if limit is not None:
            return int(limit)
        try:
            return int(len(stream))
        except Exception:
            pass
        info = getattr(stream, "info", None)
        splits = getattr(info, "splits", None)
        if isinstance(splits, dict) and split in splits:
            num_ex = getattr(splits[split], "num_examples", None)
            if num_ex is not None:
                return int(num_ex)
        return None

    def transcribe_csv(
        self,
        csv_path: str | Path,
        root_dir: str | Path | None,
        output_csv: str | Path,
        *,
        target_format: str = "diacritics",
        batch_size: int = 1,
        limit: int | None = None,
        log_every: int = 100,
        flush_every: int = 50,
        show_progress: bool = True,
        postprocess_fn: Callable[[Any], Any] | None = None,
    ) -> tuple[list[dict[str, str]], dict[str, Any]]:
        """Transcribe an input CSV (`id, audio_path`) incrementally and write Zindi ``ID,Target`` CSV."""
        del batch_size  # Utterance-by-utterance streaming keeps peak RSS minimal.
        from tqdm.auto import tqdm

        src_csv = Path(csv_path)
        if not src_csv.is_file():
            raise FileNotFoundError(f"Input CSV not found: '{src_csv}'")
        root = Path(root_dir) if root_dir is not None else src_csv.resolve().parent

        with src_csv.open("r", encoding="utf-8-sig", newline="") as f:
            raw_rows = list(csv.DictReader(f))
        if limit is not None:
            raw_rows = raw_rows[: int(limit)]
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not raw_rows:
            summary = write_zindi_submission([], out_path, expected_ids=[])
            return [], summary

        first_keys = set(raw_rows[0].keys())
        id_key = "ID" if "ID" in first_keys else "id"
        if id_key not in first_keys or "audio_path" not in first_keys:
            raise KeyError(
                f"Input CSV '{src_csv}' must contain 'id'/'ID' and 'audio_path', got {sorted(first_keys)}"
            )

        total = len(raw_rows)
        seen_ids: set[str] = set()
        formatted_rows: list[dict[str, str]] = []
        empty_count = 0
        audio_sec_total = 0.0
        t0 = time.perf_counter()

        pbar = tqdm(total=total, desc="Transcribing CSV", unit="clip", disable=not show_progress)
        try:
            with out_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["ID", "Target"])

                for idx, row in enumerate(raw_rows):
                    row_id = _sanitize_cell(row[id_key])
                    if not row_id:
                        raise ValueError("Submission contains an empty row ID.")
                    if row_id in seen_ids:
                        raise ValueError(f"Duplicate ID detected in submission rows: {row_id!r}")
                    seen_ids.add(row_id)

                    rel_audio = Path(str(row["audio_path"]))
                    audio_file = rel_audio if rel_audio.is_absolute() else (root / rel_audio)
                    wav, sr = sf.read(str(audio_file), dtype="float32")
                    wav_arr = np.asarray(wav, dtype=np.float32)
                    audio_sec_total += float(wav_arr.shape[0]) / max(1.0, float(sr))

                    raw_pred = _sanitize_cell(self.transcribe_waveform(wav_arr, sr=int(sr)))
                    formatted = format_for_submission(raw_pred, target_format=target_format)
                    if postprocess_fn is not None:
                        formatted = postprocess_fn(formatted)
                    formatted = _sanitize_cell(formatted)
                    if not formatted:
                        empty_count += 1

                    writer.writerow([row_id, formatted])
                    formatted_rows.append({"ID": row_id, "Target": formatted})

                    count = idx + 1
                    if flush_every > 0 and count % int(flush_every) == 0:
                        f.flush()

                    elapsed = time.perf_counter() - t0
                    rate = count / max(elapsed, 1e-9)
                    avg_rtf = elapsed / max(audio_sec_total, 1e-9)
                    pbar.update(1)
                    pbar.set_postfix(clips_s=f"{rate:.2f}", avg_rtf=f"{avg_rtf:.3f}", refresh=False)

                    if log_every > 0 and count % int(log_every) == 0:
                        print(
                            f"[{count}/{total}] elapsed={elapsed:.1f}s | avg_rtf={avg_rtf:.3f} | rate={rate:.2f} clips/s",
                            flush=True,
                        )

                f.flush()
        finally:
            pbar.close()

        summary = {
            "num_rows": len(formatted_rows),
            "empty_count": empty_count,
            "output_csv": str(out_path),
        }
        return formatted_rows, summary

    def _decode_hf_audio_payload(self, audio_obj: Any) -> tuple[np.ndarray, int]:
        if not isinstance(audio_obj, dict):
            raise TypeError(f"Expected dict audio payload with Audio(decode=False), got {type(audio_obj).__name__}")
        if "array" in audio_obj and audio_obj["array"] is not None:
            return np.asarray(audio_obj["array"], dtype=np.float32), int(audio_obj.get("sampling_rate", self.target_sr))
        raw_bytes = audio_obj.get("bytes")
        source = io.BytesIO(raw_bytes) if raw_bytes is not None else audio_obj.get("path")
        if source is None:
            raise KeyError("HF audio entry must contain 'bytes', 'path', or 'array'.")
        wav, sr = sf.read(source, dtype="float32")
        return np.asarray(wav, dtype=np.float32), int(sr)

    def transcribe_hf_dataset(
        self,
        dataset_id: str | None = "nolimitsxl/fongbe-zindi",
        dataset_config: str | None = None,
        split: str = "test",
        output_csv: str | Path = "submission.csv",
        *,
        streaming: bool = True,
        target_format: str = "diacritics",
        limit: int | None = None,
        load_dataset_fn: Callable[..., Any] | None = None,
        staging_dir: str | Path | None = None,
        log_every: int = 100,
        flush_every: int = 50,
        show_progress: bool = True,
        postprocess_fn: Callable[[Any], Any] | None = None,
    ) -> tuple[list[dict[str, str]], dict[str, Any]]:
        """Stream an HF dataset split with ``Audio(decode=False)`` and write UTF-8 Zindi CSV."""
        if not dataset_id:
            raise ValueError("dataset_id must be provided when csv_path is None.")

        import datasets
        from tqdm.auto import tqdm

        ds_loader = load_dataset_fn or datasets.load_dataset
        if dataset_config is not None:
            stream = ds_loader(dataset_id, dataset_config, split=split, streaming=streaming)
        else:
            stream = ds_loader(dataset_id, split=split, streaming=streaming)

        if hasattr(stream, "cast_column"):
            stream = stream.cast_column("audio", datasets.Audio(decode=False))

        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        stage_root = Path(staging_dir) if staging_dir is not None else None
        staged_csv_rows: list[tuple[str, str]] = []
        if stage_root is not None:
            (stage_root / "wavs").mkdir(parents=True, exist_ok=True)

        total = self._infer_stream_total(stream, split=split, limit=limit)
        total_lbl = str(total) if total is not None else "?"
        seen_ids: set[str] = set()
        formatted_rows: list[dict[str, str]] = []
        empty_count = 0
        audio_sec_total = 0.0
        t0 = time.perf_counter()

        pbar = tqdm(
            total=total,
            desc=f"Transcribing {dataset_id}/{split}",
            unit="clip",
            disable=not show_progress,
        )
        try:
            with out_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["ID", "Target"])

                for idx, row in enumerate(stream):
                    if limit is not None and idx >= int(limit):
                        break

                    raw_id = row.get("id") if "id" in row else row.get("ID")
                    row_id = _sanitize_cell(raw_id)
                    if not row_id:
                        raise KeyError(f"HF dataset row at index {idx} is missing a non-empty 'id' field.")
                    if row_id in seen_ids:
                        raise ValueError(f"Duplicate ID detected in HF dataset stream: {row_id!r}")
                    seen_ids.add(row_id)

                    wav, sr = self._decode_hf_audio_payload(row["audio"])
                    audio_sec_total += float(wav.shape[0]) / max(1.0, float(sr))

                    raw_pred = _sanitize_cell(self.transcribe_waveform(wav, sr=sr))
                    formatted = format_for_submission(raw_pred, target_format=target_format)
                    if postprocess_fn is not None:
                        formatted = postprocess_fn(formatted)
                    formatted = _sanitize_cell(formatted)
                    if not formatted:
                        empty_count += 1

                    writer.writerow([row_id, formatted])
                    formatted_rows.append({"ID": row_id, "Target": formatted})

                    count = idx + 1
                    if flush_every > 0 and count % int(flush_every) == 0:
                        f.flush()

                    elapsed = time.perf_counter() - t0
                    rate = count / max(elapsed, 1e-9)
                    avg_rtf = elapsed / max(audio_sec_total, 1e-9)
                    pbar.update(1)
                    pbar.set_postfix(clips_s=f"{rate:.2f}", avg_rtf=f"{avg_rtf:.3f}", refresh=False)

                    if log_every > 0 and count % int(log_every) == 0:
                        print(
                            f"[{count}/{total_lbl}] elapsed={elapsed:.1f}s | avg_rtf={avg_rtf:.3f} | rate={rate:.2f} clips/s",
                            flush=True,
                        )

                    if stage_root is not None:
                        mono = wav.mean(axis=1) if wav.ndim > 1 else wav
                        if sr != self.target_sr:
                            mono = _resample_waveform(mono, sr, self.target_sr)
                            save_sr = self.target_sr
                        else:
                            save_sr = sr
                        rel_path = f"wavs/{idx:06d}.wav"
                        pcm = np.clip(mono * 32767.0, -32768, 32767).astype("<i2")
                        with wave.open(str(stage_root / rel_path), "wb") as wf:
                            wf.setnchannels(1)
                            wf.setsampwidth(2)
                            wf.setframerate(int(save_sr))
                            wf.writeframes(pcm.tobytes())
                        staged_csv_rows.append((row_id, rel_path))

                f.flush()
        finally:
            pbar.close()

        if stage_root is not None:
            staged_csv = stage_root / "hf_frugality.csv"
            with staged_csv.open("w", encoding="utf-8", newline="") as sf_out:
                sw = csv.writer(sf_out)
                sw.writerow(["id", "audio_path"])
                sw.writerows(staged_csv_rows)

        summary = {
            "num_rows": len(formatted_rows),
            "empty_count": empty_count,
            "output_csv": str(out_path),
        }
        return formatted_rows, summary
