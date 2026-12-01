from __future__ import annotations

import logging
import math
from pathlib import Path
import shutil
import subprocess
from typing import Any, Callable, Iterable, Sequence

import sentencepiece as spm

from fongbe.dataprep.text import encode_tones

logger = logging.getLogger(__name__)

_FORBIDDEN_EXACT_SPLITS = frozenset({"validation", "val", "valid", "test", "dev"})


def _assert_clean_split_name(split_name: str) -> None:
    """Strictly forbid validation/test splits from entering LM training corpora."""
    norm = str(split_name).strip().lower()
    if (
        norm in _FORBIDDEN_EXACT_SPLITS
        or any(norm.startswith(prefix + "_") or norm.endswith("_" + prefix) for prefix in _FORBIDDEN_EXACT_SPLITS)
    ):
        raise ValueError(
            f"Leakage guard blocked split {split_name!r}: validation/test splits must NEVER be included in KenLM corpora."
        )


def build_clean_kenlm_manifest(
    output_txt: str | Path,
    *,
    tokenizer_model: str | Path = "tokenizers/tokenizer_spe_unigram_v512/tokenizer.model",
    dataset_id: str | None = "nolimitsxl/fongbe-zindi",
    filtered_ids_jsonl: str | Path | None = None,
    extra_clean_texts: Iterable[str] | None = None,
    train_splits: Sequence[str] = ("train",),
    uncertain_split: str = "train_uncertain",
    max_samples_per_split: int | None = None,
    load_dataset_fn: Callable[..., Any] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Build a tone-encoded, space-separated SentencePiece subword corpus for KenLM training.

    Streams clean ``train`` utterances plus optional ``train_uncertain`` utterances gated
    by ``load_filtered_ids(filtered_ids_jsonl)`` (and any ``extra_clean_texts``). Strictly
    refuses ``validation`` / ``test`` splits.
    """
    for split_name in train_splits:
        _assert_clean_split_name(split_name)
    if filtered_ids_jsonl is not None:
        _assert_clean_split_name(uncertain_split)

    from fongbe.dataprep.filter_uncertain import (
        extract_sample_id,
        extract_transcript,
        load_filtered_ids,
    )

    tok_path = Path(tokenizer_model)
    if not tok_path.is_file():
        raise FileNotFoundError(f"SentencePiece tokenizer model not found: '{tok_path}'")
    sp = spm.SentencePieceProcessor(model_file=str(tok_path))

    out_path = Path(output_txt)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stats: dict[str, Any] = {
        "output_txt": str(out_path),
        "tokenizer_model": str(tok_path),
        "dataset_id": dataset_id,
        "train_rows_seen": 0,
        "train_rows_kept": 0,
        "uncertain_rows_seen": 0,
        "uncertain_rows_kept": 0,
        "extra_texts_kept": 0,
        "skipped_empty": 0,
        "lines_written": 0,
    }

    if dataset_id is not None and load_dataset_fn is None:
        from datasets import load_dataset as hf_load_dataset

        ds_loader = hf_load_dataset
    else:
        ds_loader = load_dataset_fn

    def _prepare_stream(split: str):
        ds = ds_loader(dataset_id, split=split, streaming=True)
        col_names = getattr(ds, "column_names", None) or []
        if hasattr(ds, "remove_columns") and "audio" in col_names:
            try:
                ds = ds.remove_columns(["audio"])
            except Exception:
                pass
        return ds

    def _write_line(handle, raw_text: str) -> bool:
        encoded = encode_tones(raw_text or "")
        if not encoded:
            stats["skipped_empty"] += 1
            return False
        pieces = sp.encode(encoded, out_type=str)
        if not pieces:
            stats["skipped_empty"] += 1
            return False
        handle.write(" ".join(pieces) + "\n")
        stats["lines_written"] += 1
        return True

    with out_path.open("w", encoding="utf-8") as f:
        if dataset_id is not None and ds_loader is not None:
            for split_name in train_splits:
                stream = _prepare_stream(split_name)
                for idx, row in enumerate(stream):
                    if max_samples_per_split is not None and idx >= max_samples_per_split:
                        break
                    stats["train_rows_seen"] += 1
                    try:
                        text = extract_transcript(row)
                    except KeyError:
                        stats["skipped_empty"] += 1
                        continue
                    if _write_line(f, text):
                        stats["train_rows_kept"] += 1

            if filtered_ids_jsonl is not None:
                allowed_ids = load_filtered_ids(filtered_ids_jsonl)
                uncertain_stream = _prepare_stream(uncertain_split)
                for idx, row in enumerate(uncertain_stream):
                    if max_samples_per_split is not None and idx >= max_samples_per_split:
                        break
                    stats["uncertain_rows_seen"] += 1
                    try:
                        row_id, _ = extract_sample_id(row, fallback_idx=idx)
                    except KeyError:
                        continue
                    if row_id not in allowed_ids:
                        continue
                    try:
                        text = extract_transcript(row)
                    except KeyError:
                        stats["skipped_empty"] += 1
                        continue
                    if _write_line(f, text):
                        stats["uncertain_rows_kept"] += 1

        if extra_clean_texts is not None:
            for raw_text in extra_clean_texts:
                if _write_line(f, raw_text):
                    stats["extra_texts_kept"] += 1

    return out_path, stats


def _resolve_kenlm_binary(binary_name_or_path: str) -> str:
    candidate = Path(binary_name_or_path)
    if candidate.is_file():
        return str(candidate)
    resolved = shutil.which(binary_name_or_path)
    if resolved:
        return resolved
    raise FileNotFoundError(
        f"KenLM CLI binary '{binary_name_or_path}' was not found in PATH.\n"
        "Install KenLM C++ binaries (lmplz & build_binary), e.g. on Linux/Kaggle:\n"
        "  apt-get update && apt-get install -y build-essential cmake libboost-all-dev libeigen3-dev zlib1g-dev\n"
        "  git clone https://github.com/kpu/kenlm.git && mkdir -p kenlm/build && cd kenlm/build && cmake .. && make -j4"
    )


def train_kenlm(
    manifest_txt: str | Path,
    output_arpa: str | Path,
    output_binary: str | Path,
    *,
    order: int = 5,
    lmplz_bin: str = "lmplz",
    build_binary_bin: str = "build_binary",
    prune: str | Sequence[int | str] | None = None,
    memory: str = "50%",
    quant_bits: int = 8,
    bhiksha_bits: int = 7,
    trie_a_bits: int = 256,
) -> Path:
    """Train an ARPA n-gram LM with ``lmplz`` and compress it to a quantized KenLM ``trie`` binary."""
    manifest_path = Path(manifest_txt)
    if not manifest_path.is_file() or manifest_path.stat().st_size == 0:
        raise FileNotFoundError(f"Non-empty KenLM training manifest not found: '{manifest_path}'")

    lmplz_exe = _resolve_kenlm_binary(lmplz_bin)
    build_bin_exe = _resolve_kenlm_binary(build_binary_bin)

    arpa_path = Path(output_arpa)
    bin_path = Path(output_binary)
    arpa_path.parent.mkdir(parents=True, exist_ok=True)
    bin_path.parent.mkdir(parents=True, exist_ok=True)

    lmplz_cmd = [
        lmplz_exe,
        "-o",
        str(int(order)),
        "-S",
        str(memory),
        "--discount_fallback",
    ]
    if prune is not None:
        prune_tokens = prune.split() if isinstance(prune, str) else [str(x) for x in prune]
        if prune_tokens:
            lmplz_cmd.append("--prune")
            lmplz_cmd.extend(prune_tokens)

    with manifest_path.open("rb") as fin, arpa_path.open("wb") as fout:
        subprocess.run(lmplz_cmd, stdin=fin, stdout=fout, check=True)

    build_cmd = [
        build_bin_exe,
        "-q",
        str(int(quant_bits)),
        "-b",
        str(int(bhiksha_bits)),
        "-a",
        str(int(trie_a_bits)),
        "trie",
        str(arpa_path),
        str(bin_path),
    ]
    subprocess.run(build_cmd, check=True)

    if not bin_path.is_file():
        raise RuntimeError(f"Expected KenLM binary at '{bin_path}', but build_binary did not produce it.")
    return bin_path


class TokenKenLMScorer:
    """Natural-log (ln) scorer around a token/SentencePiece-level KenLM binary model.

    Converts KenLM's native base-10 log probabilities to natural log via ``* ln(10)``
    so scores match PyTorch ``log_softmax`` units directly during beam search.
    """

    _LOG10_TO_LN = math.log(10.0)

    def __init__(self, binary_path: str | Path, *, model: Any = None):
        if model is not None:
            self._model = model
            self._kenlm = None
            return
        try:
            import kenlm  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "The Python 'kenlm' package is required to load KenLM binary models "
                "(install with `pip install kenlm` or `uv pip install git+https://github.com/kpu/kenlm.git`)."
            ) from exc

        path = Path(binary_path)
        if not path.is_file():
            raise FileNotFoundError(f"KenLM binary file not found: '{path}'")
        self._kenlm = kenlm
        self._model = kenlm.Model(str(path))

    def initial_state(self) -> Any:
        """Return a fresh begin-of-sentence (<s>) KenLM state."""
        if self._kenlm is None:
            return self._model.initial_state()
        state = self._kenlm.State()
        self._model.BeginSentenceWrite(state)
        return state

    def score_piece(self, state: Any, piece_str: str) -> tuple[float, Any]:
        """Score a single SentencePiece token in natural log (ln) scale and return ``(score_ln, new_state)``."""
        if self._kenlm is None:
            score_val, new_state = self._model.score_piece(state, piece_str)
            return float(score_val), new_state
        new_state = self._kenlm.State()
        log10_prob = float(self._model.BaseScore(state, piece_str, new_state))
        return log10_prob * self._LOG10_TO_LN, new_state

    def score_eos(self, state: Any) -> float:
        """Score end-of-sentence (</s>) in natural log (ln) scale without mutating ``state``."""
        if self._kenlm is None:
            return float(self._model.score_eos(state))
        out_state = self._kenlm.State()
        log10_prob = float(self._model.BaseScore(state, "</s>", out_state))
        return log10_prob * self._LOG10_TO_LN
