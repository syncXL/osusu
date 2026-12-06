"""Build a shared separated-tone character vocabulary and Wav2Vec2BertProcessor for Fongbe CTC."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertProcessor, Wav2Vec2CTCTokenizer

from fongbe.dataprep.text import (
    ACUTE,
    CARON,
    CIRCUMFLEX,
    GRAVE,
    LETTERS,
    MACRON,
    restore_tones,
    tonal_target,
)

DEFAULT_TONE_TOKEN_MAP = {
    ACUTE: "1",   # high tone
    GRAVE: "2",   # low tone
    CARON: "3",   # rising tone
}
RARE_TONE_TOKEN_MAP = {
    CIRCUMFLEX: "4",
    MACRON: "5",
}
REQUIRED_TONE_TOKENS = ("1", "2", "3")
_TEXT_COLUMNS = ("transcription", "text", "sentence", "syllables")


def normalize_ctc_text(
    text: Any,
    *,
    include_rare_tones: bool = False,
) -> str:
    """Normalize Fongbe text into lowercase base characters plus separated tone tokens (``1``-``3``).

    Never emits ``0`` tone tokens for unmarked vowels.
    """
    if text is None:
        return ""
    restored = restore_tones(text)
    target = tonal_target(restored, digits=False)
    if not target:
        return ""

    tone_map = dict(DEFAULT_TONE_TOKEN_MAP)
    if include_rare_tones:
        tone_map.update(RARE_TONE_TOKEN_MAP)

    out: list[str] = []
    for ch in target:
        if ch in tone_map:
            out.append(tone_map[ch])
        elif ch in LETTERS or ch == " ":
            out.append(ch)
        # Drop any unmapped combining marks (never add "0").
    return " ".join("".join(out).split())


def decode_ctc_prediction(text: str) -> str:
    """Convert separated-tone CTC output (e.g. ``'un nɔ1 ɖu nu3'``) back to Unicode diacritics."""
    return restore_tones(text or "")


def _extract_row_text(row: dict[str, Any], text_column: str | None = None) -> str | None:
    cols = (text_column,) + _TEXT_COLUMNS if text_column else _TEXT_COLUMNS
    for col in cols:
        if col in row and row[col] is not None:
            val = str(row[col]).strip()
            if val:
                return val
    return None


def scan_transcripts(
    *,
    texts: Iterable[str] | None = None,
    csv_paths: Sequence[str | Path] | None = None,
    txt_paths: Sequence[str | Path] | None = None,
    dataset_id: str | None = None,
    dataset_config: str | None = None,
    splits: Sequence[str] = ("train",),
    text_column: str | None = None,
    max_rows: int | None = None,
    load_dataset_fn: Any = None,
) -> list[str]:
    """Collect raw transcripts from direct strings, local CSVs, local TXT files, and/or HF datasets."""
    collected: list[str] = []

    if texts is not None:
        for t in texts:
            if t is not None and str(t).strip():
                collected.append(str(t))
                if max_rows is not None and len(collected) >= int(max_rows):
                    return collected

    if csv_paths:
        for csv_path in csv_paths:
            path = Path(csv_path)
            if not path.is_file():
                raise FileNotFoundError(f"Transcript CSV not found: '{path}'")
            with path.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    txt = _extract_row_text(row, text_column=text_column)
                    if txt:
                        collected.append(txt)
                        if max_rows is not None and len(collected) >= int(max_rows):
                            return collected

    if txt_paths:
        for txt_path in txt_paths:
            path = Path(txt_path)
            if not path.is_file():
                raise FileNotFoundError(f"Transcript TXT not found: '{path}'")
            with path.open("r", encoding="utf-8-sig") as f:
                for line in f:
                    stripped = line.strip()
                    if stripped:
                        collected.append(stripped)
                        if max_rows is not None and len(collected) >= int(max_rows):
                            return collected

    if dataset_id:
        import datasets

        loader = load_dataset_fn or datasets.load_dataset
        for split in splits:
            if dataset_config is not None:
                ds = loader(dataset_id, dataset_config, split=split, streaming=True)
            else:
                ds = loader(dataset_id, split=split, streaming=True)
            if hasattr(ds, "cast_column") and hasattr(ds, "features") and "audio" in (ds.features or {}):
                ds = ds.cast_column("audio", datasets.Audio(decode=False))
            for row in ds:
                txt = _extract_row_text(row, text_column=text_column)
                if txt:
                    collected.append(txt)
                    if max_rows is not None and len(collected) >= int(max_rows):
                        return collected

    return collected


def build_vocab_dict(
    texts: Iterable[str],
    *,
    include_rare_tones: bool = False,
) -> dict[str, int]:
    """Construct character-level ``vocab.json`` mapping chars + tone tokens (``1``-``3``), ``|``, ``[UNK]``, ``[PAD]``."""
    char_set: set[str] = set()
    for raw in texts:
        norm = normalize_ctc_text(raw, include_rare_tones=include_rare_tones)
        for ch in norm:
            if ch != " ":
                char_set.add(ch)

    for tone_tok in REQUIRED_TONE_TOKENS:
        char_set.add(tone_tok)
    if include_rare_tones:
        for tone_tok in RARE_TONE_TOKEN_MAP.values():
            char_set.add(tone_tok)
    char_set.discard("0")

    # Put letters first in sorted order, then tone tokens, then word delimiter, [UNK], [PAD] (blank)
    tone_set = set(REQUIRED_TONE_TOKENS) | (set(RARE_TONE_TOKEN_MAP.values()) if include_rare_tones else set())
    base_chars = sorted(ch for ch in char_set if ch not in tone_set and ch not in {"|", "[UNK]", "[PAD]"})
    ordered_tones = sorted(tone_set)

    vocab: dict[str, int] = {}
    for ch in base_chars + ordered_tones:
        vocab[ch] = len(vocab)
    vocab["|"] = len(vocab)
    vocab["[UNK]"] = len(vocab)
    vocab["[PAD]"] = len(vocab)
    return vocab


def build_and_save_vocab(
    output_dir: str | Path,
    *,
    texts: Iterable[str] | None = None,
    csv_paths: Sequence[str | Path] | None = None,
    txt_paths: Sequence[str | Path] | None = None,
    dataset_id: str | None = None,
    dataset_config: str | None = None,
    splits: Sequence[str] = ("train",),
    text_column: str | None = None,
    max_rows: int | None = None,
    include_rare_tones: bool = False,
    feature_extractor_name_or_path: str | None = None,
    local_files_only: bool = True,
    load_dataset_fn: Any = None,
) -> tuple[dict[str, int], Wav2Vec2BertProcessor]:
    """Scan transcripts, build ``vocab.json``, and save a ``Wav2Vec2BertProcessor`` to ``output_dir``."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if texts is None and not csv_paths and not txt_paths and not dataset_id:
        repo_root = Path(__file__).parents[2].resolve()
        default_csvs = [
            repo_root / "data" / "Train_reliable.csv",
            repo_root / "data" / "Train_religious.csv",
        ]
        existing_csvs = [p for p in default_csvs if p.is_file()]
        if existing_csvs:
            csv_paths = existing_csvs
        else:
            dataset_id = "nolimitsxl/fongbe-zindi"

    transcripts = scan_transcripts(
        texts=texts,
        csv_paths=csv_paths,
        txt_paths=txt_paths,
        dataset_id=dataset_id,
        dataset_config=dataset_config,
        splits=splits,
        text_column=text_column,
        max_rows=max_rows,
        load_dataset_fn=load_dataset_fn,
    )
    if not transcripts:
        raise ValueError("No non-empty transcripts found to build CTC vocabulary.")

    vocab = build_vocab_dict(transcripts, include_rare_tones=include_rare_tones)
    vocab_file = out_path / "vocab.json"
    vocab_file.write_text(json.dumps(vocab, indent=2, ensure_ascii=False), encoding="utf-8")

    tokenizer = Wav2Vec2CTCTokenizer(
        str(vocab_file),
        unk_token="[UNK]",
        pad_token="[PAD]",
        word_delimiter_token="|",
        bos_token=None,
        eos_token=None,
    )

    if feature_extractor_name_or_path:
        try:
            feature_extractor = SeamlessM4TFeatureExtractor.from_pretrained(
                feature_extractor_name_or_path,
                local_files_only=local_files_only,
            )
        except Exception:
            feature_extractor = SeamlessM4TFeatureExtractor()
    else:
        feature_extractor = SeamlessM4TFeatureExtractor()

    processor = Wav2Vec2BertProcessor(feature_extractor=feature_extractor, tokenizer=tokenizer)
    processor.save_pretrained(str(out_path))
    return vocab, processor


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build shared character+tone CTC vocabulary and processor.")
    parser.add_argument("--output-dir", required=True, help="Directory to write vocab.json and processor files.")
    parser.add_argument("--csv", nargs="*", default=None, help="Local CSV paths (e.g. Train_reliable.csv Train_religious.csv).")
    parser.add_argument("--txt", nargs="*", default=None, help="Local UTF-8 .txt transcript files (one transcript per line).")
    parser.add_argument("--dataset-id", default=None, help="Optional HF dataset ID (e.g. nolimitsxl/fongbe-zindi).")
    parser.add_argument("--splits", nargs="+", default=["train"], help="HF splits to scan.")
    parser.add_argument("--include-rare-tones", action="store_true", help="Include rare tones 4/5 in addition to 1/2/3.")
    args = parser.parse_args(argv)

    vocab, _ = build_and_save_vocab(
        output_dir=args.output_dir,
        csv_paths=args.csv,
        txt_paths=args.txt,
        dataset_id=args.dataset_id,
        splits=args.splits,
        include_rare_tones=args.include_rare_tones,
    )
    print(f"Saved vocab ({len(vocab)} tokens) and Wav2Vec2BertProcessor to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
