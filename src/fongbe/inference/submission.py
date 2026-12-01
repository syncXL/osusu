from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Sequence


def _sanitize_cell(value: Any) -> str:
    """Convert None/NaN/multiline values into clean single-line UTF-8 strings."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).replace("\r", " ").replace("\n", " ").replace("\t", " ")
    return " ".join(text.split())


def write_zindi_submission(
    rows: Sequence[tuple[str, str | None]],
    output_csv: str | Path,
    *,
    expected_ids: Sequence[str] | None = None,
    id_col: str = "ID",
    target_col: str = "Target",
) -> dict[str, Any]:
    """Write validated Zindi UTF-8 ``ID,Target`` submission CSV and return summary stats."""
    sanitized_rows: list[tuple[str, str]] = []
    seen_ids: set[str] = set()

    for raw_id, raw_target in rows:
        row_id = _sanitize_cell(raw_id)
        if not row_id:
            raise ValueError("Submission contains an empty row ID.")
        if row_id in seen_ids:
            raise ValueError(f"Duplicate ID detected in submission rows: {row_id!r}")
        seen_ids.add(row_id)
        sanitized_rows.append((row_id, _sanitize_cell(raw_target)))

    if expected_ids is not None:
        expected_list = [_sanitize_cell(eid) for eid in expected_ids]
        expected_set = set(expected_list)
        if len(expected_set) != len(expected_list):
            raise ValueError("expected_ids contains duplicate entries.")
        missing = [eid for eid in expected_list if eid not in seen_ids]
        if missing:
            raise ValueError(
                f"Submission is missing {len(missing)} expected ID(s), starting with {missing[:5]!r}."
            )
        extra = [rid for rid, _ in sanitized_rows if rid not in expected_set]
        if extra:
            raise ValueError(
                f"Submission has {len(extra)} unexpected ID(s), starting with {extra[:5]!r}."
            )
        if len(sanitized_rows) != len(expected_list):
            raise ValueError(
                f"Row count mismatch: wrote {len(sanitized_rows)}, expected {len(expected_list)}."
            )

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([id_col, target_col])
        writer.writerows(sanitized_rows)

    empty_count = sum(1 for _, target in sanitized_rows if not target.strip())
    return {
        "num_rows": len(sanitized_rows),
        "empty_count": empty_count,
        "output_csv": str(out_path),
    }
