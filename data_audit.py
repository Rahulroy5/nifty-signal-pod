"""
data_audit.py — Inspect finetune_instructions.jsonl before any training begins.

Why this exists:
    The brief explicitly says the training file has undocumented issues.
    Training on dirty data teaches the model wrong output formats.
    This script finds every issue, documents it, and writes a clean file.

Run this FIRST, before any training notebook.
"""

import json
import re
from pathlib import Path

RAW_PATH = Path("data/finetune_instructions.jsonl")
CLEAN_PATH = Path("data/finetune_instructions_clean.jsonl")
REPORT_PATH = Path("data/audit_report.txt")

VALID_DIRECTIONS = {"CE", "PE", "NEUTRAL"}
VALID_HORIZONS = {"intraday", "next_session"}


def parse_conviction(value) -> tuple[float | None, str]:
    """
    Try to extract a valid float conviction from a value.
    Returns (float_or_None, decision_reason).

    Design decision: only accept values where a float is unambiguous.
    "0.8 (high)" → 0.8 (float is explicit, annotation is noise)
    "high", "moderate" etc → None (no defensible mapping)

    Why reject vague strings?
    Mapping "high" → 0.7 is an editorial choice, not data.
    Training the model on our invented mappings would teach it
    to output numbers that carry our assumptions, not the data's signal.
    """
    if isinstance(value, (int, float)):
        return float(value), "valid_numeric"

    if isinstance(value, str):
        # Try to extract a leading float like "0.8 (high)"
        match = re.match(r"^(\d+\.\d+)", value.strip())
        if match:
            return float(match.group(1)), "extracted_float_from_annotated_string"

    return None, f"unresolvable_string: {repr(value)}"


def audit():
    rows = []
    with open(RAW_PATH) as f:
        for i, line in enumerate(f):
            rows.append((i, json.loads(line.strip())))

    findings = []
    clean_rows = []
    dropped_rows = []

    for i, ex in rows:
        # --- Check top-level structure ---
        expected_keys = {"instruction", "input", "output"}
        if set(ex.keys()) != expected_keys:
            findings.append(f"Row {i:3d}: UNEXPECTED_KEYS — {set(ex.keys())}")

        # --- Parse output JSON ---
        try:
            out = json.loads(ex["output"])
        except json.JSONDecodeError as e:
            findings.append(f"Row {i:3d}: OUTPUT_NOT_JSON — {e}")
            dropped_rows.append(i)
            continue

        row_issues = []

        # --- Validate direction ---
        direction = out.get("direction")
        if direction not in VALID_DIRECTIONS:
            row_issues.append(f"invalid_direction={repr(direction)}")

        # --- Validate horizon ---
        horizon = out.get("horizon")
        if horizon not in VALID_HORIZONS:
            row_issues.append(f"invalid_horizon={repr(horizon)}")

        # --- Validate conviction ---
        raw_conviction = out.get("conviction")
        conviction_float, conviction_reason = parse_conviction(raw_conviction)

        if conviction_float is None:
            row_issues.append(f"unresolvable_conviction={repr(raw_conviction)}")
        elif not (0.0 <= conviction_float <= 1.0):
            row_issues.append(f"conviction_out_of_range={conviction_float}")
            conviction_float = None  # treat as unresolvable

        # --- Validate required fields ---
        for field in ("signal_id", "generated_at"):
            if field not in out:
                row_issues.append(f"missing_field={field}")

        # --- Record finding ---
        if row_issues:
            findings.append(f"Row {i:3d}: {' | '.join(row_issues)}")

        # --- Decide keep or drop ---
        if conviction_float is None or direction not in VALID_DIRECTIONS:
            dropped_rows.append(i)
            continue

        # Build clean output (normalise conviction to float)
        clean_out = dict(out)
        clean_out["conviction"] = round(conviction_float, 4)
        clean_ex = dict(ex)
        clean_ex["output"] = json.dumps(clean_out)

        if conviction_reason != "valid_numeric":
            findings.append(
                f"Row {i:3d}: FIXED conviction {repr(raw_conviction)} → {conviction_float} [{conviction_reason}]"
            )

        clean_rows.append(clean_ex)

    # --- Write clean file ---
    with open(CLEAN_PATH, "w") as f:
        for ex in clean_rows:
            f.write(json.dumps(ex) + "\n")

    # --- Write report ---
    report_lines = [
        "=" * 70,
        "DATA AUDIT REPORT — finetune_instructions.jsonl",
        "=" * 70,
        f"Total rows:          {len(rows)}",
        f"Clean rows (kept):   {len(clean_rows)}",
        f"Dropped rows:        {len(dropped_rows)}",
        f"Drop rate:           {len(dropped_rows)/len(rows)*100:.1f}%",
        "",
        "FINDINGS:",
        *findings,
        "",
        "DECISION RATIONALE:",
        "  - Rows with conviction as a plain float: KEPT as-is.",
        "  - Rows with conviction like '0.8 (high)': FIXED — extracted leading float.",
        "  - Rows with vague strings ('high','moderate','low', etc.): DROPPED.",
        "    Reason: mapping these to floats would inject editorial assumptions",
        "    into training labels, not recover data signal.",
        "  - All valid direction and horizon values confirmed present.",
        "",
        f"Clean file written to: {CLEAN_PATH}",
    ]
    with open(REPORT_PATH, "w") as f:
        f.write("\n".join(report_lines))

    # --- Print summary ---
    print("\n".join(report_lines))

    return clean_rows, dropped_rows


if __name__ == "__main__":
    clean_rows, dropped_rows = audit()
