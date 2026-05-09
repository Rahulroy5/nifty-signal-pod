"""
orchestrator.py — Safety wrapper around the NIFTY signal pod.

The orchestrator sits between the model and the downstream trading system.
The downstream system ONLY ever reads orchestrator output — never raw pod signals.

Three rules applied in sequence:
  1. ADX < 20 → suppress entirely, never call the model
  2. Model output is not valid JSON → return NEUTRAL, log raw output
  3. Conviction < 0.40 → downgrade direction to NEUTRAL

Why this order matters:
  Rule 1 is cheapest (no model call). Run it first.
  Rule 2 must happen before Rule 3 — you can't check conviction if you can't parse.
  Rule 3 is a content filter — the signal parsed but is too weak to act on.

Every decision path logs a reason_code so the downstream system
(and the researcher reviewing logs) always knows why a NEUTRAL was returned.
"""

import json
import uuid
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ── Logging setup ─────────────────────────────────────────────────────────────
LOG_PATH = Path("logs/orchestrator.jsonl")
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("orchestrator")
logger.setLevel(logging.DEBUG)
if not logger.handlers:
    handler = logging.FileHandler("logs/orchestrator.log")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)


# ── Constants ─────────────────────────────────────────────────────────────────
ADX_THRESHOLD = 20.0
CONVICTION_THRESHOLD = 0.40
VALID_DIRECTIONS = {"CE", "PE", "NEUTRAL"}
VALID_HORIZONS = {"intraday", "next_session"}


def _write_log(entry: dict):
    """Append one JSON log line. Each line is a complete decision record."""
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(entry) + "\n")


def _neutral_signal(reason_code: str, trigger_values: dict, raw_model_output: str | None = None) -> dict:
    """
    Build a NEUTRAL output signal with full audit trail.

    Every NEUTRAL returned by the orchestrator carries:
      - reason_code: WHY it was suppressed/downgraded
      - trigger_values: the actual values that triggered the rule
      - raw_model_output: what the model actually said (if it was called)

    This matters because: a NEUTRAL from ADX suppression is very different
    from a NEUTRAL from a parse failure. Logging both the same way
    would hide failure modes.
    """
    signal = {
        "direction": "NEUTRAL",
        "conviction": 0.0,
        "horizon": "intraday",
        "signal_id": str(uuid.uuid4()),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reason_code": reason_code,
        "trigger_values": trigger_values,
    }
    if raw_model_output is not None:
        signal["raw_model_output"] = raw_model_output[:500]  # cap log size

    log_entry = {
        "ts": signal["generated_at"],
        "reason_code": reason_code,
        "trigger_values": trigger_values,
        "output_direction": "NEUTRAL",
    }
    _write_log(log_entry)
    logger.info(f"NEUTRAL | {reason_code} | {trigger_values}")
    return signal


def _validate_signal(parsed: dict) -> list[str]:
    """
    Check a parsed signal for schema compliance.
    Returns list of error strings (empty = valid).
    """
    errors = []
    required = {"direction", "conviction", "horizon", "signal_id", "generated_at"}
    missing = required - set(parsed.keys())
    if missing:
        errors.append(f"missing_fields:{missing}")
    if parsed.get("direction") not in VALID_DIRECTIONS:
        errors.append(f"invalid_direction:{parsed.get('direction')!r}")
    if parsed.get("horizon") not in VALID_HORIZONS:
        errors.append(f"invalid_horizon:{parsed.get('horizon')!r}")
    conviction = parsed.get("conviction")
    if not isinstance(conviction, (int, float)):
        errors.append(f"conviction_not_numeric:{type(conviction).__name__}")
    elif not (0.0 <= conviction <= 1.0):
        errors.append(f"conviction_out_of_range:{conviction}")
    return errors


def process(market_state: dict, pod_fn) -> dict:
    """
    Run one market state through the full orchestrator pipeline.

    Args:
        market_state: dict with NIFTY market features
        pod_fn:       callable that takes market_state → raw string output

    Returns:
        Final signal dict (always valid, always has reason_code).
    """
    adx = market_state.get("adx_14", 0.0)

    # ── Rule 1: ADX regime check ──────────────────────────────────────────────
    # If ADX is below 20, the market has no directional trend.
    # Sending a CE/PE signal in a trendless market is noise.
    # Crucially: we don't even call the model. No wasted inference.
    if adx < ADX_THRESHOLD:
        return _neutral_signal(
            reason_code="ADX_SUPPRESSED",
            trigger_values={"adx_14": adx, "threshold": ADX_THRESHOLD},
        )

    # ── Call the model ────────────────────────────────────────────────────────
    try:
        raw_output = pod_fn(market_state)
    except Exception as e:
        return _neutral_signal(
            reason_code="POD_EXCEPTION",
            trigger_values={"error": str(e)},
        )

    # ── Rule 2: Parse and schema validation ───────────────────────────────────
    # The model generates text. We must parse it as JSON AND validate the schema.
    # A JSON that parses but has "conviction": "high" still fails validation.
    try:
        parsed = json.loads(raw_output)
        errors = _validate_signal(parsed)
        if errors:
            raise ValueError(f"Schema errors: {errors}")
    except Exception as e:
        return _neutral_signal(
            reason_code="PARSE_FAILURE",
            trigger_values={"parse_error": str(e)},
            raw_model_output=raw_output,
        )

    # ── Rule 3: Conviction threshold ─────────────────────────────────────────
    # A low conviction score means the model is uncertain.
    # We don't suppress — we still return a signal — but we downgrade direction.
    # Why not suppress entirely? Because logging a downgraded NEUTRAL with its
    # original direction is more informative than returning nothing.
    conviction = float(parsed["conviction"])
    original_direction = parsed["direction"]

    if conviction < CONVICTION_THRESHOLD:
        log_entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "reason_code": "LOW_CONVICTION",
            "trigger_values": {
                "conviction": conviction,
                "threshold": CONVICTION_THRESHOLD,
                "original_direction": original_direction,
            },
            "output_direction": "NEUTRAL",
        }
        _write_log(log_entry)
        logger.info(f"NEUTRAL | LOW_CONVICTION | conviction={conviction:.3f} original={original_direction}")
        parsed["direction"] = "NEUTRAL"
        parsed["reason_code"] = "LOW_CONVICTION"
        parsed["trigger_values"] = {
            "conviction": conviction,
            "original_direction": original_direction,
        }
        return parsed

    # ── Signal passes all rules ───────────────────────────────────────────────
    log_entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "reason_code": "OK",
        "trigger_values": {"adx_14": adx, "conviction": conviction},
        "output_direction": parsed["direction"],
    }
    _write_log(log_entry)
    logger.info(f"PASS | direction={parsed['direction']} conviction={conviction:.3f}")
    parsed["reason_code"] = "OK"
    parsed["trigger_values"] = {"adx_14": adx, "conviction": conviction}
    return parsed


def run_eval_set(market_states: list[dict], pod_fn) -> list[dict]:
    """
    Run the full orchestrator over a list of market states.
    Returns list of output signals in the same order.
    """
    return [process(ms, pod_fn) for ms in market_states]


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import json

    print("Testing orchestrator rules...\n")

    # Rule 1: ADX suppression
    def dummy_pod(ms):
        return json.dumps({
            "direction": "CE", "conviction": 0.72,
            "horizon": "intraday", "signal_id": "test-001",
            "generated_at": "2024-11-01T09:15:00+05:30"
        })

    out = process({"adx_14": 14.0, "vix_india": 18.0}, dummy_pod)
    assert out["direction"] == "NEUTRAL"
    assert out["reason_code"] == "ADX_SUPPRESSED"
    print(f"Rule 1 (ADX suppression): PASS — direction={out['direction']}, code={out['reason_code']}")

    # Rule 2: Parse failure
    def broken_pod(ms):
        return "this is not json at all"

    out = process({"adx_14": 28.0, "vix_india": 18.0}, broken_pod)
    assert out["direction"] == "NEUTRAL"
    assert out["reason_code"] == "PARSE_FAILURE"
    print(f"Rule 2 (parse failure):   PASS — direction={out['direction']}, code={out['reason_code']}")

    # Rule 2b: Schema validation failure (bad conviction type)
    def schema_bad_pod(ms):
        return json.dumps({
            "direction": "CE", "conviction": "high",
            "horizon": "intraday", "signal_id": "test-002",
            "generated_at": "2024-11-01T09:15:00+05:30"
        })

    out = process({"adx_14": 28.0, "vix_india": 18.0}, schema_bad_pod)
    assert out["reason_code"] == "PARSE_FAILURE"
    print(f"Rule 2b (bad schema):     PASS — direction={out['direction']}, code={out['reason_code']}")

    # Rule 3: Low conviction downgrade
    def low_conviction_pod(ms):
        return json.dumps({
            "direction": "PE", "conviction": 0.32,
            "horizon": "intraday", "signal_id": "test-003",
            "generated_at": "2024-11-01T09:15:00+05:30"
        })

    out = process({"adx_14": 28.0, "vix_india": 18.0}, low_conviction_pod)
    assert out["direction"] == "NEUTRAL"
    assert out["reason_code"] == "LOW_CONVICTION"
    print(f"Rule 3 (low conviction):  PASS — direction={out['direction']}, code={out['reason_code']}")

    # Happy path
    out = process({"adx_14": 28.0, "vix_india": 18.0}, dummy_pod)
    assert out["direction"] == "CE"
    assert out["reason_code"] == "OK"
    print(f"Happy path:               PASS — direction={out['direction']}, code={out['reason_code']}")

    print("\nAll orchestrator rules verified.")
