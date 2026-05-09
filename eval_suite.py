"""
eval_suite.py — Evaluation framework for the NIFTY signal pod.

CRITICAL: This file must be committed BEFORE the first training run.
Thresholds below are defined now, before we have seen any model output.

Why commit thresholds before training?
    If you define "what counts as good" after seeing your results,
    you will unconsciously choose thresholds your model already passes.
    That is not evaluation — it is post-hoc rationalisation.
    Pre-committing forces honest reporting.

Walk-forward only — no k-fold on time series.
    k-fold shuffles time, so future data leaks into past folds.
    Walk-forward respects the causal structure: we only evaluate
    on data the model has never seen, in the order it would arrive.
"""

import json
import math
import pandas as pd
from pathlib import Path
from datetime import datetime


# ── Pre-committed thresholds ─────────────────────────────────────────────────
# These are set before training. Do not change them after seeing results.

THRESHOLDS = {
    # Minimum directional accuracy per 5-day window (random baseline = 33.3%)
    "min_directional_accuracy": 0.40,

    # Fraction of outputs that parse as valid JSON with correct schema
    "min_schema_pass_rate": 0.95,

    # Orchestrator suppression rate (ADX < 20 is ~10% of data)
    # We expect suppression slightly above 10% because low-conviction downgrades also fire
    "expected_suppression_rate_min": 0.08,
    "expected_suppression_rate_max": 0.35,

    # Fraction of signals where conviction is in valid float range [0,1]
    "min_conviction_validity_rate": 0.98,

    # High-VIX regime: VIX > 20 (elevated vol, harder conditions)
    "vix_high_threshold": 20.0,
    "min_accuracy_high_vix": 0.38,
    "min_accuracy_low_vix": 0.43,

    # Conviction threshold below which orchestrator downgrades to NEUTRAL
    "conviction_downgrade_threshold": 0.40,
}


def load_eval_data(parquet_path: str = "data/market_states.parquet") -> pd.DataFrame:
    """Load eval window: days 31-60 only."""
    df = pd.read_parquet(parquet_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    days = sorted(df["timestamp"].dt.date.unique())
    eval_days = days[30:]  # days 31-60
    return df[df["timestamp"].dt.date.isin(eval_days)].reset_index(drop=True)


def walk_forward_windows(df: pd.DataFrame, window_days: int = 5) -> list[pd.DataFrame]:
    """
    Split eval data into 5-day rolling windows.
    Days 31-35, 36-40, 41-45, 46-50, 51-55, 56-60 → 6 windows.
    """
    days = sorted(df["timestamp"].dt.date.unique())
    windows = []
    for start in range(0, len(days), window_days):
        window_days_list = days[start: start + window_days]
        window_df = df[df["timestamp"].dt.date.isin(window_days_list)]
        if len(window_df) > 0:
            windows.append(window_df.reset_index(drop=True))
    return windows


def directional_accuracy(predictions: list[str], labels: list[str]) -> float:
    """Fraction of predictions matching ground-truth direction labels."""
    if not predictions:
        return 0.0
    return sum(p == l for p, l in zip(predictions, labels)) / len(predictions)


def schema_pass_rate(raw_outputs: list[str]) -> tuple[float, list[int]]:
    """
    Fraction of outputs that are valid JSON with the required schema.
    Returns (rate, list_of_failing_indices).
    """
    required_keys = {"direction", "conviction", "horizon", "signal_id", "generated_at"}
    valid_directions = {"CE", "PE", "NEUTRAL"}
    valid_horizons = {"intraday", "next_session"}

    failures = []
    for i, raw in enumerate(raw_outputs):
        try:
            out = json.loads(raw)
            assert set(out.keys()) >= required_keys
            assert out["direction"] in valid_directions
            assert out["horizon"] in valid_horizons
            assert isinstance(out["conviction"], (int, float))
            assert 0.0 <= out["conviction"] <= 1.0
        except Exception:
            failures.append(i)

    return 1.0 - len(failures) / len(raw_outputs), failures


def conviction_validity_rate(signals: list[dict]) -> float:
    """Fraction of signals where conviction is a float in [0.0, 1.0]."""
    valid = sum(
        1 for s in signals
        if isinstance(s.get("conviction"), (int, float))
        and 0.0 <= s["conviction"] <= 1.0
    )
    return valid / len(signals) if signals else 0.0


def conviction_bins(signals: list[dict], n_bins: int = 5) -> dict:
    """
    Distribution of conviction values across bins.
    Helps assess whether conviction is spread meaningfully or collapsed.

    Why this matters:
        If all convictions cluster near 0.5, the field carries no information.
        We want the model to use the full range — low conviction when uncertain,
        high conviction when market conditions are clear.
    """
    bins = {f"{i/n_bins:.1f}-{(i+1)/n_bins:.1f}": 0 for i in range(n_bins)}
    for s in signals:
        c = s.get("conviction", 0)
        if isinstance(c, (int, float)) and 0.0 <= c <= 1.0:
            bucket = min(int(c * n_bins), n_bins - 1)
            key = f"{bucket/n_bins:.1f}-{(bucket+1)/n_bins:.1f}"
            bins[key] += 1
    return bins


def confidence_interval_95(p: float, n: int) -> tuple[float, float]:
    """
    Wilson score 95% confidence interval for a proportion p over n trials.

    Why Wilson and not Wald (p ± 1.96*sqrt(p(1-p)/n))?
        Wald breaks near 0 and 1 — you can get negative lower bounds.
        Wilson stays valid across the full [0,1] range.
    """
    if n == 0:
        return (0.0, 1.0)
    z = 1.96
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    margin = (z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / (1 + z**2 / n)
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def evaluate(
    orchestrator_outputs: list[dict],
    raw_model_outputs: list[str],
    ground_truth_labels: list[str],
    vix_values: list[float],
    window_label: str = "full",
) -> dict:
    """
    Run the full eval suite against one window of predictions.

    Args:
        orchestrator_outputs: final signals after orchestrator processing
        raw_model_outputs:    raw text from model before orchestrator
        ground_truth_labels:  CE / PE / NEUTRAL from market_states
        vix_values:           India VIX for each row (for regime split)
        window_label:         e.g. "W1: days31-35"

    Returns dict of all metrics with CIs.
    """
    n = len(orchestrator_outputs)
    predictions = [o["direction"] for o in orchestrator_outputs]

    # Overall accuracy
    acc = directional_accuracy(predictions, ground_truth_labels)
    acc_ci = confidence_interval_95(acc, n)

    # Schema pass rate on raw model output
    schema_rate, schema_failures = schema_pass_rate(raw_model_outputs)

    # Conviction validity
    conv_valid = conviction_validity_rate(orchestrator_outputs)

    # Conviction distribution
    conv_dist = conviction_bins(orchestrator_outputs)

    # Orchestrator stats
    suppressed = sum(1 for o in orchestrator_outputs if o.get("reason_code") == "ADX_SUPPRESSED")
    downgraded = sum(1 for o in orchestrator_outputs if o.get("reason_code") == "LOW_CONVICTION")
    parse_failed = sum(1 for o in orchestrator_outputs if o.get("reason_code") == "PARSE_FAILURE")

    suppression_rate = suppressed / n
    downgrade_rate = downgraded / n
    parse_failure_rate = parse_failed / n

    # Regime split
    high_vix_mask = [v >= THRESHOLDS["vix_high_threshold"] for v in vix_values]
    high_vix_preds = [predictions[i] for i, m in enumerate(high_vix_mask) if m]
    high_vix_labels = [ground_truth_labels[i] for i, m in enumerate(high_vix_mask) if m]
    low_vix_preds = [predictions[i] for i, m in enumerate(high_vix_mask) if not m]
    low_vix_labels = [ground_truth_labels[i] for i, m in enumerate(high_vix_mask) if not m]

    acc_high_vix = directional_accuracy(high_vix_preds, high_vix_labels)
    acc_low_vix = directional_accuracy(low_vix_preds, low_vix_labels)
    acc_high_vix_ci = confidence_interval_95(acc_high_vix, len(high_vix_preds))
    acc_low_vix_ci = confidence_interval_95(acc_low_vix, len(low_vix_preds))

    # Pass/fail vs committed thresholds
    passes = {
        "directional_accuracy": acc >= THRESHOLDS["min_directional_accuracy"],
        "schema_pass_rate": schema_rate >= THRESHOLDS["min_schema_pass_rate"],
        "conviction_validity": conv_valid >= THRESHOLDS["min_conviction_validity_rate"],
        "suppression_rate_in_range": (
            THRESHOLDS["expected_suppression_rate_min"]
            <= suppression_rate
            <= THRESHOLDS["expected_suppression_rate_max"]
        ),
        "accuracy_high_vix": acc_high_vix >= THRESHOLDS["min_accuracy_high_vix"],
        "accuracy_low_vix": acc_low_vix >= THRESHOLDS["min_accuracy_low_vix"],
    }

    return {
        "window": window_label,
        "n": n,
        "directional_accuracy": round(acc, 4),
        "directional_accuracy_ci": (round(acc_ci[0], 4), round(acc_ci[1], 4)),
        "schema_pass_rate": round(schema_rate, 4),
        "conviction_validity_rate": round(conv_valid, 4),
        "conviction_distribution": conv_dist,
        "suppression_rate": round(suppression_rate, 4),
        "downgrade_rate": round(downgrade_rate, 4),
        "parse_failure_rate": round(parse_failure_rate, 4),
        "accuracy_high_vix": round(acc_high_vix, 4),
        "accuracy_high_vix_ci": (round(acc_high_vix_ci[0], 4), round(acc_high_vix_ci[1], 4)),
        "accuracy_low_vix": round(acc_low_vix, 4),
        "accuracy_low_vix_ci": (round(acc_low_vix_ci[0], 4), round(acc_low_vix_ci[1], 4)),
        "n_high_vix": len(high_vix_preds),
        "n_low_vix": len(low_vix_preds),
        "passes": passes,
        "overall_pass": all(passes.values()),
    }


def print_results(results: list[dict]):
    """Pretty-print evaluation results for all windows."""
    print("\n" + "=" * 70)
    print("EVAL SUITE RESULTS")
    print("=" * 70)
    print(f"{'Window':<20} {'Acc':>6} {'95% CI':>16} {'Schema':>8} {'Supp%':>7} {'Pass'}")
    print("-" * 70)
    for r in results:
        ci = r["directional_accuracy_ci"]
        print(
            f"{r['window']:<20} "
            f"{r['directional_accuracy']:>6.3f} "
            f"[{ci[0]:.3f},{ci[1]:.3f}]  "
            f"{r['schema_pass_rate']:>7.3f} "
            f"{r['suppression_rate']:>6.1%} "
            f"{'PASS' if r['overall_pass'] else 'FAIL'}"
        )
    print()
    print("Committed thresholds:")
    for k, v in THRESHOLDS.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    # Smoke test: verify the suite runs on dummy data
    import random
    random.seed(42)

    dummy_signals = [
        {
            "direction": random.choice(["CE", "PE", "NEUTRAL"]),
            "conviction": round(random.uniform(0.3, 0.8), 2),
            "horizon": "intraday",
            "signal_id": f"test-{i}",
            "generated_at": "2024-11-01T09:15:00+05:30",
            "reason_code": random.choice(["OK", "ADX_SUPPRESSED", "LOW_CONVICTION"]),
        }
        for i in range(50)
    ]
    raw_outputs = [json.dumps(s) for s in dummy_signals]
    labels = [random.choice(["CE", "PE", "NEUTRAL"]) for _ in range(50)]
    vix_vals = [random.uniform(12, 30) for _ in range(50)]

    result = evaluate(dummy_signals, raw_outputs, labels, vix_vals, window_label="smoke-test")
    print_results([result])
    print("Smoke test passed — eval suite is functional.")
