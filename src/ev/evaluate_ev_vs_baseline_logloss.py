# -*- coding: utf-8 -*-
"""
evaluate_ev_vs_baseline_logloss.py
==================================

Compare EV full_c method vs empirical strategy-winrate baseline
using overall test-frequency-weighted logistic loss.

Main purpose:
  1. EV full_c can evaluate train-unseen A-C as long as A has train context.
  2. Empirical A-C baseline can only evaluate train-observed A-C.
  3. Therefore we report:
      - EV on all EV-coverable test strategies
      - EV on common observed strategies
      - empirical baseline on common observed strategies

Usage example:

python -u src/ev/evaluate_ev_vs_baseline_logloss.py \
  --artifacts_dir artifacts/global \
  --experiment global \
  --phase front3 \
  --feature_type action \
  --candidate_mode full_c \
  --min_n_test 1

If ev_path is omitted, it uses:
    {artifacts_dir}/ev/{phase}/ev_table_{feature_type}_{candidate_mode}.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd


FeatureType = Literal["action", "action_spin"]
PhaseType = Literal["front3", "receive", "late"]
ExperimentType = Literal["global", "self_player", "opponent"]

LABEL_CANDIDATES = ["y_win", "y_server_win", "y_A_win"]


# ---------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------

def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def save_json(obj: dict, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_joblib(path: str | Path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    return joblib.load(path)


def load_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


# ---------------------------------------------------------------------
# Key definitions
# ---------------------------------------------------------------------

def get_label_col(df: pd.DataFrame) -> str:
    for col in LABEL_CANDIDATES:
        if col in df.columns:
            return col
    raise KeyError(f"Cannot find label column. Tried {LABEL_CANDIDATES}")


def filter_phase_df(df: pd.DataFrame, phase: PhaseType) -> pd.DataFrame:
    """
    Keep consistent with evaluate_ev.py and evaluate_empirical_baseline.py.

    If phase column exists:
      use phase directly.

    If only is_front3 exists:
      front3 -> is_front3 == 1
      late / receive -> is_front3 == 0
    """
    if "phase" in df.columns:
        return df[df["phase"] == phase].reset_index(drop=True)

    if "is_front3" in df.columns:
        if phase == "front3":
            return df[df["is_front3"] == 1].reset_index(drop=True)
        return df[df["is_front3"] == 0].reset_index(drop=True)

    return df.reset_index(drop=True)


def get_entity_group_cols(experiment: ExperimentType) -> list[str]:
    if experiment == "self_player":
        return ["A1_playerId"]
    if experiment == "opponent":
        return ["B1_playerId"]
    return []


def get_strategy_cols(feature_type: FeatureType) -> list[str]:
    if feature_type == "action":
        return ["A1_actionId", "C_actionId"]

    if feature_type == "action_spin":
        return ["A1_actionId", "A1_spinId", "C_actionId", "C_spinId"]

    raise ValueError(f"Unsupported feature_type: {feature_type}")


def get_key_cols(experiment: ExperimentType, feature_type: FeatureType) -> list[str]:
    return get_entity_group_cols(experiment) + get_strategy_cols(feature_type)


def resolve_ev_path(
    artifact_dir: Path,
    phase: PhaseType,
    feature_type: FeatureType,
    candidate_mode: str,
) -> Path:
    return artifact_dir / "ev" / phase / f"ev_table_{feature_type}_{candidate_mode}.csv"


# ---------------------------------------------------------------------
# Build empirical baseline and test stats
# ---------------------------------------------------------------------

def build_train_empirical_baseline(
    train_df: pd.DataFrame,
    experiment: ExperimentType,
    feature_type: FeatureType,
    phase: PhaseType,
) -> pd.DataFrame:
    """
    Empirical A-C baseline:
      baseline_EV(s) = mean train win rate of strategy s.

    This only exists for train-observed strategies.
    """
    phase_df = filter_phase_df(train_df, phase)
    if phase_df.empty:
        raise ValueError(f"No train rows found for phase={phase}")

    label_col = get_label_col(phase_df)
    key_cols = get_key_cols(experiment, feature_type)

    baseline_df = (
        phase_df
        .groupby(key_cols, as_index=False)
        .agg(
            n_train=(label_col, "count"),
            baseline_EV=(label_col, "mean"),
            baseline_std=(label_col, "std"),
        )
        .sort_values("n_train", ascending=False)
        .reset_index(drop=True)
    )

    baseline_df["baseline_std"] = baseline_df["baseline_std"].fillna(0.0)
    return baseline_df


def build_test_strategy_stats(
    test_df: pd.DataFrame,
    experiment: ExperimentType,
    feature_type: FeatureType,
    phase: PhaseType,
) -> pd.DataFrame:
    """
    Test strategy-level ground truth:
      test_winrate(s) = mean test win rate of strategy s
      n_test(s) = frequency of strategy s in test set
    """
    phase_df = filter_phase_df(test_df, phase)
    if phase_df.empty:
        raise ValueError(f"No test rows found for phase={phase}")

    label_col = get_label_col(phase_df)
    key_cols = get_key_cols(experiment, feature_type)

    test_stats_df = (
        phase_df
        .groupby(key_cols, as_index=False)
        .agg(
            n_test=(label_col, "count"),
            test_winrate=(label_col, "mean"),
        )
        .sort_values("n_test", ascending=False)
        .reset_index(drop=True)
    )

    return test_stats_df


# ---------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------

def compute_prob_metrics(
    df: pd.DataFrame,
    pred_col: str,
    y_col: str = "test_winrate",
    weight_col: str = "n_test",
    min_n_test: int = 1,
    eps: float = 1e-6,
) -> dict:
    """
    Strategy-level probability metrics.

    Weighted log loss:
      - sum_s n_test(s) * [ - y_s log(p_s) - (1-y_s) log(1-p_s) ] / sum_s n_test(s)

    Here:
      p_s = predicted probability, e.g. EV or baseline_EV
      y_s = test_winrate
      n_test(s) = test frequency
    """
    required = [pred_col, y_col, weight_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns for metrics: {missing}")

    d = df.dropna(subset=required).copy()
    d = d[d[weight_col] >= min_n_test].reset_index(drop=True)

    if d.empty:
        return {
            "n_strategies": 0,
            "n_test_sum": 0,
            "min_n_test": int(min_n_test),
            "logloss": np.nan,
            "weighted_logloss": np.nan,
            "brier": np.nan,
            "weighted_brier": np.nan,
            "pred_mean": np.nan,
            "truth_mean": np.nan,
        }

    p = d[pred_col].astype(float).clip(eps, 1.0 - eps)
    y = d[y_col].astype(float)
    w = d[weight_col].astype(float)

    per_strategy_logloss = -(
        y * np.log(p) + (1.0 - y) * np.log(1.0 - p)
    )
    per_strategy_brier = (p - y) ** 2

    weight_sum = float(w.sum())

    return {
        "n_strategies": int(len(d)),
        "n_test_sum": int(weight_sum),
        "min_n_test": int(min_n_test),
        "logloss": float(per_strategy_logloss.mean()),
        "weighted_logloss": (
            float(np.average(per_strategy_logloss, weights=w))
            if weight_sum > 0 else np.nan
        ),
        "brier": float(per_strategy_brier.mean()),
        "weighted_brier": (
            float(np.average(per_strategy_brier, weights=w))
            if weight_sum > 0 else np.nan
        ),
        "pred_mean": float(p.mean()),
        "truth_mean": float(y.mean()),
    }


def add_method_row(
    rows: list[dict],
    method: str,
    eval_set: str,
    metrics: dict,
    coverage_n_strategy: int,
    coverage_n_test: int,
    total_test_strategies: int,
    total_test_n: int,
    extra: dict | None = None,
) -> None:
    coverage_strategy_rate = (
        coverage_n_strategy / total_test_strategies
        if total_test_strategies > 0 else np.nan
    )
    coverage_test_rate = (
        coverage_n_test / total_test_n
        if total_test_n > 0 else np.nan
    )

    row = {
        "method": method,
        "eval_set": eval_set,
        "coverage_n_strategy": int(coverage_n_strategy),
        "coverage_n_test": int(coverage_n_test),
        "total_test_strategies": int(total_test_strategies),
        "total_test_n": int(total_test_n),
        "coverage_strategy_rate": float(coverage_strategy_rate),
        "coverage_test_rate": float(coverage_test_rate),
        **metrics,
    }
    if extra:
        row.update(extra)
    rows.append(row)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Compare EV full_c vs empirical baseline with weighted logistic loss."
    )
    parser.add_argument("--artifacts_dir", required=True)
    parser.add_argument(
        "--experiment",
        required=True,
        choices=["global", "self_player", "opponent"],
    )
    parser.add_argument(
        "--phase",
        required=True,
        choices=["front3", "receive", "late"],
    )
    parser.add_argument(
        "--feature_type",
        required=True,
        choices=["action", "action_spin"],
    )
    parser.add_argument(
        "--candidate_mode",
        default="full_c",
        choices=["observed", "full_c"],
        help="EV candidate mode. For your main comparison, use full_c.",
    )
    parser.add_argument(
        "--ev_path",
        default=None,
        help="Optional EV csv path. If omitted, use default artifact path.",
    )
    parser.add_argument(
        "--min_n_test",
        type=int,
        default=1,
        help="Minimum test count per strategy for logloss evaluation.",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=1e-6,
        help="Clipping epsilon for probabilities.",
    )

    args = parser.parse_args()

    artifact_dir = Path(args.artifacts_dir)
    experiment: ExperimentType = args.experiment
    phase: PhaseType = args.phase
    feature_type: FeatureType = args.feature_type
    candidate_mode: str = args.candidate_mode
    min_n_test: int = args.min_n_test
    eps: float = args.eps

    train_path = artifact_dir / "prepared" / "scoring_train.pkl"
    test_path = artifact_dir / "prepared" / "scoring_test.pkl"

    ev_path = (
        Path(args.ev_path)
        if args.ev_path
        else resolve_ev_path(
            artifact_dir=artifact_dir,
            phase=phase,
            feature_type=feature_type,
            candidate_mode=candidate_mode,
        )
    )

    print("=== Compare EV vs Empirical Baseline: Weighted Log Loss ===")
    print(f"artifacts_dir : {artifact_dir}")
    print(f"experiment    : {experiment}")
    print(f"phase         : {phase}")
    print(f"feature_type  : {feature_type}")
    print(f"candidate_mode: {candidate_mode}")
    print(f"train_path    : {train_path}")
    print(f"test_path     : {test_path}")
    print(f"ev_path       : {ev_path}")
    print(f"min_n_test    : {min_n_test}")
    print(f"eps           : {eps}")

    train_df = load_joblib(train_path)
    test_df = load_joblib(test_path)
    ev_df = load_csv(ev_path)

    if "EV" not in ev_df.columns:
        raise KeyError("EV table must contain column 'EV'.")

    key_cols = get_key_cols(experiment, feature_type)
    missing_ev_keys = [c for c in key_cols if c not in ev_df.columns]
    if missing_ev_keys:
        raise KeyError(f"EV table missing key columns: {missing_ev_keys}")

    baseline_df = build_train_empirical_baseline(
        train_df=train_df,
        experiment=experiment,
        feature_type=feature_type,
        phase=phase,
    )

    test_stats_df = build_test_strategy_stats(
        test_df=test_df,
        experiment=experiment,
        feature_type=feature_type,
        phase=phase,
    )

    total_test_strategies = int(len(test_stats_df))
    total_test_n = int(test_stats_df["n_test"].sum())

    # ------------------------------------------------------------
    # Merge predictions with test stats
    # ------------------------------------------------------------

    ev_eval_df = (
        ev_df
        .merge(test_stats_df, on=key_cols, how="inner")
        .reset_index(drop=True)
    )

    baseline_eval_df = (
        baseline_df
        .merge(test_stats_df, on=key_cols, how="inner")
        .reset_index(drop=True)
    )

    # Common set: strategies shared by EV and empirical baseline
    common_keys_df = baseline_eval_df[key_cols].drop_duplicates().copy()

    ev_common_df = (
        ev_eval_df
        .merge(common_keys_df, on=key_cols, how="inner")
        .reset_index(drop=True)
    )

    baseline_common_df = baseline_eval_df.copy()

    # ------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------

    rows: list[dict] = []

    ev_all_metrics = compute_prob_metrics(
        ev_eval_df,
        pred_col="EV",
        y_col="test_winrate",
        weight_col="n_test",
        min_n_test=min_n_test,
        eps=eps,
    )
    add_method_row(
        rows=rows,
        method="EV",
        eval_set=f"{candidate_mode}_all_ev_coverable",
        metrics=ev_all_metrics,
        coverage_n_strategy=len(ev_eval_df),
        coverage_n_test=int(ev_eval_df["n_test"].sum()) if not ev_eval_df.empty else 0,
        total_test_strategies=total_test_strategies,
        total_test_n=total_test_n,
        extra={"prediction_col": "EV"},
    )

    ev_common_metrics = compute_prob_metrics(
        ev_common_df,
        pred_col="EV",
        y_col="test_winrate",
        weight_col="n_test",
        min_n_test=min_n_test,
        eps=eps,
    )
    add_method_row(
        rows=rows,
        method="EV",
        eval_set="common_with_empirical_baseline",
        metrics=ev_common_metrics,
        coverage_n_strategy=len(ev_common_df),
        coverage_n_test=int(ev_common_df["n_test"].sum()) if not ev_common_df.empty else 0,
        total_test_strategies=total_test_strategies,
        total_test_n=total_test_n,
        extra={"prediction_col": "EV"},
    )

    baseline_common_metrics = compute_prob_metrics(
        baseline_common_df,
        pred_col="baseline_EV",
        y_col="test_winrate",
        weight_col="n_test",
        min_n_test=min_n_test,
        eps=eps,
    )
    add_method_row(
        rows=rows,
        method="empirical_AC_baseline",
        eval_set="common_with_ev",
        metrics=baseline_common_metrics,
        coverage_n_strategy=len(baseline_common_df),
        coverage_n_test=int(baseline_common_df["n_test"].sum()) if not baseline_common_df.empty else 0,
        total_test_strategies=total_test_strategies,
        total_test_n=total_test_n,
        extra={"prediction_col": "baseline_EV"},
    )

    comparison_df = pd.DataFrame(rows)

    # Optional: identify cold strategies that EV covers but empirical baseline cannot
    baseline_key_set = set(map(tuple, baseline_eval_df[key_cols].to_numpy()))
    ev_eval_df = ev_eval_df.copy()
    ev_eval_df["_key_tuple"] = list(map(tuple, ev_eval_df[key_cols].to_numpy()))
    ev_cold_like_df = ev_eval_df[~ev_eval_df["_key_tuple"].isin(baseline_key_set)].drop(columns=["_key_tuple"])

    ev_cold_like_metrics = compute_prob_metrics(
        ev_cold_like_df,
        pred_col="EV",
        y_col="test_winrate",
        weight_col="n_test",
        min_n_test=min_n_test,
        eps=eps,
    )
    cold_like_row = {
        "method": "EV",
        "eval_set": "ev_only_not_in_empirical_baseline",
        "note": "These are test strategies covered by EV but not by empirical A-C baseline.",
        "coverage_n_strategy": int(len(ev_cold_like_df)),
        "coverage_n_test": int(ev_cold_like_df["n_test"].sum()) if not ev_cold_like_df.empty else 0,
        "total_test_strategies": total_test_strategies,
        "total_test_n": total_test_n,
        "coverage_strategy_rate": (
            len(ev_cold_like_df) / total_test_strategies
            if total_test_strategies > 0 else np.nan
        ),
        "coverage_test_rate": (
            int(ev_cold_like_df["n_test"].sum()) / total_test_n
            if total_test_n > 0 and not ev_cold_like_df.empty else 0.0
        ),
        **ev_cold_like_metrics,
    }

    # Add EV-only row too, because this is the main evidence for coverage advantage
    comparison_df = pd.concat(
        [comparison_df, pd.DataFrame([cold_like_row])],
        ignore_index=True,
    )

    # ------------------------------------------------------------
    # Save
    # ------------------------------------------------------------

    out_dir = artifact_dir / "ev" / phase /"logloss_comparison"
    ensure_dir(out_dir)

    stem = f"{feature_type}_{candidate_mode}_vs_empirical_logloss"

    comparison_path = out_dir / f"comparison_{stem}.csv"
    metrics_path = out_dir / f"comparison_{stem}.json"
    ev_eval_path = out_dir / f"comparison_ev_eval_{stem}.csv"
    baseline_eval_path = out_dir / f"comparison_baseline_eval_{stem}.csv"
    ev_common_path = out_dir / f"comparison_ev_common_{stem}.csv"
    baseline_common_path = out_dir / f"comparison_baseline_common_{stem}.csv"
    ev_only_path = out_dir / f"comparison_ev_only_not_baseline_{stem}.csv"

    comparison_df.to_csv(comparison_path, index=False)
    ev_eval_df.drop(columns=["_key_tuple"], errors="ignore").to_csv(ev_eval_path, index=False)
    baseline_eval_df.to_csv(baseline_eval_path, index=False)
    ev_common_df.to_csv(ev_common_path, index=False)
    baseline_common_df.to_csv(baseline_common_path, index=False)
    ev_cold_like_df.to_csv(ev_only_path, index=False)

    payload = {
        "experiment": experiment,
        "phase": phase,
        "feature_type": feature_type,
        "candidate_mode": candidate_mode,
        "train_path": str(train_path),
        "test_path": str(test_path),
        "ev_path": str(ev_path),
        "key_cols": key_cols,
        "min_n_test": min_n_test,
        "eps": eps,
        "n_test_strategy_rows": total_test_strategies,
        "n_test_sum": total_test_n,
        "n_ev_rows_raw": int(len(ev_df)),
        "n_baseline_rows_raw": int(len(baseline_df)),
        "n_ev_eval_rows": int(len(ev_eval_df)),
        "n_baseline_eval_rows": int(len(baseline_eval_df)),
        "n_common_rows": int(len(ev_common_df)),
        "n_ev_only_not_baseline_rows": int(len(ev_cold_like_df)),
        "comparison": comparison_df.to_dict(orient="records"),
        "outputs": {
            "comparison_csv": str(comparison_path),
            "ev_eval_csv": str(ev_eval_path),
            "baseline_eval_csv": str(baseline_eval_path),
            "ev_common_csv": str(ev_common_path),
            "baseline_common_csv": str(baseline_common_path),
            "ev_only_not_baseline_csv": str(ev_only_path),
        },
    }

    save_json(payload, metrics_path)

    print("\n=== Comparison ===")
    display_cols = [
        "method",
        "eval_set",
        "n_strategies",
        "n_test_sum",
        "coverage_strategy_rate",
        "coverage_test_rate",
        "weighted_logloss",
        "weighted_brier",
        "logloss",
        "brier",
    ]
    display_cols = [c for c in display_cols if c in comparison_df.columns]
    print(comparison_df[display_cols].to_string(index=False))

    print("\n=== Saved ===")
    print(f"comparison csv        -> {comparison_path}")
    print(f"metrics json          -> {metrics_path}")
    print(f"ev eval csv           -> {ev_eval_path}")
    print(f"baseline eval csv     -> {baseline_eval_path}")
    print(f"ev common csv         -> {ev_common_path}")
    print(f"baseline common csv   -> {baseline_common_path}")
    print(f"ev only csv           -> {ev_only_path}")


if __name__ == "__main__":
    main()