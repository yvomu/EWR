# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


FeatureType = Literal["action", "action_spin"]
PhaseType = Literal["front3", "receive", "late"]
ExperimentType = Literal["global", "self_player", "opponent"]

LABEL_CANDIDATES = ["y_win", "y_server_win", "y_A_win"]


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def load_joblib(path: str | Path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    return joblib.load(path)


def save_json(obj: dict, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def get_label_col(df: pd.DataFrame) -> str:
    for col in LABEL_CANDIDATES:
        if col in df.columns:
            return col
    raise KeyError(f"Cannot find label column. Tried {LABEL_CANDIDATES}")


def filter_phase_df(df: pd.DataFrame, phase: PhaseType) -> pd.DataFrame:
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


def build_train_baseline(
    train_df: pd.DataFrame,
    experiment: ExperimentType,
    feature_type: FeatureType,
    phase: PhaseType,
) -> pd.DataFrame:
    phase_df = filter_phase_df(train_df, phase)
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
    )

    baseline_df["baseline_std"] = baseline_df["baseline_std"].fillna(0.0)
    return baseline_df.sort_values("n_train", ascending=False).reset_index(drop=True)


def build_test_stats(
    test_df: pd.DataFrame,
    experiment: ExperimentType,
    feature_type: FeatureType,
    phase: PhaseType,
) -> pd.DataFrame:
    phase_df = filter_phase_df(test_df, phase)
    label_col = get_label_col(phase_df)
    key_cols = get_key_cols(experiment, feature_type)

    test_stats_df = (
        phase_df
        .groupby(key_cols, as_index=False)
        .agg(
            n_test=(label_col, "count"),
            test_winrate=(label_col, "mean"),
        )
    )

    return test_stats_df.sort_values("n_test", ascending=False).reset_index(drop=True)


def safe_r2(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if len(y_true) == 0:
        return np.nan

    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if ss_tot <= 0:
        return np.nan

    ss_res = float(np.sum((y_true - y_pred) ** 2))
    return float(1.0 - ss_res / ss_tot)


def safe_weighted_r2(y_true, y_pred, weights) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    weights = np.asarray(weights, dtype=float)

    if len(y_true) == 0 or weights.sum() <= 0:
        return np.nan

    y_bar = float(np.average(y_true, weights=weights))
    ss_tot = float(np.sum(weights * (y_true - y_bar) ** 2))
    if ss_tot <= 0:
        return np.nan

    ss_res = float(np.sum(weights * (y_true - y_pred) ** 2))
    return float(1.0 - ss_res / ss_tot)


def compute_topk_overlap(
    df: pd.DataFrame,
    pred_col: str = "baseline_EV",
    y_col: str = "test_winrate",
    ks: list[int] | None = None,
) -> dict:
    if ks is None:
        ks = [3, 5, 10]

    out = {}
    clean = df[[pred_col, y_col]].dropna().copy()
    n = len(clean)

    for k in ks:
        if n == 0:
            out[f"top{k}_overlap_count"] = 0
            out[f"top{k}_overlap_rate"] = np.nan
            continue

        kk = min(k, n)
        top_pred_idx = set(clean.nlargest(kk, pred_col).index.tolist())
        top_true_idx = set(clean.nlargest(kk, y_col).index.tolist())
        overlap = len(top_pred_idx & top_true_idx)

        out[f"top{k}_overlap_count"] = int(overlap)
        out[f"top{k}_overlap_rate"] = float(overlap / kk)

    return out


def evaluate_baseline(
    merged_df: pd.DataFrame,
    min_n_train: int = 10,
    min_n_test: int = 10,
) -> tuple[dict, pd.DataFrame]:
    df = merged_df.dropna(subset=["baseline_EV", "test_winrate", "n_train", "n_test"]).copy()
    df = df[(df["n_train"] >= min_n_train) & (df["n_test"] >= min_n_test)].reset_index(drop=True)

    if df.empty:
        metrics = {
            "n_strategies": 0,
            "min_n_train": int(min_n_train),
            "min_n_test": int(min_n_test),
            "mse": np.nan,
            "weighted_mse": np.nan,
            "r2": np.nan,
            "weighted_r2": np.nan,
            "pearson_r": np.nan,
            "pearson_p": np.nan,
            "spearman_r": np.nan,
            "spearman_p": np.nan,
        }
        metrics.update(compute_topk_overlap(df))
        return metrics, df

    sq_err = (df["baseline_EV"] - df["test_winrate"]) ** 2

    mse = float(sq_err.mean())
    weighted_mse = float(np.average(sq_err, weights=df["n_test"]))

    r2 = safe_r2(df["test_winrate"], df["baseline_EV"])
    weighted_r2 = safe_weighted_r2(df["test_winrate"], df["baseline_EV"], df["n_test"])

    if len(df) >= 2:
        pearson_r, pearson_p = pearsonr(df["baseline_EV"], df["test_winrate"])
        spearman_r, spearman_p = spearmanr(df["baseline_EV"], df["test_winrate"])
    else:
        pearson_r = pearson_p = spearman_r = spearman_p = np.nan

    metrics = {
        "n_strategies": int(len(df)),
        "min_n_train": int(min_n_train),
        "min_n_test": int(min_n_test),
        "mse": mse,
        "weighted_mse": weighted_mse,
        "r2": float(r2) if pd.notna(r2) else np.nan,
        "weighted_r2": float(weighted_r2) if pd.notna(weighted_r2) else np.nan,
        "pearson_r": float(pearson_r) if pd.notna(pearson_r) else np.nan,
        "pearson_p": float(pearson_p) if pd.notna(pearson_p) else np.nan,
        "spearman_r": float(spearman_r) if pd.notna(spearman_r) else np.nan,
        "spearman_p": float(spearman_p) if pd.notna(spearman_p) else np.nan,
        "baseline_EV_mean": float(df["baseline_EV"].mean()),
        "test_winrate_mean": float(df["test_winrate"].mean()),
        "baseline_EV_std": float(df["baseline_EV"].std(ddof=0)),
        "test_winrate_std": float(df["test_winrate"].std(ddof=0)),
    }

    metrics.update(compute_topk_overlap(df))
    return metrics, df


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate empirical strategy win-rate baseline."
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
    parser.add_argument("--min_n_train", type=int, default=10)
    parser.add_argument("--min_n_test", type=int, default=10)

    args = parser.parse_args()

    artifact_dir = Path(args.artifacts_dir)
    train_path = artifact_dir / "prepared" / "scoring_train.pkl"
    test_path = artifact_dir / "prepared" / "scoring_test.pkl"

    train_df = load_joblib(train_path)
    test_df = load_joblib(test_path)

    baseline_df = build_train_baseline(
        train_df=train_df,
        experiment=args.experiment,
        feature_type=args.feature_type,
        phase=args.phase,
    )

    test_stats_df = build_test_stats(
        test_df=test_df,
        experiment=args.experiment,
        feature_type=args.feature_type,
        phase=args.phase,
    )

    key_cols = get_key_cols(args.experiment, args.feature_type)

    merged_df = baseline_df.merge(
        test_stats_df,
        on=key_cols,
        how="left",
    )

    metrics, filtered_df = evaluate_baseline(
        merged_df=merged_df,
        min_n_train=args.min_n_train,
        min_n_test=args.min_n_test,
    )

    out_dir = artifact_dir / "ev" / args.phase
    ensure_dir(out_dir)

    stem = f"{args.feature_type}_empirical_baseline"
    baseline_path = out_dir / f"baseline_train_winrate_{stem}.csv"
    merged_path = out_dir / f"baseline_eval_{stem}.csv"
    filtered_path = out_dir / f"baseline_eval_filtered_{stem}.csv"
    metrics_path = out_dir / f"baseline_metrics_{stem}.json"

    baseline_df.to_csv(baseline_path, index=False)
    merged_df.to_csv(merged_path, index=False)
    filtered_df.to_csv(filtered_path, index=False)

    metrics_payload = {
        "experiment": args.experiment,
        "phase": args.phase,
        "feature_type": args.feature_type,
        "baseline": "train empirical strategy win rate",
        "train_path": str(train_path),
        "test_path": str(test_path),
        "key_cols": key_cols,
        "n_baseline_rows_raw": int(len(baseline_df)),
        "n_test_strategy_rows": int(len(test_stats_df)),
        "n_merged_rows_raw": int(len(merged_df)),
        **metrics,
    }

    save_json(metrics_payload, metrics_path)

    print("=== Empirical Baseline Evaluation ===")
    print(f"saved train baseline -> {baseline_path}")
    print(f"saved merged eval    -> {merged_path}")
    print(f"saved filtered eval  -> {filtered_path}")
    print(f"saved metrics json   -> {metrics_path}")
    print("--- metrics ---")
    for k, v in metrics_payload.items():
        if isinstance(v, float):
            print(f"{k}: {v:.6f}" if pd.notna(v) else f"{k}: nan")
        else:
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()