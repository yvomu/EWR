# -*- coding: utf-8 -*-
'''
python src/ev/evaluate_seen_lowshot.py \
  --artifacts_dir artifacts/self_player \
  --experiment self_player \
  --phase late \
  --feature_type action_spin \
  --candidate_mode observed \
  --min_n_test 3
'''
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from evaluate_ev import (
    load_csv,
    load_joblib,
    filter_phase_df,
    get_label_col,
    get_eval_key_cols,
    resolve_ev_path,
    safe_r2_score,
    safe_weighted_r2_score,
    compute_topk_overlap,
    ensure_dir,
    save_json,
)

FeatureType = Literal["action", "action_spin"]
PhaseType = Literal["front3", "receive", "late"]
ExperimentType = Literal["global", "self_player", "opponent"]


def build_test_stats(test_df, experiment, feature_type, phase):
    phase_df = filter_phase_df(test_df, phase)
    label_col = get_label_col(phase_df)
    key_cols = get_eval_key_cols(experiment, feature_type)

    return (
        phase_df
        .groupby(key_cols, as_index=False)
        .agg(
            n_test=(label_col, "count"),
            test_winrate=(label_col, "mean"),
        )
        .reset_index(drop=True)
    )


def add_shot_bin(df: pd.DataFrame, n_train_col: str = "n_train") -> pd.DataFrame:
    out = df.copy()

    # 也兼容 compute_ev_table 輸出的 count 欄位
    if n_train_col not in out.columns and "count" in out.columns:
        out[n_train_col] = out["count"]

    out["shot_bin"] = pd.cut(
        out[n_train_col],
        bins=[0, 4, 19, np.inf],
        labels=["low_1_4", "mid_5_19", "high_20_plus"],
        include_lowest=True,
    )
    return out


def safe_corr(x, y, method):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2:
        return np.nan
    if np.nanstd(x) <= 0 or np.nanstd(y) <= 0:
        return np.nan
    try:
        if method == "pearson":
            return float(pearsonr(x, y)[0])
        if method == "spearman":
            return float(spearmanr(x, y)[0])
    except Exception:
        return np.nan
    return np.nan


def metrics_for_pred(df, pred_col, y_col="test_winrate", weight_col="n_test"):
    d = df.dropna(subset=[pred_col, y_col, weight_col]).copy()
    if d.empty:
        return {
            "mse": np.nan,
            "weighted_mse": np.nan,
            "r2": np.nan,
            "weighted_r2": np.nan,
            "pearson_r": np.nan,
            "spearman_r": np.nan,
        }

    err = d[pred_col] - d[y_col]
    return {
        "mse": float(np.mean(err ** 2)),
        "weighted_mse": float(np.average(err ** 2, weights=d[weight_col])),
        "r2": safe_r2_score(d[y_col], d[pred_col]),
        "weighted_r2": safe_weighted_r2_score(d[y_col], d[pred_col], d[weight_col]),
        "pearson_r": safe_corr(d[pred_col], d[y_col], "pearson"),
        "spearman_r": safe_corr(d[pred_col], d[y_col], "spearman"),
    }


def summarize_by_bin(df, min_n_test: int):
    rows = []

    d0 = df.dropna(subset=["EV", "baseline_EV", "test_winrate", "n_train", "n_test"]).copy()
    d0 = d0[d0["n_test"] >= min_n_test].reset_index(drop=True)

    for shot_bin, g in d0.groupby("shot_bin", observed=False):
        if g.empty:
            continue

        ev_m = metrics_for_pred(g, "EV")
        base_m = metrics_for_pred(g, "baseline_EV")

        rec = {
            "shot_bin": str(shot_bin),
            "n_strategies": int(len(g)),
            "n_train_min": int(g["n_train"].min()),
            "n_train_max": int(g["n_train"].max()),
            "n_test_sum": int(g["n_test"].sum()),

            "EV_mse": ev_m["mse"],
            "baseline_mse": base_m["mse"],
            "delta_mse_baseline_minus_EV": base_m["mse"] - ev_m["mse"],

            "EV_weighted_mse": ev_m["weighted_mse"],
            "baseline_weighted_mse": base_m["weighted_mse"],
            "delta_weighted_mse_baseline_minus_EV": base_m["weighted_mse"] - ev_m["weighted_mse"],

            "EV_r2": ev_m["r2"],
            "baseline_r2": base_m["r2"],
            "delta_r2_EV_minus_baseline": ev_m["r2"] - base_m["r2"],

            "EV_spearman": ev_m["spearman_r"],
            "baseline_spearman": base_m["spearman_r"],
            "delta_spearman_EV_minus_baseline": ev_m["spearman_r"] - base_m["spearman_r"],

            "EV_pearson": ev_m["pearson_r"],
            "baseline_pearson": base_m["pearson_r"],
            "delta_pearson_EV_minus_baseline": ev_m["pearson_r"] - base_m["pearson_r"],
        }

        # top-k overlap：EV 和 baseline 分開算
        ev_top = compute_topk_overlap(g, ev_col="EV", y_col="test_winrate")
        base_top = compute_topk_overlap(
            g,
            ev_col="baseline_EV",
            y_col="test_winrate",
        )

        for k, v in ev_top.items():
            rec[f"EV_{k}"] = v
        for k, v in base_top.items():
            rec[f"baseline_{k}"] = v

        rows.append(rec)

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts_dir", required=True)
    parser.add_argument("--experiment", required=True, choices=["global", "self_player", "opponent"])
    parser.add_argument("--phase", required=True, choices=["front3", "receive", "late"])
    parser.add_argument("--feature_type", required=True, choices=["action", "action_spin"])
    parser.add_argument("--candidate_mode", default="observed", choices=["observed", "full_c"])
    parser.add_argument("--ev_path", default=None)
    parser.add_argument("--min_n_test", type=int, default=3)
    args = parser.parse_args()

    artifact_dir = Path(args.artifacts_dir)

    ev_path = (
        Path(args.ev_path)
        if args.ev_path
        else resolve_ev_path(
            artifact_dir=artifact_dir,
            phase=args.phase,
            feature_type=args.feature_type,
            candidate_mode=args.candidate_mode,
        )
    )

    train_df = load_joblib(artifact_dir / "prepared" / "scoring_train.pkl")
    test_df = load_joblib(artifact_dir / "prepared" / "scoring_test.pkl")
    ev_df = load_csv(ev_path)

    key_cols = get_eval_key_cols(args.experiment, args.feature_type)

    # 確保 EV 表有 n_train 與 baseline_EV
    # compute_ev_table 通常會輸出 count, train_winrate
    if "n_train" not in ev_df.columns:
        if "count" in ev_df.columns:
            ev_df["n_train"] = ev_df["count"]
        else:
            raise KeyError("EV table missing n_train/count.")

    if "baseline_EV" not in ev_df.columns:
        if "train_winrate" in ev_df.columns:
            ev_df["baseline_EV"] = ev_df["train_winrate"]
        else:
            # 保險：如果 EV 表沒有 train_winrate，就從 train_df 重新 groupby
            train_phase = filter_phase_df(train_df, args.phase)
            label_col = get_label_col(train_phase)
            baseline_df = (
                train_phase
                .groupby(key_cols, as_index=False)
                .agg(
                    n_train=("{}".format(label_col), "count"),
                    baseline_EV=("{}".format(label_col), "mean"),
                )
            )
            ev_df = ev_df.merge(baseline_df, on=key_cols, how="left")

    test_stats = build_test_stats(test_df, args.experiment, args.feature_type, args.phase)

    merged = ev_df.merge(test_stats, on=key_cols, how="left")
    merged = add_shot_bin(merged, n_train_col="n_train")

    summary = summarize_by_bin(merged, min_n_test=args.min_n_test)

    out_dir = artifact_dir / "ev" / args.phase / f"seen_lowshot_{args.feature_type}_{args.candidate_mode}"
    ensure_dir(out_dir)

    merged_path = out_dir / f"{args.experiment}_{args.phase}_{args.feature_type}_seen_lowshot_merged.csv"
    summary_path = out_dir / f"{args.experiment}_{args.phase}_{args.feature_type}_seen_lowshot_summary.csv"
    meta_path = out_dir / f"{args.experiment}_{args.phase}_{args.feature_type}_seen_lowshot_metadata.json"

    merged.to_csv(merged_path, index=False)
    summary.to_csv(summary_path, index=False)

    meta = {
        "experiment": args.experiment,
        "phase": args.phase,
        "feature_type": args.feature_type,
        "candidate_mode": args.candidate_mode,
        "ev_path": str(ev_path),
        "key_cols": key_cols,
        "min_n_test": args.min_n_test,
        "shot_bins": {
            "low_1_4": "1 <= n_train <= 4",
            "mid_5_19": "5 <= n_train <= 19",
            "high_20_plus": "n_train >= 20",
        },
        "n_rows_merged": int(len(merged)),
        "n_rows_with_test": int(merged["test_winrate"].notna().sum()),
    }
    save_json(meta, meta_path)

    print("=== Seen Low-shot Evaluation ===")
    print(summary.to_string(index=False))
    print(f"saved merged  -> {merged_path}")
    print(f"saved summary -> {summary_path}")
    print(f"saved meta    -> {meta_path}")


if __name__ == "__main__":
    main()