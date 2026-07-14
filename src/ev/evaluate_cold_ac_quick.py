# -*- coding: utf-8 -*-
"""
evaluate_cold_ac_quick.py
=========================

快速檢查 EV 對「train 沒出現、test 有出現」A-C 組合的評估能力。

這支腳本不跑 full_c；它只針對 test 裡出現、但 train 裡沒出現的 A-C 組合現場計算 EV，
因此通常會比 full_c 快很多。

定義：
  cold A-C = key_cols 在 test phase 出現，但同一組 key_cols 在 train phase 沒出現。

重要限制：
  - 仍需要同一個 A 在 train phase 出現過，因為 EV(A,C) 要用 train 中的 A_context 做平均。
  - 如果某個 A 完全只在 test 出現，這支腳本會列入 coverage summary，但無法計算 EV。

輸出：
    artifact_dir/ev/{phase}/cold_ac_quick_{feature_type}/
    - cold_ac_targets.csv
    - cold_ac_no_train_a.csv
    - cold_ac_ev_eval.csv
    - cold_ac_per_a_metrics.csv
    - cold_ac_overall_metrics.json

用法範例：
    python -u src/ev/evaluate_cold_ac_quick.py --artifacts_dir artifacts/self_player --experiment self_player  --phase front3  --feature_type action  --min_n_test 1 --min_c_per_a 2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

# 請把這支檔案放在 compute_ev_entity_observed.py 同一層，或確保該模組在 PYTHONPATH 中。
from compute_ev_entity_observed import (
    ensure_dir,
    save_json,
    load_pickle,
    load_joblib,
    get_phase_markov_paths,
    load_scoring_model,
    filter_phase_df,
    get_label_col,
    get_entity_group_cols,
    get_a_cols,
    get_strategy_cols,
    predict_p_b_for_scoring_row,
    predict_scoring_prob,
    _safe_int,
)

FeatureType = Literal["action", "action_spin"]
PhaseType = Literal["front3", "receive", "late"]
ExperimentType = Literal["global", "self_player", "opponent"]


def _group_key_from_row(row: pd.Series, cols: list[str]):
    vals = tuple(_safe_int(row[col]) for col in cols)
    return vals[0] if len(vals) == 1 else vals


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


def safe_corr(x, y, method: str) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2:
        return np.nan, np.nan
    if np.nanstd(x) <= 0 or np.nanstd(y) <= 0:
        return np.nan, np.nan
    try:
        if method == "pearson":
            r, p = pearsonr(x, y)
        elif method == "spearman":
            r, p = spearmanr(x, y)
        else:
            raise ValueError(method)
        return float(r), float(p)
    except Exception:
        return np.nan, np.nan


def calc_metrics(df: pd.DataFrame, ev_col="EV", y_col="test_winrate") -> dict:
    d = df.dropna(subset=[ev_col, y_col]).copy()
    if d.empty:
        return {
            "n_candidates": 0,
            "mse": np.nan,
            "pearson_r": np.nan,
            "pearson_p": np.nan,
            "spearman_r": np.nan,
            "spearman_p": np.nan,
            "r2": np.nan,
        }

    err = d[ev_col].to_numpy(dtype=float) - d[y_col].to_numpy(dtype=float)
    pearson_r, pearson_p = safe_corr(d[ev_col], d[y_col], "pearson")
    spearman_r, spearman_p = safe_corr(d[ev_col], d[y_col], "spearman")

    return {
        "n_candidates": int(len(d)),
        "mse": float(np.mean(err ** 2)),
        "pearson_r": pearson_r,
        "pearson_p": pearson_p,
        "spearman_r": spearman_r,
        "spearman_p": spearman_p,
        "r2": safe_r2(d[y_col], d[ev_col]),
        "ev_mean": float(d[ev_col].mean()),
        "test_winrate_mean": float(d[y_col].mean()),
        "ev_std": float(d[ev_col].std(ddof=0)),
        "test_winrate_std": float(d[y_col].std(ddof=0)),
        "n_test_sum": int(d["n_test"].sum()) if "n_test" in d.columns else np.nan,
    }


def build_cold_targets(
    scoring_train_df: pd.DataFrame,
    scoring_test_df: pd.DataFrame,
    experiment: ExperimentType,
    feature_type: FeatureType,
    phase: PhaseType,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """回傳：可計算 EV 的 cold targets、A 不在 train 的 cold targets、coverage summary。"""
    train_phase = filter_phase_df(scoring_train_df, phase)
    test_phase = filter_phase_df(scoring_test_df, phase)
    if train_phase.empty:
        raise ValueError(f"No train rows found for phase={phase}")
    if test_phase.empty:
        raise ValueError(f"No test rows found for phase={phase}")

    label_col = get_label_col(test_phase)
    entity_cols = get_entity_group_cols(experiment)
    a_cols = get_a_cols(feature_type)
    key_cols = entity_cols + get_strategy_cols(feature_type)
    a_group_cols = entity_cols + a_cols

    train_ac = train_phase[key_cols].drop_duplicates().copy()
    train_ac["_in_train_ac"] = 1

    train_a = train_phase[a_group_cols].drop_duplicates().copy()
    train_a["_has_train_a"] = 1

    test_stats = (
        test_phase
        .groupby(key_cols, as_index=False)
        .agg(n_test=(label_col, "count"), test_winrate=(label_col, "mean"))
        .sort_values("n_test", ascending=False)
        .reset_index(drop=True)
    )

    cold = test_stats.merge(train_ac, on=key_cols, how="left")
    cold = cold[cold["_in_train_ac"].isna()].drop(columns=["_in_train_ac"]).reset_index(drop=True)

    cold = cold.merge(train_a, on=a_group_cols, how="left")
    no_train_a = cold[cold["_has_train_a"].isna()].drop(columns=["_has_train_a"]).reset_index(drop=True)
    cold_eval = cold[cold["_has_train_a"].notna()].drop(columns=["_has_train_a"]).reset_index(drop=True)

    summary = {
        "n_train_rows_phase": int(len(train_phase)),
        "n_test_rows_phase": int(len(test_phase)),
        "n_train_ac_unique": int(len(train_ac)),
        "n_test_ac_unique": int(len(test_stats)),
        "n_cold_ac_test_unique": int(len(cold)),
        "n_cold_ac_with_train_a": int(len(cold_eval)),
        "n_cold_ac_without_train_a": int(len(no_train_a)),
        "cold_ac_with_train_a_rate": float(len(cold_eval) / len(cold)) if len(cold) else np.nan,
        "key_cols": key_cols,
        "a_group_cols": a_group_cols,
    }
    return cold_eval, no_train_a, summary


def compute_ev_for_targets(
    target_df: pd.DataFrame,
    markov_model,
    scoring_bundle: dict,
    scoring_train_df: pd.DataFrame,
    experiment: ExperimentType,
    feature_type: FeatureType,
    phase: PhaseType,
    progress_every: int = 20,
) -> pd.DataFrame:
    """只針對 target_df 中的 cold A-C 組合計算 EV。"""
    if target_df.empty:
        return target_df.assign(EV=np.nan, n_context=0)

    train_phase = filter_phase_df(scoring_train_df, phase)
    entity_cols = get_entity_group_cols(experiment)
    a_cols = get_a_cols(feature_type)
    a_group_cols = entity_cols + a_cols
    grouped = train_phase.groupby(a_group_cols, dropna=False)
    y_states = list(markov_model.y_states)

    records = []
    total = len(target_df)

    for i, (_, strat_row) in enumerate(target_df.iterrows(), 1):
        if progress_every > 0 and (i == 1 or i % progress_every == 0 or i == total):
            print(f"[progress] cold target {i}/{total}")

        gkey = _group_key_from_row(strat_row, a_group_cols)
        try:
            a_context_rows = grouped.get_group(gkey)
        except KeyError:
            # 理論上 build_cold_targets 已經過濾掉，但保險留下。
            continue

        c_action = _safe_int(strat_row["C_actionId"])
        c_spin = _safe_int(strat_row["C_spinId"]) if feature_type == "action_spin" else None

        ev_sum = 0.0
        n_context = 0

        for _, ctx_row in a_context_rows.iterrows():
            p_b = predict_p_b_for_scoring_row(
                markov_model=markov_model,
                scoring_row=ctx_row,
                phase=phase,
                feature_type=feature_type,
                experiment=experiment,
            )

            context_ev = 0.0
            for j, b_state in enumerate(y_states):
                p_bj = float(p_b[j])
                if p_bj == 0.0:
                    continue
                p_win = predict_scoring_prob(
                    bundle=scoring_bundle,
                    row=ctx_row,
                    b_state=int(b_state),
                    c_action=c_action,
                    c_spin=c_spin,
                    phase=phase,
                )
                context_ev += p_bj * p_win

            ev_sum += context_ev
            n_context += 1

        rec = strat_row.to_dict()
        rec["EV"] = float(ev_sum / n_context) if n_context else np.nan
        rec["n_context"] = int(n_context)
        records.append(rec)

    return pd.DataFrame(records)


def add_within_a_ranks(df: pd.DataFrame, experiment: ExperimentType, feature_type: FeatureType) -> pd.DataFrame:
    entity_cols = get_entity_group_cols(experiment)
    a_cols = get_a_cols(feature_type)
    a_group_cols = entity_cols + a_cols
    out = df.copy()
    if out.empty:
        return out
    out["EV_rank_in_A"] = out.groupby(a_group_cols)["EV"].rank(ascending=False, method="average")
    out["test_winrate_rank_in_A"] = out.groupby(a_group_cols)["test_winrate"].rank(ascending=False, method="average")
    out["rank_abs_diff_in_A"] = (out["EV_rank_in_A"] - out["test_winrate_rank_in_A"]).abs()
    return out


def per_a_metrics(
    eval_df: pd.DataFrame,
    experiment: ExperimentType,
    feature_type: FeatureType,
    min_n_test: int,
    min_c_per_a: int,
) -> pd.DataFrame:
    entity_cols = get_entity_group_cols(experiment)
    a_cols = get_a_cols(feature_type)
    a_group_cols = entity_cols + a_cols

    d = eval_df.dropna(subset=["EV", "test_winrate", "n_test"]).copy()
    d = d[d["n_test"] >= min_n_test].reset_index(drop=True)

    rows = []
    for gkey, g in d.groupby(a_group_cols, dropna=False):
        if len(g) < min_c_per_a:
            continue
        m = calc_metrics(g, ev_col="EV", y_col="test_winrate")
        if not isinstance(gkey, tuple):
            gkey = (gkey,)
        rec = {col: _safe_int(val) for col, val in zip(a_group_cols, gkey)}
        rec.update(m)
        rec["n_test_sum"] = int(g["n_test"].sum())
        rows.append(rec)

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["n_candidates", "n_test_sum"], ascending=[False, False]).reset_index(drop=True)
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Quick EV evaluation on test-observed but train-unobserved A-C combinations."
    )
    parser.add_argument("--artifacts_dir", required=True)
    parser.add_argument("--experiment", required=True, choices=["global", "self_player", "opponent"])
    parser.add_argument("--phase", required=True, choices=["front3", "receive", "late"])
    parser.add_argument("--feature_type", required=True, choices=["action", "action_spin"])
    parser.add_argument("--min_n_test", type=int, default=1, help="每個 cold A-C 至少要有幾筆 test 樣本才納入 metrics")
    parser.add_argument("--min_c_per_a", type=int, default=2, help="每個 A 至少幾個 cold C 候選才計算 per-A metrics")
    parser.add_argument("--max_targets", type=int, default=0, help="除錯用；>0 時只算前 N 個 cold targets")
    parser.add_argument("--progress_every", type=int, default=20)
    args = parser.parse_args()

    artifact_dir = Path(args.artifacts_dir)
    scoring_train_df = load_joblib(artifact_dir / "prepared" / "scoring_train.pkl")
    scoring_test_df = load_joblib(artifact_dir / "prepared" / "scoring_test.pkl")

    markov_model_path, _ = get_phase_markov_paths(artifact_dir, args.phase)
    markov_payload = load_pickle(markov_model_path)
    markov_model = markov_payload["model"] if isinstance(markov_payload, dict) and "model" in markov_payload else markov_payload
    scoring_bundle = load_scoring_model(artifact_dir)

    out_dir = artifact_dir / "ev" / args.phase / f"cold_ac_quick_{args.feature_type}"
    ensure_dir(out_dir)

    print("=== Quick Cold A-C EV Evaluation ===")
    print(f"artifacts_dir : {artifact_dir}")
    print(f"experiment    : {args.experiment}")
    print(f"phase         : {args.phase}")
    print(f"feature_type  : {args.feature_type}")
    print(f"min_n_test    : {args.min_n_test}")
    print(f"min_c_per_a   : {args.min_c_per_a}")

    cold_targets, no_train_a, coverage = build_cold_targets(
        scoring_train_df=scoring_train_df,
        scoring_test_df=scoring_test_df,
        experiment=args.experiment,
        feature_type=args.feature_type,
        phase=args.phase,
    )

    if args.max_targets and args.max_targets > 0:
        cold_targets = cold_targets.head(args.max_targets).copy()
        coverage["max_targets_applied"] = int(args.max_targets)

    cold_targets.to_csv(out_dir / "cold_ac_targets.csv", index=False)
    no_train_a.to_csv(out_dir / "cold_ac_no_train_a.csv", index=False)

    print("--- coverage ---")
    for k, v in coverage.items():
        print(f"{k}: {v}")

    eval_df = compute_ev_for_targets(
        target_df=cold_targets,
        markov_model=markov_model,
        scoring_bundle=scoring_bundle,
        scoring_train_df=scoring_train_df,
        experiment=args.experiment,
        feature_type=args.feature_type,
        phase=args.phase,
        progress_every=args.progress_every,
    )
    eval_df = add_within_a_ranks(eval_df, args.experiment, args.feature_type)

    metric_df = eval_df.dropna(subset=["EV", "test_winrate", "n_test"]).copy()
    metric_df = metric_df[metric_df["n_test"] >= args.min_n_test].reset_index(drop=True)

    overall_metrics = calc_metrics(metric_df, ev_col="EV", y_col="test_winrate")
    overall_metrics.update({
        "experiment": args.experiment,
        "phase": args.phase,
        "feature_type": args.feature_type,
        "min_n_test": int(args.min_n_test),
        "min_c_per_a": int(args.min_c_per_a),
        **coverage,
        "n_eval_rows_raw": int(len(eval_df)),
        "n_eval_rows_after_min_n_test": int(len(metric_df)),
    })

    pa_df = per_a_metrics(
        eval_df=eval_df,
        experiment=args.experiment,
        feature_type=args.feature_type,
        min_n_test=args.min_n_test,
        min_c_per_a=args.min_c_per_a,
    )

    if not pa_df.empty:
        for col in ["mse", "pearson_r", "spearman_r", "r2"]:
            overall_metrics[f"per_a_macro_{col}"] = float(pa_df[col].mean(skipna=True))
        overall_metrics["n_A_with_enough_cold_C"] = int(len(pa_df))
    else:
        overall_metrics["n_A_with_enough_cold_C"] = 0

    eval_df.to_csv(out_dir / "cold_ac_ev_eval.csv", index=False)
    pa_df.to_csv(out_dir / "cold_ac_per_a_metrics.csv", index=False)
    save_json(overall_metrics, out_dir / "cold_ac_overall_metrics.json")

    print("--- overall metrics on cold A-C ---")
    for k in ["n_candidates", "mse", "pearson_r", "spearman_r", "r2", "n_test_sum", "n_A_with_enough_cold_C"]:
        v = overall_metrics.get(k)
        if isinstance(v, float):
            print(f"{k}: {v:.6f}" if pd.notna(v) else f"{k}: nan")
        else:
            print(f"{k}: {v}")

    print("--- saved ---")
    print(f"targets      -> {out_dir / 'cold_ac_targets.csv'}")
    print(f"no_train_a   -> {out_dir / 'cold_ac_no_train_a.csv'}")
    print(f"eval         -> {out_dir / 'cold_ac_ev_eval.csv'}")
    print(f"per-A metrics-> {out_dir / 'cold_ac_per_a_metrics.csv'}")
    print(f"overall json -> {out_dir / 'cold_ac_overall_metrics.json'}")


if __name__ == "__main__":
    main()
