# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


FeatureType = Literal["action", "action_spin"]
PhaseType = Literal["front3", "receive", "late"]
ExperimentType = Literal["global", "self_player", "opponent"]

LABEL_CANDIDATES = ["y_win", "y_server_win", "y_A_win"]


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


def get_label_col(df: pd.DataFrame) -> str:
    for col in LABEL_CANDIDATES:
        if col in df.columns:
            return col
    raise KeyError(f"Cannot find label column. Tried {LABEL_CANDIDATES}")


def filter_phase_df(df: pd.DataFrame, phase: PhaseType) -> pd.DataFrame:
    """
    和 compute_ev.py 保持一致：
    - 若有 phase 欄位，直接用 phase 篩。
    - 若只有 is_front3：
        front3 -> is_front3 == 1
        late/receive -> is_front3 == 0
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


def get_a_cols(feature_type: FeatureType) -> list[str]:
    cols = ["A1_actionId"]
    if feature_type == "action_spin":
        cols.append("A1_spinId")
    return cols


def get_c_cols(feature_type: FeatureType) -> list[str]:
    cols = ["C_actionId"]
    if feature_type == "action_spin":
        cols.append("C_spinId")
    return cols


def get_strategy_cols(feature_type: FeatureType) -> list[str]:
    return get_a_cols(feature_type) + get_c_cols(feature_type)


def get_eval_key_cols(experiment: ExperimentType, feature_type: FeatureType) -> list[str]:
    return get_entity_group_cols(experiment) + get_strategy_cols(feature_type)


def build_test_strategy_stats(
    scoring_test_df: pd.DataFrame,
    experiment: ExperimentType,
    feature_type: FeatureType,
    phase: PhaseType,
) -> pd.DataFrame:
    """
    用 strict key 在 test set 上聚合真實策略勝率。
    """
    phase_df = filter_phase_df(scoring_test_df, phase)
    if phase_df.empty:
        raise ValueError(f"No rows found in scoring_test_df for phase={phase}")

    label_col = get_label_col(phase_df)
    key_cols = get_eval_key_cols(experiment, feature_type)

    stats_df = (
        phase_df.groupby(key_cols, as_index=False)
        .agg(
            n_test=(label_col, "count"),
            test_winrate=(label_col, "mean"),
        )
        .sort_values("n_test", ascending=False)
        .reset_index(drop=True)
    )
    return stats_df


def merge_ev_with_test_stats(
    ev_df: pd.DataFrame,
    test_stats_df: pd.DataFrame,
    experiment: ExperimentType,
    feature_type: FeatureType,
) -> pd.DataFrame:
    key_cols = get_eval_key_cols(experiment, feature_type)
    out = ev_df.merge(test_stats_df, on=key_cols, how="left")
    return out


def compute_bin_summary(
    df: pd.DataFrame,
    ev_col: str = "EV",
    y_col: str = "test_winrate",
    weight_col: str = "n_test",
    n_bins: int = 10,
) -> pd.DataFrame:
    """
    依 EV 分箱後做 calibration summary。
    bin edges 固定用 [0,1] 均分。
    """
    tmp = df[[ev_col, y_col, weight_col]].dropna().copy()
    if tmp.empty:
        return pd.DataFrame(
            columns=["ev_bin", "n_strategies", "n_test_sum", "mean_EV", "mean_test_winrate", "sq_err"]
        )

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    tmp["ev_bin"] = pd.cut(
        tmp[ev_col],
        bins=edges,
        include_lowest=True,
        duplicates="drop",
    )

    bin_df = (
        tmp.groupby("ev_bin", as_index=False, observed=False)
        .agg(
            n_strategies=(ev_col, "size"),
            n_test_sum=(weight_col, "sum"),
            mean_EV=(ev_col, "mean"),
            mean_test_winrate=(y_col, "mean"),
        )
    )
    bin_df["sq_err"] = (bin_df["mean_EV"] - bin_df["mean_test_winrate"]) ** 2
    return bin_df


def compute_topk_overlap(
    df: pd.DataFrame,
    ev_col: str = "EV",
    y_col: str = "test_winrate",
    ks: list[int] | None = None,
) -> dict:
    if ks is None:
        ks = [3, 5, 10]

    out = {}
    clean = df[[ev_col, y_col]].dropna().copy()
    n = len(clean)

    for k in ks:
        if n == 0:
            out[f"top{k}_overlap_count"] = 0
            out[f"top{k}_overlap_rate"] = np.nan
            continue

        kk = min(k, n)
        top_ev_idx = set(clean.nlargest(kk, ev_col).index.tolist())
        top_y_idx = set(clean.nlargest(kk, y_col).index.tolist())
        overlap = len(top_ev_idx & top_y_idx)

        out[f"top{k}_overlap_count"] = int(overlap)
        out[f"top{k}_overlap_rate"] = float(overlap / kk) if kk > 0 else np.nan

    return out


def safe_r2_score(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.size == 0:
        return np.nan
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if ss_tot <= 0:
        return np.nan
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    return float(1.0 - ss_res / ss_tot)



def safe_weighted_r2_score(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    weights: pd.Series | np.ndarray,
) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if y_true.size == 0 or weights.size == 0:
        return np.nan
    weight_sum = float(weights.sum())
    if weight_sum <= 0:
        return np.nan
    y_bar = float(np.average(y_true, weights=weights))
    ss_tot = float(np.sum(weights * (y_true - y_bar) ** 2))
    if ss_tot <= 0:
        return np.nan
    ss_res = float(np.sum(weights * (y_true - y_pred) ** 2))
    return float(1.0 - ss_res / ss_tot)



def evaluate_strategy_level(
    merged_df: pd.DataFrame,
    ev_col: str = "EV",
    y_col: str = "test_winrate",
    min_n_test: int = 3,
    n_bins: int = 10,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """
    對 merge 後的策略表做評估。
    """
    required_cols = [ev_col, y_col, "n_test"]
    missing = [c for c in required_cols if c not in merged_df.columns]
    if missing:
        raise KeyError(f"Merged df missing columns: {missing}")

    df = merged_df.dropna(subset=[ev_col, y_col, "n_test"]).copy()
    df = df[df["n_test"] >= min_n_test].reset_index(drop=True)

    if df.empty:
        metrics = {
            "n_strategies": 0,
            "min_n_test": int(min_n_test),
            "mse": np.nan,
            "weighted_mse": np.nan,
            "r2": np.nan,
            "weighted_r2": np.nan,
            "pearson_r": np.nan,
            "pearson_p": np.nan,
            "spearman_r": np.nan,
            "spearman_p": np.nan,
            "bin_mse": np.nan,
            "weighted_bin_mse": np.nan,
        }
        metrics.update(compute_topk_overlap(df))
        return metrics, df, pd.DataFrame()

    sq_err = (df[ev_col] - df[y_col]) ** 2
    mse = float(sq_err.mean())
    r2 = safe_r2_score(df[y_col], df[ev_col])

    weight_sum = float(df["n_test"].sum())
    weighted_mse = float(np.average(sq_err, weights=df["n_test"])) if weight_sum > 0 else np.nan
    weighted_r2 = safe_weighted_r2_score(df[y_col], df[ev_col], df["n_test"])

    if len(df) >= 2:
        try:
            pearson_r, pearson_p = pearsonr(df[ev_col], df[y_col])
        except Exception:
            pearson_r, pearson_p = np.nan, np.nan

        try:
            spearman_r, spearman_p = spearmanr(df[ev_col], df[y_col])
        except Exception:
            spearman_r, spearman_p = np.nan, np.nan
    else:
        pearson_r, pearson_p = np.nan, np.nan
        spearman_r, spearman_p = np.nan, np.nan

    bin_df = compute_bin_summary(
        df=df,
        ev_col=ev_col,
        y_col=y_col,
        weight_col="n_test",
        n_bins=n_bins,
    )

    if bin_df.empty:
        bin_mse = np.nan
        weighted_bin_mse = np.nan
    else:
        bin_mse = float(bin_df["sq_err"].mean())
        if float(bin_df["n_test_sum"].sum()) > 0:
            weighted_bin_mse = float(np.average(bin_df["sq_err"], weights=bin_df["n_test_sum"]))
        else:
            weighted_bin_mse = np.nan

    metrics = {
        "n_strategies": int(len(df)),
        "min_n_test": int(min_n_test),
        "mse": mse,
        "weighted_mse": weighted_mse,
        "r2": float(r2) if pd.notna(r2) else np.nan,
        "weighted_r2": float(weighted_r2) if pd.notna(weighted_r2) else np.nan,
        "pearson_r": float(pearson_r) if pd.notna(pearson_r) else np.nan,
        "pearson_p": float(pearson_p) if pd.notna(pearson_p) else np.nan,
        "spearman_r": float(spearman_r) if pd.notna(spearman_r) else np.nan,
        "spearman_p": float(spearman_p) if pd.notna(spearman_p) else np.nan,
        "bin_mse": bin_mse,
        "weighted_bin_mse": weighted_bin_mse,
        "ev_mean": float(df[ev_col].mean()),
        "test_winrate_mean": float(df[y_col].mean()),
        "ev_std": float(df[ev_col].std(ddof=0)),
        "test_winrate_std": float(df[y_col].std(ddof=0)),
    }
    metrics.update(compute_topk_overlap(df, ev_col=ev_col, y_col=y_col))
    return metrics, df, bin_df


def plot_ev_vs_winrate(
    df: pd.DataFrame,
    out_path: str | Path,
    title: str,
    ev_col: str = "EV",
    y_col: str = "test_winrate",
    size_col: str = "n_test",
) -> None:
    plot_df = df.dropna(subset=[ev_col, y_col]).copy()
    if plot_df.empty:
        print(f"[warn] no data to plot: {out_path}")
        return

    if size_col in plot_df.columns:
        sizes = np.clip(plot_df[size_col].to_numpy(dtype=float), 1, None)
        sizes = 20 + 5 * np.sqrt(sizes)
    else:
        sizes = 30

    lo = min(float(plot_df[ev_col].min()), float(plot_df[y_col].min()), 0.0)
    hi = max(float(plot_df[ev_col].max()), float(plot_df[y_col].max()), 1.0)

    plt.figure(figsize=(6.5, 6.5))
    plt.scatter(plot_df[ev_col], plot_df[y_col], s=sizes, alpha=0.65)
    plt.plot([lo, hi], [lo, hi], linewidth=1.2)

    plt.xlim(lo, hi)
    plt.ylim(lo, hi)
    plt.xlabel("Strategy EWV")
    plt.ylabel("Strategy win rate")
    plt.title(title)
    plt.tight_layout()

    out_path = Path(out_path)
    ensure_dir(out_path.parent)
    plt.savefig(out_path, dpi=220)
    plt.close()


def resolve_ev_path(
    artifact_dir: Path,
    phase: PhaseType,
    feature_type: FeatureType,
    candidate_mode: str,
) -> Path:
    return artifact_dir / "ev" / phase / f"ev_table_{feature_type}_{candidate_mode}.csv"


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate one EWV table against test-set strategy win rates."
    )
    parser.add_argument("--artifacts_dir", required=True, help="Experiment artifact dir")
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
        default="observed",
        choices=["observed", "full_c"],
    )
    parser.add_argument(
        "--ev_path",
        default=None,
        help="Optional. If omitted, use default path under artifacts_dir/ev/{phase}/...",
    )

    parser.add_argument("--min_n_test", type=int, default=10)
    parser.add_argument("--n_bins", type=int, default=10)
    args = parser.parse_args()

    artifact_dir = Path(args.artifacts_dir)
    experiment: ExperimentType = args.experiment
    phase: PhaseType = args.phase
    feature_type: FeatureType = args.feature_type
    candidate_mode: str = args.candidate_mode
    min_n_test: int = args.min_n_test
    n_bins: int = args.n_bins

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
    test_path = artifact_dir / "prepared" / "scoring_test.pkl"

    print("=== Evaluate EWV ===")
    print(f"artifacts_dir : {artifact_dir}")
    print(f"experiment    : {experiment}")
    print(f"phase         : {phase}")
    print(f"feature_type  : {feature_type}")
    print(f"candidate_mode: {candidate_mode}")
    print(f"ev_path       : {ev_path}")
    print(f"test_path     : {test_path}")
    print(f"min_n_test    : {min_n_test}")
    print(f"n_bins        : {n_bins}")

    ev_df = load_csv(ev_path)
    scoring_test_df = load_joblib(test_path)

    if "EV" not in ev_df.columns:
        raise KeyError("EV table must contain column 'EV'.")

    key_cols = get_eval_key_cols(experiment, feature_type)
    missing_key_cols = [c for c in key_cols if c not in ev_df.columns]
    if missing_key_cols:
        raise KeyError(f"EV table missing key columns: {missing_key_cols}")

    test_stats_df = build_test_strategy_stats(
        scoring_test_df=scoring_test_df,
        experiment=experiment,
        feature_type=feature_type,
        phase=phase,
    )

    merged_df = merge_ev_with_test_stats(
        ev_df=ev_df,
        test_stats_df=test_stats_df,
        experiment=experiment,
        feature_type=feature_type,
    )

    metrics, eval_df, bin_df = evaluate_strategy_level(
        merged_df=merged_df,
        ev_col="EV",
        y_col="test_winrate",
        min_n_test=min_n_test,
        n_bins=n_bins,
    )

    out_dir = artifact_dir / "ev" / phase
    ensure_dir(out_dir)

    stem = f"{feature_type}_{candidate_mode}"
    merged_path = out_dir / f"ev_eval_{stem}.csv"
    metrics_path = out_dir / f"ev_metrics_{stem}.json"
    bin_path = out_dir / f"ev_bin_summary_{stem}.csv"
    scatter_path = out_dir / f"ev_scatter_{stem}.pdf"

    merged_df.to_csv(merged_path, index=False)
    eval_df.to_csv(merged_path.with_name(f"ev_eval_filtered_{stem}.csv"), index=False)
    bin_df.to_csv(bin_path, index=False)

    metrics_payload = {
        "experiment": experiment,
        "phase": phase,
        "feature_type": feature_type,
        "candidate_mode": candidate_mode,
        "ev_path": str(ev_path),
        "test_path": str(test_path),
        "key_cols": key_cols,
        "n_ev_rows_raw": int(len(ev_df)),
        "n_merged_rows_raw": int(len(merged_df)),
        "n_test_strategy_rows": int(len(test_stats_df)),
        **metrics,
    }
    save_json(metrics_payload, metrics_path)

    title = f"{experiment} | {phase} | {feature_type} | {candidate_mode}"
    plot_ev_vs_winrate(
        df=eval_df,
        out_path=scatter_path,
        title=title,
        ev_col="EV",
        y_col="test_winrate",
        size_col="n_test",
    )

    print(f"saved merged eval csv   -> {merged_path}")
    print(f"saved filtered eval csv -> {merged_path.with_name(f'ev_eval_filtered_{stem}.csv')}")
    print(f"saved metrics json      -> {metrics_path}")
    print(f"saved bin summary csv   -> {bin_path}")
    print(f"saved scatter pdf       -> {scatter_path}")
    print("--- metrics ---")
    for k, v in metrics_payload.items():
        if isinstance(v, float):
            print(f"{k}: {v:.6f}" if pd.notna(v) else f"{k}: nan")
        else:
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
