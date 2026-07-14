# -*- coding: utf-8 -*-
"""
evaluate_player_seen_lowshot.py
================================

針對「特定選手」做 seen strategy + low-shot 分析。

不改原本 evaluate_seen_lowshot.py。
這支腳本直接讀既有 EV table，篩單一 player 後，依 n_train 分桶比較：
  - EV
  - empirical baseline = train_winrate

適用：
  self_player:
    player_col = A1_playerId
    key = A1_playerId + strategy

  opponent:
    player_col = B1_playerId
    key = B1_playerId + strategy

輸出：
        artifacts/.../ev/{phase}/player_seen_lowshot_{feature_type}_{candidate_mode}_{player_col}_{player_id}/
    - player_seen_lowshot_merged.csv
    - player_seen_lowshot_summary.csv
    - player_seen_lowshot_metadata.json

用法範例：

self_player:
python src/ev/evaluate_player_seen_lowshot.py \
  --artifacts_dir artifacts/self_player \
  --experiment self_player \
  --phase late \
  --feature_type action_spin \
  --candidate_mode observed \
  --player_id 12 \
  --min_n_test 3

opponent:
python src/ev/evaluate_player_seen_lowshot.py \
  --artifacts_dir artifacts/opponent \
  --experiment opponent \
  --phase late \
  --feature_type action_spin \
  --candidate_mode observed \
  --player_id 12 \
  --min_n_test 3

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


FeatureType = Literal["action", "action_spin"]
PhaseType = Literal["front3", "receive", "late"]
ExperimentType = Literal["global", "self_player", "opponent"]
PlayerRole = Literal["auto", "self", "opponent"]

LABEL_CANDIDATES = ["y_win", "y_server_win", "y_A_win"]


# -----------------------------
# Basic IO
# -----------------------------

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


# -----------------------------
# Column helpers
# -----------------------------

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


def resolve_player_col(experiment: ExperimentType, player_role: PlayerRole) -> str:
    if player_role == "self":
        return "A1_playerId"

    if player_role == "opponent":
        return "B1_playerId"

    # auto
    if experiment == "self_player":
        return "A1_playerId"

    if experiment == "opponent":
        return "B1_playerId"

    raise ValueError(
        "Player-specific analysis requires experiment self_player or opponent."
    )


def resolve_ev_path(
    artifact_dir: Path,
    phase: PhaseType,
    feature_type: FeatureType,
    candidate_mode: str,
) -> Path:
    return artifact_dir / "ev" / phase / f"ev_table_{feature_type}_{candidate_mode}.csv"


# -----------------------------
# Test stats
# -----------------------------

def build_test_stats(
    scoring_test_df: pd.DataFrame,
    experiment: ExperimentType,
    feature_type: FeatureType,
    phase: PhaseType,
) -> pd.DataFrame:
    phase_df = filter_phase_df(scoring_test_df, phase)
    if phase_df.empty:
        raise ValueError(f"No test rows found for phase={phase}")

    label_col = get_label_col(phase_df)
    key_cols = get_key_cols(experiment, feature_type)

    missing = [c for c in key_cols if c not in phase_df.columns]
    if missing:
        raise KeyError(f"Test df missing key columns: {missing}")

    return (
        phase_df
        .groupby(key_cols, as_index=False)
        .agg(
            n_test=(label_col, "count"),
            test_winrate=(label_col, "mean"),
        )
        .sort_values("n_test", ascending=False)
        .reset_index(drop=True)
    )


# -----------------------------
# Metrics
# -----------------------------

def safe_corr(x, y, method: str) -> float:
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

    raise ValueError(method)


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

    if len(y_true) == 0 or len(weights) == 0:
        return np.nan

    wsum = float(weights.sum())
    if wsum <= 0:
        return np.nan

    y_bar = float(np.average(y_true, weights=weights))
    ss_tot = float(np.sum(weights * (y_true - y_bar) ** 2))
    if ss_tot <= 0:
        return np.nan

    ss_res = float(np.sum(weights * (y_true - y_pred) ** 2))
    return float(1.0 - ss_res / ss_tot)


def compute_topk_overlap(
    df: pd.DataFrame,
    pred_col: str,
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
        pred_idx = set(clean.nlargest(kk, pred_col).index.tolist())
        true_idx = set(clean.nlargest(kk, y_col).index.tolist())
        overlap = len(pred_idx & true_idx)

        out[f"top{k}_overlap_count"] = int(overlap)
        out[f"top{k}_overlap_rate"] = float(overlap / kk) if kk > 0 else np.nan

    return out


def metrics_for_pred(
    df: pd.DataFrame,
    pred_col: str,
    y_col: str = "test_winrate",
    weight_col: str = "n_test",
) -> dict:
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

    err = d[pred_col].to_numpy(dtype=float) - d[y_col].to_numpy(dtype=float)
    weights = d[weight_col].to_numpy(dtype=float)

    return {
        "mse": float(np.mean(err ** 2)),
        "weighted_mse": float(np.average(err ** 2, weights=weights)) if weights.sum() > 0 else np.nan,
        "r2": safe_r2(d[y_col], d[pred_col]),
        "weighted_r2": safe_weighted_r2(d[y_col], d[pred_col], d[weight_col]),
        "pearson_r": safe_corr(d[pred_col], d[y_col], "pearson"),
        "spearman_r": safe_corr(d[pred_col], d[y_col], "spearman"),
    }


# -----------------------------
# Low-shot binning
# -----------------------------

def normalize_ev_columns(ev_df: pd.DataFrame) -> pd.DataFrame:
    out = ev_df.copy()

    if "EV" not in out.columns:
        raise KeyError("EV table must contain column 'EV'.")

    # compute_ev_entity_observed.py 輸出 count / train_winrate
    if "n_train" not in out.columns:
        if "count" in out.columns:
            out["n_train"] = out["count"]
        else:
            raise KeyError("EV table missing n_train/count.")

    if "baseline_EV" not in out.columns:
        if "train_winrate" in out.columns:
            out["baseline_EV"] = out["train_winrate"]
        else:
            raise KeyError("EV table missing baseline_EV/train_winrate.")

    return out


def add_shot_bin(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["shot_bin"] = pd.cut(
        out["n_train"],
        bins=[0, 4, 19, np.inf],
        labels=["low_1_4", "mid_5_19", "high_20_plus"],
        include_lowest=True,
    )
    return out


def summarize_by_bin(df: pd.DataFrame, min_n_test: int) -> pd.DataFrame:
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

            "EV_pearson": ev_m["pearson_r"],
            "baseline_pearson": base_m["pearson_r"],
            "delta_pearson_EV_minus_baseline": ev_m["pearson_r"] - base_m["pearson_r"],

            "EV_spearman": ev_m["spearman_r"],
            "baseline_spearman": base_m["spearman_r"],
            "delta_spearman_EV_minus_baseline": ev_m["spearman_r"] - base_m["spearman_r"],
        }

        ev_top = compute_topk_overlap(g, pred_col="EV")
        base_top = compute_topk_overlap(g, pred_col="baseline_EV")

        for k, v in ev_top.items():
            rec[f"EV_{k}"] = v
        for k, v in base_top.items():
            rec[f"baseline_{k}"] = v

        rows.append(rec)

    return pd.DataFrame(rows)


# -----------------------------
# Player coverage helper
# -----------------------------

def build_player_coverage(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    phase: PhaseType,
    player_col: str,
) -> pd.DataFrame:
    train_phase = filter_phase_df(train_df, phase)
    test_phase = filter_phase_df(test_df, phase)

    train_cnt = (
        train_phase.groupby(player_col)
        .size()
        .reset_index(name="n_train_rows")
        if player_col in train_phase.columns
        else pd.DataFrame(columns=[player_col, "n_train_rows"])
    )

    test_cnt = (
        test_phase.groupby(player_col)
        .size()
        .reset_index(name="n_test_rows")
        if player_col in test_phase.columns
        else pd.DataFrame(columns=[player_col, "n_test_rows"])
    )

    out = train_cnt.merge(test_cnt, on=player_col, how="outer").fillna(0)
    out["n_train_rows"] = out["n_train_rows"].astype(int)
    out["n_test_rows"] = out["n_test_rows"].astype(int)
    out["n_total_rows"] = out["n_train_rows"] + out["n_test_rows"]
    return out.sort_values(["n_test_rows", "n_train_rows"], ascending=False).reset_index(drop=True)


# -----------------------------
# Main
# -----------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts_dir", required=True)
    parser.add_argument("--experiment", required=True, choices=["self_player", "opponent"])
    parser.add_argument("--phase", required=True, choices=["front3", "receive", "late"])
    parser.add_argument("--feature_type", required=True, choices=["action", "action_spin"])
    parser.add_argument("--candidate_mode", default="observed", choices=["observed", "full_c"])

    parser.add_argument("--player_id", type=int, required=True)
    parser.add_argument(
        "--player_role",
        default="auto",
        choices=["auto", "self", "opponent"],
        help="auto: self_player->A1_playerId, opponent->B1_playerId.",
    )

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

    train_path = artifact_dir / "prepared" / "scoring_train.pkl"
    test_path = artifact_dir / "prepared" / "scoring_test.pkl"

    train_df = load_joblib(train_path)
    test_df = load_joblib(test_path)
    ev_df = normalize_ev_columns(load_csv(ev_path))

    key_cols = get_key_cols(args.experiment, args.feature_type)
    player_col = resolve_player_col(args.experiment, args.player_role)

    missing_ev = [c for c in key_cols if c not in ev_df.columns]
    if missing_ev:
        raise KeyError(
            f"EV table missing key columns: {missing_ev}. "
            f"ev_path={ev_path}"
        )

    if player_col not in key_cols:
        raise ValueError(
            f"player_col={player_col} is not in key_cols={key_cols}. "
            "Check --experiment and --player_role."
        )

    test_stats = build_test_stats(
        scoring_test_df=test_df,
        experiment=args.experiment,
        feature_type=args.feature_type,
        phase=args.phase,
    )

    merged = ev_df.merge(test_stats, on=key_cols, how="left")

    # 篩特定選手
    merged_player = merged[merged[player_col].astype(int) == int(args.player_id)].reset_index(drop=True)
    merged_player = add_shot_bin(merged_player)

    summary = summarize_by_bin(merged_player, min_n_test=args.min_n_test)

    # 額外做 player coverage，幫你知道這位選手 train/test row 是否夠
    coverage_df = build_player_coverage(
        train_df=train_df,
        test_df=test_df,
        phase=args.phase,
        player_col=player_col,
    )
    this_player_coverage = coverage_df[coverage_df[player_col].astype(int) == int(args.player_id)].copy()

    out_dir = artifact_dir / "ev" / args.phase / "player_seen_lowshot"
    
    ensure_dir(out_dir)

    merged_path = out_dir / f"{args.player_id}_{args.phase}_{args.feature_type}_player_seen_lowshot_merged.csv"
    summary_path = out_dir / f"{args.player_id}_{args.phase}_{args.feature_type}_player_seen_lowshot_summary.csv"
    coverage_path = out_dir / f"{args.player_id}_{args.phase}_{args.feature_type}_player_coverage.csv"
    meta_path = out_dir / f"{args.player_id}_{args.phase}_{args.feature_type}_player_seen_lowshot_metadata.json"

    merged_player.to_csv(merged_path, index=False)
    summary.to_csv(summary_path, index=False)
    coverage_df.to_csv(coverage_path, index=False)

    meta = {
        "experiment": args.experiment,
        "phase": args.phase,
        "feature_type": args.feature_type,
        "candidate_mode": args.candidate_mode,
        "player_id": int(args.player_id),
        "player_role": args.player_role,
        "player_col": player_col,
        "ev_path": str(ev_path),
        "train_path": str(train_path),
        "test_path": str(test_path),
        "key_cols": key_cols,
        "min_n_test": int(args.min_n_test),
        "shot_bins": {
            "low_1_4": "1 <= n_train <= 4",
            "mid_5_19": "5 <= n_train <= 19",
            "high_20_plus": "n_train >= 20",
        },
        "n_ev_rows_raw": int(len(ev_df)),
        "n_merged_rows_raw": int(len(merged)),
        "n_player_rows_raw": int(len(merged_player)),
        "n_player_rows_with_test": int(merged_player["test_winrate"].notna().sum()),
        "player_coverage": (
            this_player_coverage.to_dict(orient="records")[0]
            if not this_player_coverage.empty
            else None
        ),
    }
    save_json(meta, meta_path)

    print("=== Player Seen Low-shot Evaluation ===")
    print(f"experiment    : {args.experiment}")
    print(f"phase         : {args.phase}")
    print(f"feature_type  : {args.feature_type}")
    print(f"candidate_mode: {args.candidate_mode}")
    print(f"player_col    : {player_col}")
    print(f"player_id     : {args.player_id}")
    print(f"ev_path       : {ev_path}")
    print(f"min_n_test    : {args.min_n_test}")
    print()
    print("--- player coverage ---")
    if this_player_coverage.empty:
        print("No row-level coverage found for this player in train/test.")
    else:
        print(this_player_coverage.to_string(index=False))
    print()
    print("--- summary ---")
    if summary.empty:
        print("No evaluable strategies after filtering. Try --min_n_test 1 or choose another player.")
    else:
        print(summary.to_string(index=False))
    print()
    print(f"saved merged   -> {merged_path}")
    print(f"saved summary  -> {summary_path}")
    print(f"saved coverage -> {coverage_path}")
    print(f"saved metadata -> {meta_path}")


if __name__ == "__main__":
    main()