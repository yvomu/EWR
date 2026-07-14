from __future__ import annotations
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import argparse
import json
import pickle
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd

from pb_given_a import (
    DEFAULT_CONTEXT_COLS,
    estimate_p_b_given_a,
    p_b_given_a_to_frame,
)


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


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_pickle(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    with open(path, "rb") as f:
        return pickle.load(f)


def load_joblib(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    return joblib.load(path)


def _safe_int(v, default: int = -1) -> int:
    try:
        if pd.isna(v):
            return default
        return int(v)
    except Exception:
        return default


def phase_to_id(phase: PhaseType) -> int:
    _map = {"front3": 0, "late": 1, "receive": 2}
    return _map.get(phase, 0)


def get_phase_markov_paths(artifact_dir: Path, phase: PhaseType) -> tuple[Path, Path]:
    model_path = artifact_dir / "models" / "markov" / phase / "model.pkl"
    train_pairs_path = artifact_dir / "prepared" / f"markov_{phase}_train.pkl"
    return model_path, train_pairs_path


def get_label_col(df: pd.DataFrame) -> str:
    for col in LABEL_CANDIDATES:
        if col in df.columns:
            return col
    raise KeyError(f"Cannot find label column. Tried {LABEL_CANDIDATES}")


def filter_phase_df(df: pd.DataFrame, phase: PhaseType) -> pd.DataFrame:
    if "phase" in df.columns:
        return df[df["phase"] == phase].reset_index(drop=True)
    if "is_front3" in df.columns:
        flag = 1 if phase == "front3" else 0
        return df[df["is_front3"] == flag].reset_index(drop=True)
    return df.reset_index(drop=True)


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


def get_entity_col(experiment: ExperimentType) -> str | None:
    if experiment == "self_player":
        return "A1_playerId"
    if experiment == "opponent":
        return "B1_playerId"
    return None


def get_entity_group_cols(experiment: ExperimentType) -> list[str]:
    if experiment == "self_player":
        return ["A1_playerId"]
    if experiment == "opponent":
        return ["B1_playerId"]
    return []


def get_a_key_from_row(row: pd.Series, feature_type: FeatureType) -> tuple[int, ...]:
    key = [_safe_int(row["A1_actionId"])]
    if feature_type == "action_spin":
        key.append(_safe_int(row.get("A1_spinId", -1)))
    return tuple(key)


def build_target_strategies(phase_df: pd.DataFrame, feature_type: FeatureType) -> pd.DataFrame:
    return phase_df[get_strategy_cols(feature_type)].drop_duplicates().reset_index(drop=True)


def build_observed_entity_ac_strategies(
    phase_df: pd.DataFrame,
    feature_type: FeatureType,
    experiment: ExperimentType,
) -> pd.DataFrame:
    cols = get_entity_group_cols(experiment) + get_strategy_cols(feature_type)
    return phase_df[cols].drop_duplicates().reset_index(drop=True)


def build_full_c_entity_ac_strategies(
    phase_df: pd.DataFrame,
    feature_type: FeatureType,
    experiment: ExperimentType,
) -> pd.DataFrame:
    entity_cols = get_entity_group_cols(experiment)
    a_cols = get_a_cols(feature_type)
    c_cols = get_c_cols(feature_type)

    entity_a_df = phase_df[entity_cols + a_cols].drop_duplicates().reset_index(drop=True)
    c_df = phase_df[c_cols].drop_duplicates().reset_index(drop=True)

    entity_a_df["__key"] = 1
    c_df["__key"] = 1

    out = entity_a_df.merge(c_df, on="__key", how="inner").drop(columns=["__key"])
    return out.reset_index(drop=True)


def build_target_strategy_table(
    phase_df: pd.DataFrame,
    feature_type: FeatureType,
    experiment: ExperimentType,
    candidate_mode: str = "observed",
) -> pd.DataFrame:
    if candidate_mode == "observed":
        if get_entity_group_cols(experiment):
            return build_observed_entity_ac_strategies(phase_df, feature_type, experiment)
        return build_target_strategies(phase_df, feature_type)
    if candidate_mode == "full_c":
        return build_full_c_entity_ac_strategies(phase_df, feature_type, experiment)
    raise ValueError(f"Unsupported candidate_mode: {candidate_mode}")


def build_agg_train_stats(
    phase_df: pd.DataFrame,
    feature_type: FeatureType,
    experiment: ExperimentType = "global",
) -> pd.DataFrame:
    label_col = get_label_col(phase_df)
    entity_cols = get_entity_group_cols(experiment)
    a_cols = get_a_cols(feature_type)
    ac_cols = entity_cols + get_strategy_cols(feature_type)

    agg = (
        phase_df.groupby(ac_cols, as_index=False)
        .agg(
            count=(label_col, "count"),
            train_winrate=(label_col, "mean"),
        )
    )
    usage_group_cols = entity_cols + a_cols
    agg["usage_rate"] = agg.groupby(usage_group_cols)["count"].transform(
        lambda x: x / x.sum() if x.sum() > 0 else 0.0
    )
    return agg


def load_scoring_model(artifact_dir: Path, model_name: str = "xgb") -> dict:
    """載入 XGB scoring model。"""
    model_path = artifact_dir / "models" / "xgb" / "unified" / "model.pkl"
    metadata_path = artifact_dir / "models" / "xgb" / "unified" / "metadata.json"
    if not model_path.exists():
        raise FileNotFoundError(f"XGB model not found: {model_path}")
    metadata = load_json(metadata_path) if metadata_path.exists() else {}
    return {
        "name": "xgb",
        "model": load_joblib(model_path),
        "metadata": metadata,
        "feature_cols": list(metadata.get("feature_cols", [])),
    }


def load_scoring_models(artifact_dir: Path) -> dict[str, dict]:
    """載入 XGB scoring model（保留同名介面供舊程式呼叫）。"""
    xgb_model_path = artifact_dir / "models" / "xgb" / "unified" / "model.pkl"
    if not xgb_model_path.exists():
        raise FileNotFoundError("No scoring model found under models/xgb.")
    return {"xgb": load_scoring_model(artifact_dir)}


def _next_player_from_scoring_row(scoring_row: pd.Series, experiment: ExperimentType) -> int:
    """
    - global / self_player：next_player = role_vs_a（0=same player, 1=opponent）。
    - opponent：next_player = B 的真實 playerID。
    """
    if experiment in {"global", "self_player"}:
        a_player = _safe_int(scoring_row.get("A1_playerId", -1))
        b_player = _safe_int(scoring_row.get("B1_playerId", -1))
        return 0 if a_player == b_player and a_player != -1 else 1

    b_player = _safe_int(scoring_row.get("B1_playerId", -1))
    return b_player


def build_markov_context_from_scoring_row(
    scoring_row: pd.Series,
    phase: PhaseType,
    experiment: ExperimentType,
) -> pd.Series:
    """
    建立 Markov proba_row 所需的 context row 。

    global / self_player:
        next_player = role_vs_a（0=same player, 1=opponent）。
    opponent:
        next_player = B 的真實 playerID。
    """
    next_player = _next_player_from_scoring_row(scoring_row, experiment)

    row = {
        "next_player": next_player,
        "spinId": _safe_int(scoring_row.get("A1_spinId", scoring_row.get("spinId", -1))),
        "pointId": _safe_int(scoring_row.get("A1_pointId", scoring_row.get("pointId", -1))),
        "strengthId": _safe_int(scoring_row.get("A1_strengthId", scoring_row.get("strengthId", -1))),
        "handId": _safe_int(scoring_row.get("A1_handId", scoring_row.get("handId", -1))),
    }
    return pd.Series(row)


def predict_p_b_for_scoring_row(
    markov_model,
    scoring_row: pd.Series,
    phase: PhaseType,
    feature_type: FeatureType,
    experiment: ExperimentType,
) -> np.ndarray:
    # A in the paper is strategy only: (A_action, A_spin). Since Markov predicts B action,
    # the history fed into the transition model only needs the current A action.
    hist = (_safe_int(scoring_row.get("A1_actionId", -1)),)
    context_row = build_markov_context_from_scoring_row(scoring_row, phase, experiment)
    prob = np.asarray(markov_model.proba_row(hist, context_row), dtype=float)
    s = float(prob.sum())
    return prob / s if s > 0 else prob


def _prepare_prediction_frame(
    row: pd.Series,
    b_state: int,
    c_action: int,
    c_spin: int | None,
    phase: PhaseType,
    feature_cols: list[str],
    extra_cols: list[str] | None = None,
) -> pd.DataFrame:
    data = row.to_dict()
    data["B1_actionId"] = int(b_state)
    data["C_actionId"] = int(c_action)
    if c_spin is not None:
        data["C_spinId"] = int(c_spin)

    data["phase"] = phase
    data["phase_id"] = phase_to_id(phase)
    if "is_front3" in feature_cols or (extra_cols and "is_front3" in extra_cols):
        data["is_front3"] = 1 if phase == "front3" else 0

    need_cols = list(feature_cols)
    if extra_cols:
        need_cols.extend(extra_cols)
    for col in need_cols:
        if col not in data:
            data[col] = -1

    return pd.DataFrame([{col: data[col] for col in need_cols}])


def _prepare_xgb_predict_dtypes(
    X: pd.DataFrame,
    feature_cols: list[str],
) -> pd.DataFrame:
    X = X[feature_cols].copy()
    for col in ["A1_playerId", "B1_playerId"]:
        if col in X.columns:
            X[col] = X[col].astype("category")
    return X

def predict_scoring_prob(
    bundle: dict,
    row: pd.Series,
    b_state: int,
    c_action: int,
    c_spin: int | None,
    phase: PhaseType,
) -> float:
    if bundle["name"] == "xgb":
        feature_cols = bundle["feature_cols"]
        if not feature_cols:
            raise KeyError("XGB metadata missing feature_cols.")
        X = _prepare_prediction_frame(
            row=row,
            b_state=b_state,
            c_action=c_action,
            c_spin=c_spin,
            phase=phase,
            feature_cols=feature_cols,
        )
        X = _prepare_xgb_predict_dtypes(X, feature_cols)
        prob = bundle["model"].predict_proba(X)[:, 1]
        return float(np.clip(prob[0], 1e-6, 1 - 1e-6))

    raise ValueError(f"Unsupported scoring model: {bundle['name']}")


def compute_ev_table(
    markov_model,
    scoring_bundle: dict,
    scoring_train_df: pd.DataFrame,
    phase: PhaseType,
    feature_type: FeatureType,
    experiment: ExperimentType = "global",
    candidate_mode: str = "observed",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    EV(A,C) = E_{A_context|A}[ sum_B P(B|A,A_context) * P(win|A,A_context,B,C) ]

    同時輸出 conditional_response_table：

        P(win | A, B, C)

    注意：
    - EV 是把所有 B 用 P(B|A) 加權後的策略期望值。
    - conditional_response_table 是指定某個 B 之後，XGB 預測的勝率。
    """
    phase_df = filter_phase_df(scoring_train_df, phase)
    if phase_df.empty:
        raise ValueError(f"No rows found in scoring_train_df for phase={phase}")

    entity_cols = get_entity_group_cols(experiment)
    target_strategies = build_target_strategy_table(
        phase_df=phase_df,
        feature_type=feature_type,
        experiment=experiment,
        candidate_mode=candidate_mode,
    )

    y_states = list(markov_model.y_states)
    a_cols = get_a_cols(feature_type)
    group_cols = entity_cols + a_cols
    grouped_by_entity_a = phase_df.groupby(group_cols, dropna=False)

    records: list[dict] = []
    conditional_records: list[dict] = []

    for i, (_, strat_row) in enumerate(target_strategies.iterrows(), 1):
        if i % 1 == 0:
            print(f"[progress] strategy {i}/{len(target_strategies)}")

        full_group_key = tuple(_safe_int(strat_row[col]) for col in group_cols)

        try:
            a_context_rows = grouped_by_entity_a.get_group(full_group_key)
        except KeyError:
            continue

        c_action = _safe_int(strat_row["C_actionId"])
        c_spin = _safe_int(strat_row["C_spinId"]) if feature_type == "action_spin" else None

        # 累加 EV(A, A_context, C)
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

            # EV(A, A_context, C) = sum_B P(B|A, A_context) * P(win|A, A_context, B, C)
            context_ev = 0.0

            for j, b_state in enumerate(y_states):
                p_bj = float(p_b[j])
                if p_bj == 0.0:
                    continue

                # 這個就是 XGB 生出的：
                # P(win | A_context, B, C)
                p_win = predict_scoring_prob(
                    bundle=scoring_bundle,
                    row=ctx_row,
                    b_state=int(b_state),
                    c_action=c_action,
                    c_spin=c_spin,
                    phase=phase,
                )

                context_ev += p_bj * p_win

                # 先存逐 context 的 conditional response，
                # 等下面再 groupby 成網頁好讀的表。
                cond_rec = {
                    "phase": phase,
                    "A1_actionId": _safe_int(strat_row["A1_actionId"]),
                    "B1_actionId": int(b_state),
                    "C_actionId": c_action,
                    "p_b_given_a_context": float(p_bj),
                    "p_win_given_abc": float(p_win),
                }

                for col in entity_cols:
                    cond_rec[col] = _safe_int(strat_row[col])

                if feature_type == "action_spin":
                    cond_rec["A1_spinId"] = _safe_int(strat_row["A1_spinId"])
                    cond_rec["C_spinId"] = c_spin

                conditional_records.append(cond_rec)

            ev_sum += context_ev
            n_context += 1

        if n_context == 0:
            continue

        rec = {
            "phase": phase,
            "A1_actionId": _safe_int(strat_row["A1_actionId"]),
            "C_actionId": c_action,
            "n_context": int(n_context),
            "EV": float(ev_sum / n_context),
        }

        for col in entity_cols:
            rec[col] = _safe_int(strat_row[col])

        if feature_type == "action_spin":
            rec["A1_spinId"] = _safe_int(strat_row["A1_spinId"])
            rec["C_spinId"] = c_spin

        records.append(rec)

    ev_df = pd.DataFrame(records)

    if ev_df.empty:
        return ev_df, pd.DataFrame()

    # merge train 統計資料
    agg_stats = build_agg_train_stats(
        phase_df,
        feature_type,
        experiment=experiment,
    )

    ev_df = ev_df.merge(
        agg_stats,
        on=get_entity_group_cols(experiment) + get_strategy_cols(feature_type),
        how="left",
    )

    preferred_order = [
        "A1_playerId",
        "B1_playerId",
        "A1_actionId",
        "A1_spinId",
        "C_actionId",
        "C_spinId",
    ]
    sort_cols = [col for col in preferred_order if col in ev_df.columns]

    for col in ["count", "n_context"]:
        if col in ev_df.columns:
            sort_cols.append(col)

    ascending = [True] * len(sort_cols)
    if "count" in sort_cols:
        ascending[sort_cols.index("count")] = False
    if "n_context" in sort_cols:
        ascending[sort_cols.index("n_context")] = False

    ev_df = ev_df.sort_values(
        sort_cols,
        ascending=ascending,
    ).reset_index(drop=True)

    # ------------------------------------------------------------
    # Build conditional_response_table
    # ------------------------------------------------------------
    conditional_df = pd.DataFrame(conditional_records)

    if not conditional_df.empty:
        cond_group_cols = (
            get_entity_group_cols(experiment)
            + get_strategy_cols(feature_type)
            + ["B1_actionId", "phase"]
        )

        conditional_df = (
            conditional_df
            .groupby(cond_group_cols, as_index=False)
            .agg(
                n_context=("p_win_given_abc", "count"),
                p_b_given_a_context_mean=("p_b_given_a_context", "mean"),
                p_b_given_a_context_std=("p_b_given_a_context", "std"),
                p_win_given_abc_mean=("p_win_given_abc", "mean"),
                p_win_given_abc_std=("p_win_given_abc", "std"),
                p_win_given_abc_min=("p_win_given_abc", "min"),
                p_win_given_abc_max=("p_win_given_abc", "max"),
            )
        )

        for col in [
            "p_b_given_a_context_std",
            "p_win_given_abc_std",
        ]:
            conditional_df[col] = conditional_df[col].fillna(0.0)

        cond_sort_cols = [
            col for col in preferred_order if col in conditional_df.columns
        ]
        cond_sort_cols += ["B1_actionId"]

        conditional_df = conditional_df.sort_values(
            cond_sort_cols,
            ascending=True,
        ).reset_index(drop=True)

        # conditional response 是 dashboard 的主資料來源；把同一次計算得到的
        # 正式 EV(A, C) 與 train 使用次數帶進每個 B row。count 和 n_context
        # 定義不同：前者是實際觀察到的 A-C 次數，後者是模型聚合的 context 數。
        ev_join_cols = get_entity_group_cols(experiment) + get_strategy_cols(feature_type)
        conditional_df = conditional_df.merge(
            ev_df[ev_join_cols + ["EV", "count"]],
            on=ev_join_cols,
            how="left",
            validate="many_to_one",
        )

    return ev_df, conditional_df


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compute EV(A,C)=E_{A_context|A}[sum_B P(B|A,A_context)P(win|A,A_context,B,C)] "
            "with XGB scoring only."
        )
    )
    parser.add_argument("--artifacts_dir", required=True, help="Experiment artifact dir")
    parser.add_argument(
        "--experiment",
        required=True,
        choices=["global", "self_player", "opponent"],
    )
    parser.add_argument("--phase", required=True, choices=["front3", "receive", "late"])
    parser.add_argument(
        "--feature_type",
        default="action_spin",
        choices=["action", "action_spin"],
    )
    parser.add_argument(
        "--candidate_mode",
        default="observed",
        choices=["observed", "full_c"],
        help=(
            "observed: 只算 train 中實際出現過的 entity+A+C；"
            "full_c: 對每個 observed entity+A，搭配 phase 內所有 observed C 候選。"
        ),
    )
    args = parser.parse_args()

    artifact_dir = Path(args.artifacts_dir)
    phase: PhaseType = args.phase
    feature_type: FeatureType = args.feature_type
    experiment: ExperimentType = args.experiment
    candidate_mode: str = args.candidate_mode

    print("=== Compute EV ===")
    print(f"artifacts_dir : {artifact_dir}")
    print(f"experiment    : {experiment}")
    print(f"phase         : {phase}")
    print(f"feature_type  : {feature_type}")
    print(f"candidate_mode: {candidate_mode}")

    markov_model_path, train_pairs_path = get_phase_markov_paths(artifact_dir, phase)
    markov_payload = load_pickle(markov_model_path)
    markov_model = markov_payload["model"]
    train_pairs = load_joblib(train_pairs_path)

    scoring_train_df = load_joblib(artifact_dir / "prepared" / "scoring_train.pkl")
    scoring_bundle = load_scoring_model(artifact_dir)
    print("estimate_p_b_given_a...")
    p_b_given_a = estimate_p_b_given_a(
        markov_model=markov_model,
        train_pairs=train_pairs,
        feature_type=feature_type,
        context_cols=DEFAULT_CONTEXT_COLS,
    )
    print("p_b_given_a_to_frame...")
    pb_df = p_b_given_a_to_frame(
        p_b_given_a=p_b_given_a,
        y_states=list(markov_model.y_states),
        feature_type=feature_type,
    )
    pb_df["phase"] = phase
    print("compute_ev_table...")
    ev_df, conditional_df = compute_ev_table(
        markov_model=markov_model,
        scoring_bundle=scoring_bundle,
        scoring_train_df=scoring_train_df,
        phase=phase,
        feature_type=feature_type,
        experiment=experiment,
        candidate_mode=candidate_mode,
    )

    out_dir = artifact_dir / "ev" / phase
    ensure_dir(out_dir)

    ev_path = out_dir / f"ev_table_{feature_type}_{candidate_mode}.csv"
    pb_path = out_dir / f"p_b_given_a_{feature_type}.csv"
    conditional_path = out_dir / f"conditional_response_table_{feature_type}_{candidate_mode}.csv"
    meta_path = out_dir / f"metadata_{feature_type}.json"

    ev_df.to_csv(ev_path, index=False)
    pb_df.to_csv(pb_path, index=False)
    conditional_df.to_csv(conditional_path, index=False)

    save_json(
        {
            "experiment": experiment,
            "phase": phase,
            "feature_type": feature_type,
            "next_player_rule": {
                "global": "role_vs_a",
                "self_player": "role_vs_a",
                "opponent": "B1_playerId",
            },
            "ev_definition": "EV(A,C)=E_{A_context|A}[sum_B P(B|A,A_context) P(win|A,A_context,B,C)]",
            "output_level": "entity_strategy" if get_entity_group_cols(experiment) else "strategy only",
            "entity_columns": get_entity_group_cols(experiment),
            "strategy_columns": get_strategy_cols(feature_type),
            "candidate_mode": candidate_mode,
            "context_columns_for_markov": DEFAULT_CONTEXT_COLS,
            "pb_export_level": "aggregated over A_context",
            "markov_model_path": str(markov_model_path),
            "scoring_model_feature_cols": scoring_bundle.get("feature_cols", []),
            "scoring_model_group_cols": scoring_bundle.get("group_cols", []),
            "n_ev_rows": int(len(ev_df)),
            "n_pb_rows": int(len(pb_df)),
            "ev_columns": list(ev_df.columns),
            "conditional_response_definition": "P(win|A,B,C)=E_{A_context|A}[P(win|A,A_context,B,C)]",
            "conditional_response_table": str(conditional_path),
            "conditional_response_columns": list(conditional_df.columns),
            "n_conditional_rows": int(len(conditional_df)),
        },
        meta_path,
    )

    print(f"saved EV table           -> {ev_path}")
    print(f"saved P(B|A) aggregated  -> {pb_path}")
    print(f"saved metadata           -> {meta_path}")
    print(f"EV rows                  -> {len(ev_df)}")
    print(f"saved EV table              -> {ev_path}")
    print(f"saved P(B|A) aggregated     -> {pb_path}")
    print(f"saved conditional response  -> {conditional_path}")
    print(f"saved metadata              -> {meta_path}")
    print(f"EV rows                     -> {len(ev_df)}")
    print(f"conditional rows            -> {len(conditional_df)}")

if __name__ == "__main__":
    print("Running compute_ev.py...")
    main()
