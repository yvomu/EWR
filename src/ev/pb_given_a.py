from __future__ import annotations

from typing import Iterable, Literal

import numpy as np
import pandas as pd


FeatureType = Literal["action", "action_spin"]
PhaseType = Literal["front3", "receive", "late"]
ExperimentType = Literal["global", "self_player", "opponent"]


DEFAULT_CONTEXT_COLS = ["next_player", "spinId", "pointId", "strengthId", "handId"]


def _safe_int(v, default: int = -1) -> int:
    try:
        if pd.isna(v):
            return default
        return int(v)
    except Exception:
        return default


def get_a_key_from_pair_row(
    row: pd.Series,
    feature_type: FeatureType = "action_spin",
) -> tuple[int, ...]:
    """
    A 只保留策略本身：
      - action      -> (A_action,)
      - action_spin -> (A_action, A_spin)
    """
    hist = tuple(row.get("hist", ()))
    if len(hist) == 0:
        raise ValueError("Empty hist encountered when building P(B|A, A_context).")

    a_action = _safe_int(hist[-1])
    if feature_type == "action":
        return (a_action,)

    a_spin = _safe_int(row.get("spinId", -1))
    return (a_action, a_spin)


def get_context_key_from_row(
    row: pd.Series,
    context_cols: Iterable[str] | None = None,
) -> tuple[int, ...]:
    cols = list(context_cols) if context_cols is not None else list(DEFAULT_CONTEXT_COLS)
    return tuple(_safe_int(row.get(col, -1)) for col in cols)


def build_markov_context_from_scoring_row(
    scoring_row: pd.Series,
    phase: PhaseType,
    experiment: ExperimentType = "global",
) -> pd.Series:
    """
    把 scoring row 轉成 Markov `proba_row` 需要的 context row。

    next_player 規則：
    - global / self_player：使用 role_vs_a 編碼（0=same player, 1=opponent）
    - opponent             ：next_player = B1_playerId（真實 playerID）
    """
    if experiment == "opponent":
        next_player = _safe_int(scoring_row.get("B1_playerId", -1))
    else:
        a_player = _safe_int(scoring_row.get("A1_playerId", -1))
        b_player = _safe_int(scoring_row.get("B1_playerId", -1))
        next_player = 0 if a_player == b_player and a_player != -1 else 1

    row = {
        "next_player": next_player,
        "spinId": _safe_int(scoring_row.get("A1_spinId", scoring_row.get("spinId", -1))),
        "pointId": _safe_int(scoring_row.get("A1_pointId", scoring_row.get("pointId", -1))),
        "strengthId": _safe_int(scoring_row.get("A1_strengthId", scoring_row.get("strengthId", -1))),
        "handId": _safe_int(scoring_row.get("A1_handId", scoring_row.get("handId", -1))),
    }
    return pd.Series(row)


def predict_p_b_given_a_context_for_scoring_row(
    markov_model,
    scoring_row: pd.Series,
    phase: PhaseType,
    feature_type: FeatureType = "action_spin",
    experiment: ExperimentType = "global",
) -> np.ndarray:
    """
    直接計算單一 scoring row 的：P(B | A, A_context)
    """
    a_action = _safe_int(scoring_row.get("A1_actionId", -1))
    hist = (a_action,)

    context_row = build_markov_context_from_scoring_row(
        scoring_row=scoring_row,
        phase=phase,
        experiment=experiment,
    )
    prob = np.asarray(markov_model.proba_row(hist, context_row), dtype=float)
    s = float(prob.sum())
    return prob / s if s > 0 else prob


def estimate_p_b_given_a_context(
    markov_model,
    train_pairs: pd.DataFrame,
    feature_type: FeatureType = "action_spin",
    context_cols: Iterable[str] | None = None,
) -> dict[tuple[tuple[int, ...], tuple[int, ...]], np.ndarray]:
    """
    估計 P(B | A, A_context)

    回傳 dict:
      key   = (a_key, ctx_key)
      value = np.ndarray，對應 markov_model.y_states 的機率分布
    """
    if train_pairs.empty:
        raise ValueError("train_pairs is empty.")

    ctx_cols = list(context_cols) if context_cols is not None else list(DEFAULT_CONTEXT_COLS)
    sum_probs: dict[tuple[tuple[int, ...], tuple[int, ...]], np.ndarray] = {}
    counts: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}

    for _, row in train_pairs.iterrows():
        hist = tuple(row.get("hist", ()))
        if len(hist) == 0:
            continue

        a_key = get_a_key_from_pair_row(row, feature_type=feature_type)
        ctx_key = get_context_key_from_row(row, context_cols=ctx_cols)
        key = (a_key, ctx_key)

        probs_b = np.asarray(markov_model.proba_row(hist, row), dtype=float)
        if key not in sum_probs:
            sum_probs[key] = np.zeros(len(probs_b), dtype=float)
            counts[key] = 0

        sum_probs[key] += probs_b
        counts[key] += 1

    out: dict[tuple[tuple[int, ...], tuple[int, ...]], np.ndarray] = {}
    for key, vec in sum_probs.items():
        out[key] = vec / max(counts[key], 1)
    return out


def estimate_p_b_given_a(
    markov_model,
    train_pairs: pd.DataFrame,
    feature_type: FeatureType = "action_spin",
    context_cols: Iterable[str] | None = None,
) -> dict[tuple[int, ...], np.ndarray]:
    """
    聚合版 P(B | A)

    作法：先對每一列算 P(B | A, A_context)，再用 train_pairs 中 A_context 的出現次數
    對同一個 A 做 empirical average。
    """
    if train_pairs.empty:
        raise ValueError("train_pairs is empty.")

    ctx_cols = list(context_cols) if context_cols is not None else list(DEFAULT_CONTEXT_COLS)
    sum_probs: dict[tuple[int, ...], np.ndarray] = {}
    counts: dict[tuple[int, ...], int] = {}

    for _, row in train_pairs.iterrows():
        hist = tuple(row.get("hist", ()))
        if len(hist) == 0:
            continue

        a_key = get_a_key_from_pair_row(row, feature_type=feature_type)
        _ = get_context_key_from_row(row, context_cols=ctx_cols)
        probs_b = np.asarray(markov_model.proba_row(hist, row), dtype=float)

        if a_key not in sum_probs:
            sum_probs[a_key] = np.zeros(len(probs_b), dtype=float)
            counts[a_key] = 0

        sum_probs[a_key] += probs_b
        counts[a_key] += 1

    out: dict[tuple[int, ...], np.ndarray] = {}
    for a_key, vec in sum_probs.items():
        out[a_key] = vec / max(counts[a_key], 1)
    return out


def p_b_given_a_context_to_frame(
    p_b_given_a_context: dict[tuple[tuple[int, ...], tuple[int, ...]], np.ndarray],
    y_states: list[int],
    feature_type: FeatureType = "action_spin",
    context_cols: Iterable[str] | None = None,
) -> pd.DataFrame:
    cols = list(context_cols) if context_cols is not None else list(DEFAULT_CONTEXT_COLS)
    rows: list[dict] = []

    for (a_key, ctx_key), probs in p_b_given_a_context.items():
        base: dict[str, int] = {}
        parts = list(a_key)
        base["A1_actionId"] = _safe_int(parts.pop(0))
        if feature_type == "action_spin":
            base["A1_spinId"] = _safe_int(parts.pop(0))

        for col, val in zip(cols, ctx_key):
            base[col] = _safe_int(val)

        for j, b_state in enumerate(y_states):
            rec = base.copy()
            rec["B1_actionId"] = _safe_int(b_state)
            rec["prob"] = float(probs[j])
            rows.append(rec)

    return pd.DataFrame(rows).reset_index(drop=True)


def p_b_given_a_to_frame(
    p_b_given_a: dict[tuple[int, ...], np.ndarray],
    y_states: list[int],
    feature_type: FeatureType = "action_spin",
) -> pd.DataFrame:
    """
    聚合版輸出：csv 只保留 A 與 B，不保留 context。
    """
    rows: list[dict] = []

    for a_key, probs in p_b_given_a.items():
        parts = list(a_key)
        base = {"A1_actionId": _safe_int(parts.pop(0))}
        if feature_type == "action_spin":
            base["A1_spinId"] = _safe_int(parts.pop(0))

        for j, b_state in enumerate(y_states):
            rec = base.copy()
            rec["B1_actionId"] = _safe_int(b_state)
            rec["prob"] = float(probs[j])
            rows.append(rec)

    return pd.DataFrame(rows).reset_index(drop=True)
