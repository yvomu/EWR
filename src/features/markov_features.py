from __future__ import annotations

import pandas as pd


def finalize_markov_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """
    給 Markov 用的最後整理：
    - 類別欄位轉 int
    """
    if pairs.empty:
        return pairs.copy()

    out = pairs.copy()

    int_cols = [
        "spinId",
        "pointId",
        "strengthId",
        "handId",
        "next_player",
        "strickNumber",
        "br_bucket",
    ]
    for col in int_cols:
        if col in out.columns:
            out[col] = out[col].fillna(-1).astype(int)

    if "phase" in out.columns:
        out["phase"] = out["phase"].astype(str)

    return out.reset_index(drop=True)


def get_markov_backoff_bys(
    phase: str,
    experiment: str = "global",
) -> list[tuple[str, ...]]:
    """
    依 experiment 決定 Markov backoff 層級：

    - global / self_player：
        next_player 使用 role_vs_a 編碼，保留在 backoff key 中。

    - opponent：
        next_player = B 的真實 playerID，保留在 backoff key 中。
    """
    if phase not in {"front3", "receive", "late"}:
        raise ValueError(f"Unsupported phase: {phase}")

    if experiment in {"global", "self_player", "opponent"}:
        return [
            ("next_player", "spinId", "pointId", "strengthId", "handId"),
            ("next_player", "spinId", "pointId", "strengthId"),
            ("next_player", "spinId", "pointId"),
            ("next_player", "spinId"),
            ("next_player",),
            tuple(),
        ]

    raise ValueError(f"Unsupported experiment: {experiment}")
