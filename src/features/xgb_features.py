from __future__ import annotations

from typing import Literal
import pandas as pd


ExperimentType = Literal["global", "self_player", "opponent"]

XGB_LABEL_COL = "y_win"
XGB_META_COLS = ["game_id", "numberGame", "rally_id", "phase"]

# 所有版本都會用到的基礎欄位
_BASE_XGB_FEATURES = [
    "A1_actionId",
    "A1_spinId",
    "A1_pointId",
    "A1_handId",
    "A1_strengthId",
    "B1_actionId",
    "C_actionId",
    "C_spinId",
    "phase_id",
]


def get_xgb_feature_cols(experiment: ExperimentType) -> list[str]:
    """
    依 experiment 回傳 XGB 使用欄位。

    global:
        不放任何 playerId

    self_player:
        放 A1_playerId

    opponent:
        放 B1_playerId
        （若你的定義之後想改成 C_playerId，也可以在這裡統一改）

    """
    base_features = list(_BASE_XGB_FEATURES)
    #if feature_set == "action":
    #    base_features = [c for c in base_features if "spinId" not in c]

    if experiment == "global":
        return base_features

    if experiment == "self_player":
        return base_features[:5] + ["A1_playerId"] + base_features[5:]

    if experiment == "opponent":
        return base_features[:5] + ["B1_playerId"] + base_features[5:]

    raise ValueError(f"Unsupported experiment: {experiment}")


def finalize_xgb_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    統一整理 XGB dataset：
    - 將常見數值欄位轉成 int
    - 保留 playerId 欄位，供不同 experiment 選擇是否使用
    """
    if df.empty:
        return df.copy()

    out = df.copy()

    int_cols = [
        "A1_actionId", "A1_spinId", "A1_pointId", "A1_handId", "A1_strengthId",
        "B1_actionId",
        "C_actionId", "C_spinId",
        "phase_id",
        "y_win",
        "game_id", "numberGame", "rally_id",
    ]

    for col in int_cols:
        if col in out.columns:
            out[col] = out[col].fillna(-1).astype(int)

    # Player IDs 可能是姓名（字串），不強制轉型
    player_cols = ["A1_playerId", "B1_playerId", "C_playerId"]
    for col in player_cols:
        if col in out.columns:
            out[col] = out[col].astype(int)

    if "phase" in out.columns:
        out["phase"] = out["phase"].astype(str)

    return out.reset_index(drop=True)


def validate_xgb_columns(df: pd.DataFrame, feature_cols: list[str]) -> None:
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise KeyError(f"XGB dataset missing columns: {missing}")