from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss, brier_score_loss

from  src.features.xgb_features import get_xgb_feature_cols, XGB_LABEL_COL


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def save_json(obj: dict, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_prepared_df(prepared_dir: Path, name: str) -> pd.DataFrame:
    path = prepared_dir / name
    if not path.exists():
        raise FileNotFoundError(f"Missing prepared dataframe: {path}")
    return joblib.load(path)


def safe_roc_auc(y_true, y_prob):
    try:
        if len(set(y_true)) < 2:
            return None
        return float(roc_auc_score(y_true, y_prob))
    except Exception:
        return None


def safe_logloss(y_true, y_prob):
    try:
        return float(log_loss(y_true, y_prob, labels=[0, 1]))
    except Exception:
        return None


def build_xgb_model(seed: int) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=seed,
        n_jobs=-1,
        enable_categorical=True,
    )


def prepare_xgb_features(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    X_df = df[feature_cols].copy()
    for col in ["A1_playerId", "B1_playerId"]:
        if col in X_df.columns:
            X_df[col] = X_df[col].astype("category")
    return X_df


def eval_binary_xgb(
    model: XGBClassifier,
    df: pd.DataFrame,
    feature_cols: list[str],
    label_col: str = XGB_LABEL_COL,
) -> dict:
    if df.empty:
        return {
            "n": 0,
            "auc": None,
            "acc": None,
            "logloss": None,
            "brier": None,
        }

    X = prepare_xgb_features(df, feature_cols)
    y = df[label_col].astype(int).to_numpy()

    prob = model.predict_proba(X)[:, 1]
    pred = (prob >= 0.5).astype(int)

    return {
        "n": int(len(df)),
        "auc": safe_roc_auc(y, prob),
        "acc": float(accuracy_score(y, pred)),
        "logloss": safe_logloss(y, prob),
        "brier": float(brier_score_loss(y, prob)),
    }


def main():
    parser = argparse.ArgumentParser(description="Train unified XGB model")
    parser.add_argument("--artifacts_dir", required=True, help="Experiment artifact dir, e.g. artifacts/self_player")
    parser.add_argument(
        "--experiment",
        required=True,
        choices=["global", "self_player", "opponent"],
    )
    #parser.add_argument("--feature_set", type=str, default="action_spin", choices=["action", "action_spin"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    artifact_dir = Path(args.artifacts_dir)
    prepared_dir = artifact_dir / "prepared"
    model_dir = artifact_dir / "models" / "xgb" / "unified"

    ensure_dir(model_dir)

    print("=== Train XGB Model ===")
    print(f"artifacts_dir : {artifact_dir}")
    print(f"prepared_dir  : {prepared_dir}")
    print(f"experiment    : {args.experiment}")
    #print(f"feature_set   : {args.feature_set}")
    print(f"seed          : {args.seed}")

    train_df = load_prepared_df(prepared_dir, "scoring_train.pkl")
    test_df = load_prepared_df(prepared_dir, "scoring_test.pkl")

    feature_cols = get_xgb_feature_cols(args.experiment)
    label_col = XGB_LABEL_COL

    required_cols = feature_cols + [label_col, "phase"]
    missing = [c for c in required_cols if c not in train_df.columns]
    if missing:
        raise KeyError(f"Missing required columns for XGB: {missing}")

    X_train = prepare_xgb_features(train_df, feature_cols)
    y_train = train_df[label_col].astype(int).to_numpy()

    model = build_xgb_model(seed=args.seed)
    model.fit(X_train, y_train)

    overall_metrics = eval_binary_xgb(
        model=model,
        df=test_df,
        feature_cols=feature_cols,
        label_col=label_col,
    )
    front3_metrics = eval_binary_xgb(
        model=model,
        df=test_df[test_df["phase"] == "front3"].reset_index(drop=True),
        feature_cols=feature_cols,
        label_col=label_col,
    )
    receive_metrics = eval_binary_xgb(
        model=model,
        df=test_df[test_df["phase"] == "receive"].reset_index(drop=True),
        feature_cols=feature_cols,
        label_col=label_col,
    )
    late_metrics = eval_binary_xgb(
        model=model,
        df=test_df[test_df["phase"] == "late"].reset_index(drop=True),
        feature_cols=feature_cols,
        label_col=label_col,
    )

    model_path = model_dir / "model.pkl"
    feature_cols_path = model_dir / "feature_cols.json"
    metadata_path = model_dir / "metadata.json"
    metrics_path = model_dir / "metrics.json"

    joblib.dump(model, model_path)
    save_json(feature_cols, feature_cols_path)

    save_json(
        {
            "model_type": "XGBClassifier",
            "experiment": args.experiment,
            #"feature_set": args.feature_set,
            "n_train": int(len(train_df)),
            "n_test": int(len(test_df)),
            "feature_cols": feature_cols,
            "label_col": label_col,
            "model_path": str(model_path),
            "hyperparams": {
                "n_estimators": 300,
                "max_depth": 5,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "objective": "binary:logistic",
                "eval_metric": "logloss",
                "seed": args.seed,
                "enable_categorical": True,
            },
        },
        metadata_path,
    )

    save_json(
        {
            "overall": overall_metrics,
            "front3": front3_metrics,
            "receive": receive_metrics,
            "late": late_metrics,
        },
        metrics_path,
    )

    print(f"saved model    -> {model_path}")
    print(f"saved features -> {feature_cols_path}")
    print(f"saved meta     -> {metadata_path}")
    print(f"saved metrics  -> {metrics_path}")
    print(f"overall        -> {overall_metrics}")
    print(f"front3         -> {front3_metrics}")
    print(f"receive        -> {receive_metrics}")
    print(f"late           -> {late_metrics}")


if __name__ == "__main__":
    main()