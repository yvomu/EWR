from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import joblib
import pandas as pd

from src.features.markov_features import get_markov_backoff_bys
from src.data.split import rally_train_test_split
from src.core.enums import PHASE_TO_ID
from src.data.io import load_raw_rallies

# 直接沿用你原本的模型類別
from interp_ngram_markov import InterpNGramConditional


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def save_json(obj: dict, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def build_markov_model(
    phase: str,
    y_states: list[int],
    experiment: str = "global",
) -> InterpNGramConditional:
    backoff_bys = get_markov_backoff_bys(phase, experiment=experiment)

    return InterpNGramConditional(
        y_states=y_states,
        n_hist=4,
        alpha=1.3,
        tau=30.0,
        gamma=0.7,
        hist_boost=0.5,
        ctx_decay=0.7,
        backoff_bys=backoff_bys,
        use_br_bucket=False,
    )


def evaluate_markov(model: InterpNGramConditional, test_df: pd.DataFrame, topk: int = 3) -> dict:
    if test_df.empty:
        return {
            "n_test": 0,
            "top1_acc": None,
            f"top{topk}_acc": None,
            "table_size_nonzero": model.table_size(nonzero_only=True),
        }

    metrics = model.evaluate(test_df, topk=topk)
    return {
        "n_test": int(len(test_df)),
        "top1_acc": float(metrics["top1_acc"]),
        f"top{topk}_acc": float(metrics[f"top{topk}_acc"]),
        "table_size_nonzero": int(model.table_size(nonzero_only=True)),
    }


def load_prepared_df(prepared_dir: Path, phase: str, split: str) -> pd.DataFrame:
    path = prepared_dir / f"markov_{phase}_{split}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Missing prepared dataframe: {path}")
    return joblib.load(path)


def main():
    parser = argparse.ArgumentParser(description="Train phase-specific Markov models")
    parser.add_argument("--artifacts_dir", required=True, help="Experiment artifact dir, e.g. artifacts/self_player")
    parser.add_argument(
        "--experiment",
        required=True,
        choices=["global", "self_player", "opponent"],
        help="Ablation mode: determines whether next_player is included in Markov context.",
    )
    parser.add_argument("--topk", type=int, default=3)
    args = parser.parse_args()

    artifact_dir = Path(args.artifacts_dir)
    experiment: str = args.experiment
    prepared_dir = artifact_dir / "prepared"
    model_root = artifact_dir / "models" / "markov"

    ensure_dir(model_root)

    print("=== Train Markov Models ===")
    print(f"artifacts_dir : {artifact_dir}")
    print(f"experiment    : {experiment}")
    print(f"prepared_dir  : {prepared_dir}")

    for phase in ["front3", "receive", "late"]:
        print(f"\n--- phase={phase} ---")

        train_df = load_prepared_df(prepared_dir, phase, "train")

        if train_df.empty:
            raise ValueError(f"Train dataframe is empty for phase={phase}")

        y_states = sorted(set(train_df["next_type"]))
        model = build_markov_model(phase=phase, y_states=y_states, experiment=experiment)
        model.fit_from_pairs(train_df)

        phase_dir = model_root / phase
        ensure_dir(phase_dir)

        model_path = phase_dir / "model.pkl"
        metadata_path = phase_dir / "metadata.json"

        payload = {
            "model": model,
            "phase": phase,
            "y_states": y_states,
            "n_train": int(len(train_df)),
            "backoff_bys": get_markov_backoff_bys(phase, experiment=experiment),
            "hyperparams": {
                "n_hist": model.n_hist,
                "alpha": model.alpha,
                "tau": model.tau,
                "gamma": model.gamma,
                "hist_boost": model.hist_boost,
                "ctx_decay": model.ctx_decay,
                "use_br_bucket": model.use_br_bucket,
            },
        }

        with open(model_path, "wb") as f:
            pickle.dump(payload, f)

        save_json(
            {
                "model_type": "InterpNGramConditional",
                "phase": phase,
                "phase_id": PHASE_TO_ID[phase],
                "n_train": int(len(train_df)),
                "y_states": y_states,
                "experiment": experiment,
                "backoff_bys": get_markov_backoff_bys(phase, experiment=experiment),
            },
            metadata_path,
        )

        print(f"saved model   -> {model_path}")
        print(f"saved meta    -> {metadata_path}")


if __name__ == "__main__":
    main()
