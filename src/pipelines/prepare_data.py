from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data.builders_markov import build_markov_pairs
from src.data.builders_scoring import build_scoring_front3, build_scoring_receive, build_scoring_late
from src.data.split import rally_train_test_split
from src.features.markov_features import finalize_markov_pairs
from src.features.xgb_features import finalize_xgb_dataset


EXPERIMENT_CHOICES = ["global", "self_player", "opponent"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="data/data_playerencorder.csv")
    parser.add_argument("--out-dir", type=str, default="artifacts/prepared")
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--experiment",
        type=str,
        default="global",
        choices=EXPERIMENT_CHOICES,
        help=(
            "Controls Markov next_player encoding: global/self_player -> role relative to A; "
            "opponent -> actual B1_playerId. Scoring dataset is still unified."
        ),
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading raw data from {args.input}...")
    print(f"Experiment mode for Markov: {args.experiment}")
    df = pd.read_csv(args.input)

    # 1. Markov Prepared Data
    print("Building Markov pairs...")
    for phase in ["front3", "receive", "late"]:
        print(f"  Processing {phase} for Markov...")
        pairs = build_markov_pairs(
            df,
            phase=phase,
            experiment=args.experiment,
        )
        pairs = finalize_markov_pairs(pairs)

        train_pairs, test_pairs = rally_train_test_split(
            pairs,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )

        train_path = out_dir / f"markov_{phase}_train.pkl"
        test_path = out_dir / f"markov_{phase}_test.pkl"

        train_pairs.to_pickle(train_path)
        test_pairs.to_pickle(test_path)

        print(f"  Saved train -> {train_path} (rows: {len(train_pairs)})")
        print(f"  Saved test  -> {test_path} (rows: {len(test_pairs)})")
        if not pairs.empty and "next_player_mode" in pairs.columns:
            print(f"  next_player mode: {pairs['next_player_mode'].iloc[0]}")

    # 2. Scoring Prepared Data
    print("Building scoring datasets...")
    scoring_f3 = build_scoring_front3(df)
    scoring_receive = build_scoring_receive(df)
    scoring_late = build_scoring_late(df)

    scoring_all = pd.concat([scoring_f3, scoring_receive, scoring_late], ignore_index=True)
    scoring_all = finalize_xgb_dataset(scoring_all)

    scoring_train, scoring_test = rally_train_test_split(
        scoring_all,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    train_path = out_dir / "scoring_train.pkl"
    test_path = out_dir / "scoring_test.pkl"

    scoring_train.to_pickle(train_path)
    scoring_test.to_pickle(test_path)

    print(f"  Saved train -> {train_path} (rows: {len(scoring_train)})")
    print(f"  Saved test  -> {test_path} (rows: {len(scoring_test)})")

    print("Data preparation complete!")


if __name__ == "__main__":
    main()
