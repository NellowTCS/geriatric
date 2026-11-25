from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .features import LABEL_COLUMNS, prepare_features
from .models import (
    evaluate_models,
    save_model,
    train_final_model,
    train_fold_bagged_model,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data" / "train.csv"
DEFAULT_OUTPUT = ROOT / "model.joblib"


def load_training_data(path: Path) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    frame = pd.read_csv(path)
    missing = [column for column in LABEL_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")

    features = prepare_features(frame)
    return features, frame["hours_spent"], frame["hours_bucket"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--model", default=None)
    parser.add_argument("--skip-cv", action="store_true")
    args = parser.parse_args()

    features, target, strata = load_training_data(args.data)
    print(f"loaded {len(features)} rows and {features.shape[1]} features")

    model_name = args.model or "fold_bagged"
    if not args.skip_cv:
        scores = evaluate_models(features, target, strata, n_splits=args.splits)
        print(scores.to_string(index=False))
        print(f"selected model: {model_name}")

    if model_name == "fold_bagged":
        model = train_fold_bagged_model(features, target, strata)
    else:
        model = train_final_model(features, target, model_name=model_name)
    save_model(model, args.output)
    print(f"saved {args.output}")


if __name__ == "__main__":
    """Entrypoint"""
    main()
