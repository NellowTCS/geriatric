from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .features import ID_COLUMN, LABEL_COLUMNS, prepare_features
from .models import load_model, predict_hours

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEST = ROOT / "test.csv"
DEFAULT_MODEL = ROOT / "model.joblib"
DEFAULT_OUTPUT = ROOT / "predictions.csv"


def run(test_path: Path, model_path: Path, output_path: Path) -> None:
    test = pd.read_csv(test_path)

    if ID_COLUMN not in test.columns:
        raise ValueError(f"missing required column: {ID_COLUMN}")
    leaked = [column for column in LABEL_COLUMNS if column in test.columns]
    if leaked:
        raise ValueError(f"test data contains label columns: {leaked}")

    model = load_model(model_path)
    features = prepare_features(test)
    predictions = predict_hours(model, features)

    output = pd.DataFrame({ID_COLUMN: test[ID_COLUMN], "hours_spent": predictions})
    output.to_csv(output_path, index=False)


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run prediction"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    run(args.test, args.model, args.output)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
