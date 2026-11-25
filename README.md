# geriatric

old man yells at clouds. Now he estimates hours :P

Predicts reviewer-approved hours for a Hack Club project from its git history, code, README, live site, and author data. Built for Haggle Week 1: Hour Detective.

## How it works

`prepare_features` drops labels and `project_id`, maps ordered buckets to numbers, converts booleans, and adds commit/code ratios. `ENSEMBLE_WEIGHTS` in `src/geriatric/models.py` shifts the ensemble toward XGBoost: `0.09` per CatBoost config, `0.49` XGBoost, `0.15` Ridge. Training uses `log1p(hours_spent)`; predictions use `expm1` and are clipped to `[0.1, 140.7]`.

The `model.joblib` is a serialized ensemble. This is primarily for testing lol, I'm not sure what the result will be...

## Setup

Requires Python 3.13 and uv.

```bash
uv sync
```

## Train locally

Put the training data at data/train.csv, then:

```bash
uv run python -m geriatric.train
```

That prints the CV comparison and rewrites `model.joblib`. Add `--skip-cv` to only refit (as in, retrain) the final model.

## Predict

With `test.csv` next to `predict.py`:

```bash
uv run python predict.py
```

This writes to the handy dandy predictions.csv (at root) with the columns `project_id,hours_spent`.

## License

AGPL-3.0. See LICENSE.
