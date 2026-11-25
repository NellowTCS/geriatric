# geriatric

old man yells at clouds. Now he estimates hours :P

Predicts reviewer-approved hours for a Hack Club project from its git history, code, README, live site, and author data. Built for Haggle Week 1: Hour Detective.

## How it works

More testing so i'm not even bothering to update this, not like it'll be better or anything....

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
