# geriatric

old man yells at clouds. Now he estimates hours :P

Predicts reviewer-approved hours for a Hack Club project from its git history, code, README, live site, and author data. Built for Haggle Week 1: Hour Detective.

## How it works

`prepare_features` drops labels and `project_id`, maps ordered buckets to numbers, converts booleans, and adds commit/code ratios. `fit_combined_ensemble` in `src/geriatric/models.py` adds team, missing-column-count, and JS-site features, clips member log predictions to `[0, log1p(140.7)]`, and averages them. `HybridEnsemble` then blenders one full combined model with five copies into a weird mess that might just work. Training uses `log1p(hours_spent)`; predictions use `expm1` and are clipped to `[0.1, 140.7]`.

The `model.joblib` is a serialized `HybridEnsemble` whose full model and members are `AugmentedClippedEnsemble` instances. Model selection uses 5-fold CV stratified by `hours_bucket` (aka, CV, which is Cross Validation, gets stratified, which is a fancy way of saying "we make sure each fold has the same distribution of hours buckets").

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
