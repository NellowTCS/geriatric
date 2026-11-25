from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from .features import CATEGORICAL_COLUMNS

MIN_HOURS = 0.1
MAX_HOURS = 140.7
SEED_AVERAGE_OFFSETS = (0, 59, 160)


def log_target(hours: object) -> np.ndarray:
    return np.log1p(np.asarray(hours, dtype=float))


def from_log_target(values: object) -> np.ndarray:
    return np.clip(np.expm1(np.asarray(values, dtype=float)), MIN_HOURS, MAX_HOURS)


def rmsle(actual: object, predicted: object) -> float:
    """Approximate scoring as per RMSLE"""
    actual = np.clip(np.asarray(actual, dtype=float), 0.0, None)
    predicted = np.clip(np.asarray(predicted, dtype=float), 0.0, None)
    return float(root_mean_squared_log_error(actual, predicted))


def _sklearn_preprocessor(
    feature_columns: list[str],
    categorical_columns: list[str],
    scale: bool,
) -> ColumnTransformer:
    numeric_columns = [
        column for column in feature_columns if column not in categorical_columns
    ]
    numeric_steps: list[tuple[str, object]] = [
        ("impute", SimpleImputer(strategy="median"))
    ]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), numeric_columns),
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(strategy="constant", fill_value="missing"),
                        ),
                        (
                            "encode",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical_columns,
            ),
        ],
        remainder="drop",
    )


def build_candidates(
    feature_columns: list[str],
    categorical_columns: tuple[str, ...] = CATEGORICAL_COLUMNS,
    seed: int = 42,
) -> dict[str, object]:
    categoricals = list(categorical_columns)

    return {
        "ridge": Pipeline(
            [
                (
                    "prepare",
                    _sklearn_preprocessor(feature_columns, categoricals, scale=True),
                ),
                ("model", Ridge(alpha=10.0)),
            ]
        ),
        "hist_gbm": Pipeline(
            [
                (
                    "prepare",
                    _sklearn_preprocessor(feature_columns, categoricals, scale=False),
                ),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=1000,
                        learning_rate=0.05,
                        max_leaf_nodes=31,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "lightgbm": LGBMRegressor(
            n_estimators=600,
            learning_rate=0.03,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            verbosity=-1,
        ),
        # peak
        "xgboost": XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            enable_categorical=True,
            max_depth=6,
            n_estimators=1200,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=seed,
            n_jobs=4,
        ),
        "catboost": CatBoostRegressor(
            iterations=1200,
            depth=6,
            learning_rate=0.04,
            l2_leaf_reg=5.0,
            loss_function="RMSE",
            random_seed=seed,
            thread_count=4,
            allow_writing_files=False,
            verbose=False,
        ),
        "catboost_d5": CatBoostRegressor(
            iterations=1600,
            depth=5,
            learning_rate=0.05,
            l2_leaf_reg=5.0,
            loss_function="RMSE",
            random_seed=seed,
            thread_count=4,
            allow_writing_files=False,
            verbose=False,
        ),
        "catboost_d7": CatBoostRegressor(
            iterations=1600,
            depth=7,
            learning_rate=0.03,
            l2_leaf_reg=5.0,
            loss_function="RMSE",
            random_seed=seed,
            thread_count=4,
            allow_writing_files=False,
            verbose=False,
        ),
        "catboost_reg": CatBoostRegressor(
            iterations=1800,
            depth=6,
            learning_rate=0.04,
            l2_leaf_reg=12.0,
            random_strength=1.0,
            loss_function="RMSE",
            random_seed=seed,
            thread_count=4,
            allow_writing_files=False,
            verbose=False,
        ),
        "ensemble": LogMeanEnsemble(
            [
                (
                    "catboost",
                    CatBoostRegressor(
                        iterations=2400,
                        depth=7,
                        learning_rate=0.025,
                        l2_leaf_reg=5.0,
                        loss_function="RMSE",
                        random_seed=seed,
                        thread_count=4,
                        allow_writing_files=False,
                        verbose=False,
                    ),
                ),
                (
                    "catboost",
                    CatBoostRegressor(
                        iterations=2000,
                        depth=6,
                        learning_rate=0.03,
                        l2_leaf_reg=5.0,
                        loss_function="RMSE",
                        random_seed=seed,
                        thread_count=4,
                        allow_writing_files=False,
                        verbose=False,
                    ),
                ),
                (
                    "catboost",
                    CatBoostRegressor(
                        iterations=1600,
                        depth=7,
                        learning_rate=0.03,
                        l2_leaf_reg=5.0,
                        loss_function="RMSE",
                        random_seed=seed,
                        thread_count=4,
                        allow_writing_files=False,
                        verbose=False,
                    ),
                ),
                (
                    "catboost",
                    CatBoostRegressor(
                        iterations=1600,
                        depth=7,
                        learning_rate=0.03,
                        l2_leaf_reg=15.0,
                        loss_function="RMSE",
                        random_seed=seed,
                        thread_count=4,
                        allow_writing_files=False,
                        verbose=False,
                    ),
                ),
                (
                    "xgboost",
                    XGBRegressor(
                        objective="reg:squarederror",
                        tree_method="hist",
                        enable_categorical=True,
                        max_depth=6,
                        n_estimators=1200,
                        learning_rate=0.03,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=5.0,
                        random_state=seed,
                        n_jobs=4,
                    ),
                ),
                (
                    "ridge",
                    Pipeline(
                        [
                            (
                                "prepare",
                                _sklearn_preprocessor(
                                    feature_columns, categoricals, scale=True
                                ),
                            ),
                            ("model", Ridge(alpha=10.0)),
                        ]
                    ),
                ),
            ],
            weights=[0.1125, 0.1125, 0.1125, 0.1125, 0.40, 0.15],
            seed=seed,
        ),
    }


def _features_for(
    features: pd.DataFrame,
    categorical_columns: tuple[str, ...],
    model_name: str,
) -> pd.DataFrame:
    """Give each library the type it wants"""
    out = features.copy()
    if model_name in {"ridge", "hist_gbm"}:
        out[list(categorical_columns)] = out[list(categorical_columns)].astype(object)
    elif model_name in {"lightgbm", "xgboost"}:
        out[list(categorical_columns)] = out[list(categorical_columns)].astype(
            "category"
        )
    else:
        out[list(categorical_columns)] = out[list(categorical_columns)].astype(str)
    return out


class LogMeanEnsemble:
    """Average log-scale predictions"""

    def __init__(
        self,
        members: list[tuple[str, object]],
        weights: list[float] | None = None,
        seed: int = 42,
    ) -> None:
        self.members = members
        self.weights = weights
        self.seed = seed

    def fit(self, features: pd.DataFrame, log_y: np.ndarray) -> "LogMeanEnsemble":
        for name, model in self.members:
            if name.startswith("catboost"):
                model.set_params(cat_features=list(CATEGORICAL_COLUMNS))
            model.fit(_features_for(features, CATEGORICAL_COLUMNS, name), log_y)
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        predictions = np.vstack(
            [
                model.predict(_features_for(features, CATEGORICAL_COLUMNS, name))
                for name, model in self.members
            ]
        )
        if self.weights is None:
            return np.mean(predictions, axis=0)
        return np.average(predictions, axis=0, weights=self.weights)


# averaging stuff maybe helps.... idk
class SeedAveragedEnsemble(LogMeanEnsemble):

    def __init__(self, ensembles: list[LogMeanEnsemble], seed: int = 42) -> None:
        super().__init__([], None, seed)
        self.ensembles = ensembles

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return np.mean(
            [ensemble.predict(features) for ensemble in self.ensembles], axis=0
        )


def fit_seed_averaged_ensemble(
    features: pd.DataFrame,
    target: object,
    seed: int = 42,
) -> SeedAveragedEnsemble:
    logs = log_target(target)
    ensembles = []
    for offset in SEED_AVERAGE_OFFSETS:
        model = build_candidates(list(features.columns), seed=seed + offset)["ensemble"]
        # vscode shush idc
        model.fit(features, logs)
        ensembles.append(model)
    return SeedAveragedEnsemble(ensembles=ensembles, seed=seed)


def evaluate_models(
    features: pd.DataFrame,
    target: object,
    strata: object,
    seed: int = 42,
    n_splits: int = 5,
) -> pd.DataFrame:
    """Compare candidates with a stratified CV and return scores sorted by RMSLE"""
    features = features.reset_index(drop=True)
    hours = np.asarray(target, dtype=float)
    log_hours = log_target(hours)
    strata = np.asarray(strata)

    candidates = build_candidates(list(features.columns), seed=seed)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    rows: list[dict[str, object]] = []
    baseline_scores: list[float] = []

    for train_index, valid_index in splitter.split(features, strata):
        baseline = np.full(len(valid_index), log_hours[train_index].mean())
        baseline_scores.append(rmsle(hours[valid_index], from_log_target(baseline)))

    rows.append(
        {
            "model": "baseline",
            "rmsle_mean": float(np.mean(baseline_scores)),
            "rmsle_std": float(np.std(baseline_scores)),
        }
    )

    for name, estimator in candidates.items():
        fold_scores: list[float] = []
        for train_index, valid_index in splitter.split(features, strata):
            model = deepcopy(estimator)
            if name == "ensemble":
                model.fit(features.iloc[train_index], log_hours[train_index])
                predicted_log = model.predict(features.iloc[valid_index])
            else:
                if name.startswith("catboost"):
                    model.set_params(cat_features=list(CATEGORICAL_COLUMNS))

                model.fit(
                    _features_for(
                        features.iloc[train_index], CATEGORICAL_COLUMNS, name
                    ),
                    log_hours[train_index],
                )
                predicted_log = model.predict(
                    _features_for(features.iloc[valid_index], CATEGORICAL_COLUMNS, name)
                )
            fold_scores.append(
                rmsle(hours[valid_index], from_log_target(predicted_log))
            )

        rows.append(
            {
                "model": name,
                "rmsle_mean": float(np.mean(fold_scores)),
                "rmsle_std": float(np.std(fold_scores)),
            }
        )

    return pd.DataFrame(rows).sort_values("rmsle_mean").reset_index(drop=True)


def train_final_model(
    features: pd.DataFrame,
    target: object,
    model_name: str = "catboost",
    seed: int = 42,
) -> object:
    if model_name == "seed_average":
        return fit_seed_averaged_ensemble(features, target, seed=seed)

    candidates = build_candidates(list(features.columns), seed=seed)
    if model_name not in candidates:
        raise ValueError(f"unknown model: {model_name}")

    model = candidates[model_name]
    if model_name.startswith("catboost"):
        model.set_params(cat_features=list(CATEGORICAL_COLUMNS))

    if model_name == "ensemble":
        model.fit(features, log_target(target))
    else:
        model.fit(
            _features_for(features, CATEGORICAL_COLUMNS, model_name), log_target(target)
        )
    return model


def predict_hours(
    model: object, features: pd.DataFrame, model_name: str = "catboost"
) -> np.ndarray:
    if isinstance(model, LogMeanEnsemble):
        predicted_log = model.predict(features)
    else:
        predicted_log = model.predict(
            _features_for(features, CATEGORICAL_COLUMNS, model_name)
        )
    return from_log_target(predicted_log)


def save_model(model: object, path: str | Path) -> None:
    """Save a CatBoost model natively or a compressed ensemble with joblib."""
    if isinstance(model, LogMeanEnsemble):
        joblib.dump(model, str(path), compress=3)
    else:
        model.save_model(str(path))


def load_model(path: str | Path) -> object:
    """Load a model artifact saved by :func:`save_model`."""
    if str(path).endswith(".joblib"):
        return joblib.load(str(path))

    model = CatBoostRegressor()
    model.load_model(str(path))
    return model
