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
# log is used so that it's clipped
CAP_LOG = np.log1p(MAX_HOURS)
# i had to do some weirddd math to find out that these work
COMBINED_GROUPS = ("team", "missing_groups", "js_site")

JS_FRAMEWORKS = {
    "react",
    "react-native",
    "nextjs",
    "sveltekit",
    "astro",
    "threejs",
}

GIT_COLUMNS = [
    "num_commits",
    "active_commit_days",
    "project_span_days",
    "commit_cadence",
    "pct_commits_weekend",
    "pct_commits_late_night",
    "lines_added_total",
    "lines_deleted_total",
    "churn_ratio",
    "median_lines_per_commit",
    "max_lines_in_one_commit",
    "pct_code_in_first_commit",
    "num_commit_authors",
    "avg_commit_msg_length",
    "pct_generic_commit_msgs",
    "num_branches",
    "num_merge_commits",
]

SITE_COLUMNS = [
    "url_is_live",
    "hosting_type",
    "page_weight_kb",
    "num_js_files_loaded",
    "num_internal_pages",
    "is_mobile_responsive",
    "has_custom_domain",
    "load_time_ms",
]

CODE_COLUMNS = [
    "lines_of_code",
    "num_source_files",
    "num_directories",
    "max_dir_depth",
    "num_languages",
    "primary_language",
    "pct_primary_language",
    "num_dependencies",
    "framework",
    "uses_game_engine",
    "has_tests",
    "num_test_files",
    "has_ci_config",
    "has_dockerfile",
    "has_backend",
    "has_database",
    "avg_file_length",
    "comment_line_ratio",
    "num_image_files",
    "num_audio_files",
    "num_3d_model_files",
    "num_font_files",
    "asset_size_mb",
    "has_custom_art",
]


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


def augment_features(
    features: pd.DataFrame, groups: tuple[str, ...]
) -> pd.DataFrame:
    out = features.copy()
    if "team" in groups:
        authors = out["num_commit_authors"].replace(0, np.nan)
        out["solo"] = (out["num_commit_authors"] == 1).astype(float)
        out["lines_per_author"] = out["lines_added_total"] / authors
        out["active_days_per_author"] = out["active_commit_days"] / authors
    if "missing_groups" in groups:
        out["n_missing_git"] = out[GIT_COLUMNS].isna().sum(axis=1).astype(float)
        out["n_missing_site"] = out[SITE_COLUMNS].isna().sum(axis=1).astype(float)
        out["n_missing_code"] = out[CODE_COLUMNS].isna().sum(axis=1).astype(float)
    if "js_site" in groups:
        js = out["framework"].isin(JS_FRAMEWORKS)
        for column in ("page_weight_kb", "num_js_files_loaded", "num_internal_pages"):
            out.loc[js, column] = np.nan
    return out


class AugmentedClippedEnsemble(LogMeanEnsemble):
    def __init__(
        self,
        members: list[tuple[str, object]],
        weights: list[float] | None,
        seed: int = 42,
        groups: tuple[str, ...] = (),
        clip: bool = True,
    ) -> None:
        super().__init__(members, weights, seed)
        self.groups = groups
        self.clip = clip

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """augmented prediction (just a test)"""
        prepared = augment_features(features, self.groups)
        predictions = np.vstack(
            [
                member.predict(_features_for(prepared, CATEGORICAL_COLUMNS, name))
                for name, member in self.members
            ]
        )
        # so rather than clipping entirely, we could just clip predictions!
        if self.clip:
            predictions = np.clip(predictions, 0.0, CAP_LOG)
        if self.weights is None:
            return np.mean(predictions, axis=0)
        return np.average(predictions, axis=0, weights=self.weights)


def fit_combined_ensemble(
    features: pd.DataFrame,
    log_y: np.ndarray,
    seed: int = 42,
) -> AugmentedClippedEnsemble:
    """Fit the augmented/clipped ensemble used as each bag member thing"""
    prepared = augment_features(features, COMBINED_GROUPS)
    base = build_candidates(list(prepared.columns), seed=seed)["ensemble"]
    base.fit(prepared, log_y)
    return AugmentedClippedEnsemble(
        members=base.members,
        weights=base.weights,
        seed=seed,
        groups=COMBINED_GROUPS,
        clip=True,
    )


class HybridEnsemble:
    """Blend one a full combined model with fold-trained (aka bagged) 
    combined models. This theoretically should work better, but might not..."""

    def __init__(
        self,
        full: AugmentedClippedEnsemble | None = None,
        members: list[AugmentedClippedEnsemble] | None = None,
        bag_weight: float = 0.5,
        seed: int = 42,
        n_splits: int = 5,
    ) -> None:
        self.full = full
        self.members = members or []
        self.bag_weight = bag_weight
        self.seed = seed
        self.n_splits = n_splits

    def fit(
        self,
        features: pd.DataFrame,
        log_y: np.ndarray,
        strata: object,
    ) -> "HybridEnsemble":
        self.full = fit_combined_ensemble(features, log_y, self.seed)

        self.members = []
        # stratified k fold to make sure it's distributed well
        splitter = StratifiedKFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.seed
        )
        for train_index, _ in splitter.split(features, np.asarray(strata)):
            member = fit_combined_ensemble(
                features.iloc[train_index], log_y[train_index], self.seed
            )
            self.members.append(member)
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        if self.full is None or not self.members:
            raise ValueError("HybridEnsemble must be fitted before prediction")
        full_prediction = self.full.predict(features)
        bag_prediction = np.mean(
            # for loop... is a choice ig for member in self.members but it's faster to do
            [member.predict(features) for member in self.members], axis=0
        )
        return (1 - self.bag_weight) * full_prediction + self.bag_weight * bag_prediction


def train_fold_bagged_model(
    features: pd.DataFrame,
    target: object,
    strata: object,
    seed: int = 42,
    n_splits: int = 5,
    bag_weight: float = 0.5,
) -> HybridEnsemble:
    model = HybridEnsemble(
        bag_weight=bag_weight,
        seed=seed,
        n_splits=n_splits,
    )
    return model.fit(features, log_target(target), strata)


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
    if isinstance(model, (LogMeanEnsemble, HybridEnsemble)):
        predicted_log = model.predict(features)
    else:
        predicted_log = model.predict(
            _features_for(features, CATEGORICAL_COLUMNS, model_name)
        )
    return from_log_target(predicted_log)


def save_model(model: object, path: str | Path) -> None:
    """Save a CatBoost model natively or a compressed ensemble with joblib."""
    if isinstance(model, (LogMeanEnsemble, HybridEnsemble)):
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
