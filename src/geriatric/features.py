from __future__ import annotations

import numpy as np
import pandas as pd

LABEL_COLUMNS = ("hours_spent", "log_hours", "hours_bucket")

ID_COLUMN = "project_id"

ORDINAL_MAPS = {
    "commit_cadence": {"sporadic": 0, "daily": 1, "frequent": 2},
    "author_prior_projects": {
        "0": 0,
        "1-2": 1,
        "3-5": 2,
        "6+": 3,
    },
    "author_account_age_years": {
        "<1": 0,
        "1-2": 1,
        "3-5": 2,
        "6+": 3,
    },
}

CATEGORICAL_COLUMNS = (
    "primary_language",
    "framework",
    "hosting_type",
    "project_category",
)

BOOL_COLUMNS = (
    "uses_game_engine",
    "has_tests",
    "has_ci_config",
    "has_dockerfile",
    "has_backend",
    "has_database",
    "has_custom_art",
    "readme_has_install_instructions",
    "has_license",
    "has_docs_folder",
    "url_is_live",
    "is_mobile_responsive",
    "has_custom_domain",
    "is_multiplayer",
    "mentions_ai_api",
    "is_clone_or_tutorial",
    "is_forked_from_template",
)

DERIVED_COLUMNS = (
    "commits_per_active_day",
    "active_days_per_span_day",
    "lines_added_per_commit",
    "loc_per_commit",
    "loc_per_active_day",
    "files_per_commit",
    "uploaded_at_once",
)


def _bool_to_float(value: object) -> float:
    if pd.isna(value):
        return np.nan
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    text = str(value).strip().lower()
    if text in {"true", "1"}:
        return 1.0
    if text in {"false", "0"}:
        return 0.0
    return np.nan


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Prepare features for model input."""

    out = frame.drop(columns=list(LABEL_COLUMNS), errors="ignore").copy()

    for column in ORDINAL_MAPS:
        if column in out.columns:
            mapped = out[column].astype("string").str.strip().map(ORDINAL_MAPS[column])
            out[column] = pd.to_numeric(mapped, errors="coerce")

    for column in CATEGORICAL_COLUMNS:
        if column in out.columns:
            # missing fallback
            out[column] = out[column].astype("string").fillna("missing")

    for column in BOOL_COLUMNS:
        if column in out.columns:
            out[column] = out[column].map(_bool_to_float).astype("float")

    # Calculate derived columns
    active_days = out["active_commit_days"].replace(0, np.nan)
    num_commits = out["num_commits"].replace(0, np.nan)
    project_span = out["project_span_days"].replace(0, np.nan)

    out["commits_per_active_day"] = out["num_commits"] / active_days
    out["active_days_per_span_day"] = out["active_commit_days"] / project_span
    out["lines_added_per_commit"] = out["lines_added_total"] / num_commits
    out["loc_per_commit"] = out["lines_of_code"] / num_commits
    out["loc_per_active_day"] = out["lines_of_code"] / active_days
    out["files_per_commit"] = out["num_source_files"] / num_commits

    first_commit_share = out["pct_code_in_first_commit"]
    out["uploaded_at_once"] = (
        (first_commit_share >= 0.8).where(first_commit_share.notna()).astype("float")
    )

    if ID_COLUMN in out.columns:
        out = out.drop(columns=[ID_COLUMN])

    # wow i miss how readable python is, haha, Rust is... interesting
    base_columns = [column for column in out.columns if column not in DERIVED_COLUMNS]

    return out[base_columns + list(DERIVED_COLUMNS)]
