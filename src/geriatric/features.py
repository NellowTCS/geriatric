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

LOG_COLUMNS = (
    "num_commits",
    "active_commit_days",
    "project_span_days",
    "lines_added_total",
    "lines_deleted_total",
    "lines_of_code",
    "max_lines_in_one_commit",
    "num_source_files",
    "num_dependencies",
    "asset_size_mb",
    "readme_word_count",
    "page_weight_kb",
    "load_time_ms",
    "stars",
    "forks",
)

MISSING_FLAG_COLUMNS = (
    "page_weight_kb",
    "load_time_ms",
    "num_js_files_loaded",
    "num_internal_pages",
    "is_mobile_responsive",
    "pct_code_in_first_commit",
    "pct_primary_language",
    "comment_line_ratio",
    "avg_file_length",
)

DERIVED_COLUMNS = (
    "commits_per_active_day",
    "active_days_per_span_day",
    "lines_added_per_commit",
    "loc_per_commit",
    "loc_per_active_day",
    "files_per_commit",
    "uploaded_at_once",
    "test_files_per_source_file",
    "asset_mb_per_100_loc",
    "readme_words_per_description_word",
) + LOG_COLUMNS + tuple(f"{column}_missing" for column in MISSING_FLAG_COLUMNS)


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

    source_files = out["num_source_files"].replace(0, np.nan)
    loc = out["lines_of_code"].replace(0, np.nan)
    description_words = out["description_word_count"].replace(0, np.nan)

    out["test_files_per_source_file"] = out["num_test_files"] / source_files
    out["asset_mb_per_100_loc"] = out["asset_size_mb"] / loc * 100.0
    out["readme_words_per_description_word"] = (
        out["readme_word_count"] / description_words
    )

    for column in LOG_COLUMNS:
        if column in out.columns:
            out[f"log_{column}"] = np.log1p(out[column].clip(lower=0))

    for column in MISSING_FLAG_COLUMNS:
        if column in out.columns:
            out[f"{column}_missing"] = out[column].isna().astype("float")

    if ID_COLUMN in out.columns:
        out = out.drop(columns=[ID_COLUMN])

    # wow i miss how readable python is, haha, Rust is... interesting
    base_columns = [column for column in out.columns if column not in DERIVED_COLUMNS]

    return out[base_columns + list(DERIVED_COLUMNS)]
