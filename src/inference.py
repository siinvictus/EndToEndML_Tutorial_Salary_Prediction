"""Artifact loading and feature preparation shared by inference callers.

Callers own artifact paths and caching. Training fits the model and scaler
through the existing pipeline.
"""

from pathlib import Path
from sys import float_info
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted


def _validate_feature_columns(feature_columns: list[str]) -> None:
    if not isinstance(feature_columns, (list, tuple)) or not feature_columns or any(
        not isinstance(column, str) for column in feature_columns
    ):
        raise ValueError("Model artifact must specify an ordered list of feature names.")
    if len(set(feature_columns)) != len(feature_columns):
        raise ValueError("Model artifact feature names must be unique.")
    unsupported = set(feature_columns) - {"exam_score", "years_exp"}
    if unsupported:
        columns = ", ".join(sorted(unsupported))
        raise ValueError(f"Model requires unavailable prediction features: {columns}.")


def _validate_fitted_features(estimator, label: str, method: str, columns: list[str]) -> None:
    if not callable(getattr(estimator, method, None)):
        raise ValueError(f"Model artifact {label} must provide {method}().")
    try:
        check_is_fitted(estimator)
    except (NotFittedError, TypeError) as error:
        raise ValueError(f"Model artifact {label} must be fitted.") from error

    if getattr(estimator, "n_features_in_", None) != len(columns):
        raise ValueError(f"Model artifact {label} feature count does not match {columns}.")
    fitted_names = getattr(estimator, "feature_names_in_", None)
    if fitted_names is not None and list(fitted_names) != columns:
        raise ValueError(
            f"Model artifact {label} expects features {list(fitted_names)} in that order, "
            f"but the artifact specifies {columns}."
        )


def load_model_artifact(model_path: str | Path) -> dict[str, Any]:
    try:
        artifact = joblib.load(model_path)
    except FileNotFoundError:
        raise
    except Exception as error:
        raise ValueError(f"Could not read model artifact '{model_path}'.") from error

    if not isinstance(artifact, dict):
        raise ValueError(
            "Model artifact must contain the trained model, scaler, feature columns, and SHAP background. "
            "Regenerate it with main.py."
        )

    required_keys = {"model", "scaler", "feature_columns", "background_features"}
    missing_keys = required_keys - artifact.keys()
    if missing_keys:
        missing = ", ".join(sorted(missing_keys))
        raise ValueError(f"Model artifact is missing required keys: {missing}. Regenerate it with main.py.")

    _validate_feature_columns(artifact["feature_columns"])
    columns = list(artifact["feature_columns"])
    _validate_fitted_features(artifact["model"], "model", "predict", columns)
    if artifact["scaler"] is not None:
        _validate_fitted_features(artifact["scaler"], "scaler", "transform", columns)

    background = artifact["background_features"]
    if (
        not isinstance(background, pd.DataFrame)
        or background.empty
        or list(background.columns) != columns
    ):
        raise ValueError("Model artifact SHAP background must contain rows in the saved feature order.")
    numeric_columns = all(pd.api.types.is_numeric_dtype(dtype) for dtype in background.dtypes)
    if not numeric_columns or not np.isfinite(
        background.to_numpy(dtype=float, na_value=np.nan)
    ).all():
        raise ValueError("Model artifact SHAP background must contain only finite numbers.")

    return {**artifact, "feature_columns": columns}


def build_raw_features(
    feature_columns: list[str], *, exam_score: float, years_exp: float
) -> pd.DataFrame:
    _validate_feature_columns(feature_columns)
    if not 0 <= exam_score <= 100:
        raise ValueError("exam_score must be a finite number between 0 and 100.")
    if not 0 <= years_exp <= float_info.max:
        raise ValueError("years_exp must be a finite number greater than or equal to zero.")

    return pd.DataFrame(
        [{"exam_score": exam_score, "years_exp": years_exp}],
        columns=feature_columns,
    )


def transform_features(
    raw_features: pd.DataFrame, *, feature_columns: list[str], scaler: Any = None
) -> pd.DataFrame:
    missing_columns = set(feature_columns) - set(raw_features.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing model feature columns: {missing}.")
    raw_features = raw_features.loc[:, list(feature_columns)]
    if scaler is not None:
        return pd.DataFrame(
            scaler.transform(raw_features),
            columns=feature_columns,
        )
    return raw_features


def prepare_prediction_features(
    *, feature_columns: list[str], exam_score: float, years_exp: float,
    scaler: Any = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_features = build_raw_features(
        feature_columns, exam_score=exam_score, years_exp=years_exp
    )
    model_features = transform_features(
        raw_features, feature_columns=feature_columns, scaler=scaler
    )
    return raw_features, model_features
