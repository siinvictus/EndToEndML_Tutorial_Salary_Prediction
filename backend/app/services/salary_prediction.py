from functools import lru_cache
from math import fsum, isclose
from pathlib import Path
import sys
from typing import Any

import joblib  
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import inference, predictor

MODEL_PATH = Path(__file__).resolve().parents[3] / "models" / "linear_regression.pkl"


@lru_cache
def load_model_artifact() -> dict[str, Any]:
    return inference.load_model_artifact(MODEL_PATH)


def predict_salary(*, exam_score: int, years_exp: int) -> float:
    artifact = load_model_artifact()
    _, model_features = _prepare_salary_features(
        artifact,
        exam_score=exam_score,
        years_exp=years_exp,
    )

    return float(predictor.Predictor(artifact["model"]).predict(model_features)[0])


def _prepare_salary_features(
    artifact: dict[str, Any], *, exam_score: int, years_exp: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    return inference.prepare_prediction_features(
        feature_columns=artifact["feature_columns"],
        exam_score=exam_score,
        years_exp=years_exp,
        scaler=artifact["scaler"],
    )


def explain_salary_prediction(
    *, exam_score: int, years_exp: int, predicted_salary: float
) -> dict[str, Any]:
    artifact = load_model_artifact()
    raw_features, model_features = _prepare_salary_features(
        artifact,
        exam_score=exam_score,
        years_exp=years_exp,
    )
    explanation = predictor.Predictor(artifact["model"]).explain(
        model_features,
        background_data=artifact["background_features"],
        display_features=raw_features,
    )
    base_value = float(explanation.values.base_values[0])
    contributions = explanation.feature_contributions.astype({"feature_value": float})
    explained_salary = fsum([base_value, *contributions["shap_value"]])
    if not isclose(explained_salary, predicted_salary, rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError(
            "The current model's explanation does not match this saved prediction. "
            "Create a new prediction to get an explanation."
        )

    return {
        "predicted_salary": predicted_salary,
        "base_value": base_value,
        "contributions": contributions.to_dict(orient="records"),
    }
