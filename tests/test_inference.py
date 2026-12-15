import joblib
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from src import inference


def test_saved_model_uses_its_fitted_feature_order(tmp_path, salary_dataframe):
    features = salary_dataframe[["years_exp", "exam_score"]]
    model = LinearRegression().fit(features, salary_dataframe["salary"])
    path = tmp_path / "model.pkl"
    joblib.dump(
        {
            "model": model,
            "scaler": None,
            "feature_columns": list(features.columns),
            "background_features": features,
        },
        path,
    )

    artifact = inference.load_model_artifact(path)
    _, prepared = inference.prepare_prediction_features(
        feature_columns=artifact["feature_columns"], exam_score=80.0, years_exp=4.0
    )

    assert list(prepared.columns) == ["years_exp", "exam_score"]
    assert artifact["model"].predict(prepared) == pytest.approx(model.predict(features.iloc[[1]]))


def test_bare_model_requires_regeneration(tmp_path, fitted_linear_model):
    model, _, _ = fitted_linear_model
    path = tmp_path / "legacy.pkl"
    joblib.dump(model, path)

    with pytest.raises(ValueError, match="Regenerate it with main.py"):
        inference.load_model_artifact(path)


@pytest.mark.parametrize(
    "problem, message",
    [
        ("model_order", "model expects features"),
        ("scaler_order", "scaler expects features"),
        ("unfitted_scaler", "scaler must be fitted"),
        ("missing_scaler", "missing required keys: scaler"),
        ("missing_background", "missing required keys: background_features.*Regenerate"),
        ("unknown_feature", "unavailable prediction features: education"),
        ("background_order", "SHAP background.*saved feature order"),
    ],
)
def test_incompatible_artifacts_have_clear_errors(tmp_path, fitted_linear_model, problem, message):
    model, features, _ = fitted_linear_model
    reversed_features = features[["years_exp", "exam_score"]]
    artifact = {
        "model": model,
        "scaler": None,
        "feature_columns": list(features.columns),
        "background_features": features,
    }
    if problem == "model_order":
        artifact["feature_columns"] = list(reversed_features.columns)
    elif problem == "scaler_order":
        artifact["scaler"] = StandardScaler().fit(reversed_features)
    elif problem == "unfitted_scaler":
        artifact["scaler"] = StandardScaler()
    elif problem == "missing_scaler":
        del artifact["scaler"]
    elif problem == "missing_background":
        del artifact["background_features"]
    elif problem == "unknown_feature":
        artifact["feature_columns"] = ["exam_score", "education"]
    elif problem == "background_order":
        artifact["background_features"] = reversed_features

    path = tmp_path / "invalid.pkl"
    joblib.dump(artifact, path)

    with pytest.raises(ValueError, match=message):
        inference.load_model_artifact(path)


@pytest.mark.parametrize(
    "exam_score, years_exp, message",
    [
        (101, 3, "exam_score"),
        (float("nan"), 3, "exam_score"),
        (80, -1, "years_exp"),
        (80, float("inf"), "years_exp"),
    ],
)
def test_manual_prediction_rejects_invalid_values(exam_score, years_exp, message):
    with pytest.raises(ValueError, match=message):
        inference.prepare_prediction_features(
            feature_columns=["exam_score", "years_exp"], exam_score=exam_score, years_exp=years_exp
        )


def test_transform_features_reports_missing_columns():
    with pytest.raises(ValueError, match="Missing model feature columns: years_exp"):
        inference.transform_features(
            pd.DataFrame({"exam_score": [80]}), feature_columns=["exam_score", "years_exp"]
        )
