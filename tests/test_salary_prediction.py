import asyncio
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

import main as cli
from src import inference
from src.preprocessor import Preprocessor


async def _post(app, path, body=b""):
    messages = []

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        messages.append(message)

    await app(
        {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
        },
        receive,
        send,
    )
    response_body = b"".join(message.get("body", b"") for message in messages[1:])
    return messages[0]["status"], json.loads(response_body)


def test_cli_and_api_share_the_fitted_model_and_shap_background(tmp_path, salary_dataframe, monkeypatch):
    columns = ["years_exp", "exam_score"]
    training_data = salary_dataframe[[*columns, "salary"]]
    dataset = tmp_path / "salary.csv"
    training_data.to_csv(dataset, index=False)
    model_path = tmp_path / "linear_regression.pkl"
    monkeypatch.setattr(sys, "argv", [
        "main.py", "--data", str(dataset), "--model-output", str(model_path),
        "--test-size", "0.4", "--exam-score", "80", "--years-exp", "3", "--explain",
    ])
    cli_report, cli_explanations = {}, []
    monkeypatch.setattr(cli, "print_model_report", lambda **report: cli_report.update(report))
    monkeypatch.setattr(cli, "print_shap_explanation", cli_explanations.append)
    cli.main()

    artifact = inference.load_model_artifact(model_path)
    preprocessor = Preprocessor(test_size=0.4)
    expected_background, _, _, _ = preprocessor.preprocess(training_data)
    assert artifact["feature_columns"] == columns
    pd.testing.assert_frame_equal(artifact["background_features"], expected_background)
    raw_features, model_features = inference.prepare_prediction_features(
        feature_columns=columns, scaler=artifact["scaler"], exam_score=80, years_exp=3
    )
    expected_features = pd.DataFrame(preprocessor.scaler.transform(raw_features), columns=columns)
    pd.testing.assert_frame_equal(model_features, expected_features)

    dataset.unlink()

    def unavailable_workbook(*args, **kwargs):
        pytest.fail("The web app tried to read an Excel workbook during inference.")

    monkeypatch.setattr(pd, "read_excel", unavailable_workbook)
    backend = Path(__file__).resolve().parents[1] / "backend"
    monkeypatch.syspath_prepend(str(backend))
    monkeypatch.chdir(backend)
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    from app.database.models import Base, Prediction
    from app.dependencies import get_db
    from app.main import app
    from app.services import salary_prediction

    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)

    def test_db():
        with Session(engine) as session:
            yield session

    monkeypatch.setitem(app.dependency_overrides, get_db, test_db)
    monkeypatch.setattr(salary_prediction, "MODEL_PATH", model_path)
    salary_prediction.load_model_artifact.cache_clear()

    try:
        status, error = asyncio.run(_post(app, "/predictions", b'{"exam_score":101,"years_exp":-1}'))
        assert status == 422
        assert {item["loc"][-1] for item in error["detail"]} == {"exam_score", "years_exp"}

        for body in (b'{"exam_score":NaN,"years_exp":3}', b'{"exam_score":80,"years_exp":1e309}'):
            status, error = asyncio.run(_post(app, "/predictions", body))
            assert status == 422
            assert error["detail"][0]["type"] == "finite_number"

        status, prediction = asyncio.run(_post(app, "/predictions", b'{"exam_score":80,"years_exp":3}'))
        assert status == 200
        assert prediction["predicted_salary"] == pytest.approx(cli_report["manual_prediction"])

        explain_path = f"/predictions/{prediction['id']}/explain"
        status, explanation = asyncio.run(_post(app, explain_path))
        assert status == 200
        assert explanation["prediction_id"] == prediction["id"]
        assert explanation["predicted_salary"] == prediction["predicted_salary"]
        cli_explanation, = cli_explanations
        assert explanation["base_value"] == pytest.approx(cli_explanation.values.base_values[0])
        pd.testing.assert_frame_equal(
            pd.DataFrame(explanation["contributions"]), cli_explanation.feature_contributions,
            check_dtype=False,
        )
        assert explanation["base_value"] + sum(
            item["shap_value"] for item in explanation["contributions"]
        ) == pytest.approx(prediction["predicted_salary"])

        with Session(engine) as session:
            stored = session.get(Prediction, prediction["id"])
            assert stored.predicted_salary == prediction["predicted_salary"]
            stored.predicted_salary += 1000
            session.commit()

        status, error = asyncio.run(_post(app, explain_path))
        assert status == 500
        assert "does not match this saved prediction" in error["detail"]
    finally:
        salary_prediction.load_model_artifact.cache_clear()
        engine.dispose()
