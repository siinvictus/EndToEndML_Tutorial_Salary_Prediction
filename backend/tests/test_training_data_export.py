import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.database.models import Base, Department, Employee, EmployeeRecord
from app.services.training_data_service import (
    NoTrainingRecordsError,
    get_training_dataframe,
)
from scripts.export_training_data import write_training_data


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        department = Department(name="Engineering")
        session.add(department)
        session.flush()
        employee = Employee(
            first_name="Demo",
            last_name="Employee",
            email="demo@example.test",
            department_id=department.id,
        )
        session.add(employee)
        session.flush()
        session.add_all(
            [
                EmployeeRecord(
                    employee_id=employee.id,
                    exam_score=65.2,
                    years_exp=16.1,
                    salary=83_585.0,
                ),
                EmployeeRecord(
                    employee_id=employee.id,
                    exam_score=96.3,
                    years_exp=17.9,
                    salary=106_297.0,
                ),
            ]
        )
        session.commit()
        yield session
    engine.dispose()


def test_training_dataframe_has_ml_columns_and_preserves_decimal_values(db):
    data = get_training_dataframe(db)

    assert list(data.columns) == ["exam_score", "years_exp", "salary"]
    assert data.to_dict(orient="records") == [
        {"exam_score": 65.2, "years_exp": 16.1, "salary": 83_585.0},
        {"exam_score": 96.3, "years_exp": 17.9, "salary": 106_297.0},
    ]


def test_empty_database_has_a_clear_error():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        with pytest.raises(NoTrainingRecordsError, match="No employee records"):
            get_training_dataframe(session)
    engine.dispose()


@pytest.mark.parametrize("extension", [".csv", ".xlsx"])
def test_export_writes_training_columns_without_dataframe_index(db, tmp_path, extension):
    data = get_training_dataframe(db)
    output_path = tmp_path / f"training_data{extension}"

    write_training_data(data, output_path)

    if extension == ".csv":
        exported = pd.read_csv(output_path)
    else:
        exported = pd.read_excel(output_path)
    assert list(exported.columns) == ["exam_score", "years_exp", "salary"]
    assert exported.iloc[0].tolist() == [65.2, 16.1, 83_585.0]


def test_export_rejects_unsupported_file_extensions(tmp_path):
    with pytest.raises(ValueError, match=".csv or .xlsx"):
        write_training_data(pd.DataFrame(), tmp_path / "training_data.json")
