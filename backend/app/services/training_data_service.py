import pandas as pd
from sqlalchemy.orm import Session

from app.repositories import record_repository


TRAINING_COLUMNS = ["exam_score", "years_exp", "salary"]


class NoTrainingRecordsError(ValueError):
    pass


def get_training_dataframe(db: Session) -> pd.DataFrame:
    rows = record_repository.list_training_rows(db)
    if not rows:
        raise NoTrainingRecordsError(
            "No employee records are available. Add records before exporting training data."
        )

    return pd.DataFrame.from_records(rows, columns=TRAINING_COLUMNS)
