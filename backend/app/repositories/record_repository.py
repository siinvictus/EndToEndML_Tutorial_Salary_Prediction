from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import EmployeeRecord


def list_records(db: Session):
    return db.query(EmployeeRecord).all()


def list_training_rows(db: Session) -> list[tuple[float, float, float]]:
    rows = db.execute(
        select(
            EmployeeRecord.exam_score,
            EmployeeRecord.years_exp,
            EmployeeRecord.salary,
        ).order_by(EmployeeRecord.id)
    ).all()
    return [tuple(row) for row in rows]


def create_record(db: Session, *, employee_id: int, exam_score: float,
                  years_exp: float, salary: float):
    db_record = EmployeeRecord(
        employee_id=employee_id,
        exam_score=exam_score,
        years_exp=years_exp,
        salary=salary,
    )
    db.add(db_record)
    db.commit()
    db.refresh(db_record)
    return db_record
