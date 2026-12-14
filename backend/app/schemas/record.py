from pydantic import BaseModel, ConfigDict


class EmployeeRecordSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    employee_id: int
    exam_score: float
    years_exp: float
    salary: float


class EmployeeRecordCreate(BaseModel):
    employee_id: int
    exam_score: float
    years_exp: float
    salary: float