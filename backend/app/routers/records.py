from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session

from app.dependencies import get_db, templates
from app.schemas.record import EmployeeRecordCreate, EmployeeRecordSchema
from app.services import record_service


router = APIRouter()


@router.get("/records", response_class=HTMLResponse)
def records_page(request: Request, db: Session = Depends(get_db)):
    db_employees, db_records = record_service.get_record_page_data(db)
    return templates.TemplateResponse(
        request=request,
        name="records.html",
        context={"employees": db_employees, "records": db_records},
    )


@router.post("/records", response_model=EmployeeRecordSchema)
def create_record(record_in: EmployeeRecordCreate, db: Session = Depends(get_db)):
    try:
        return record_service.create_record(record_in, db)
    except record_service.EmployeeNotFoundError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
