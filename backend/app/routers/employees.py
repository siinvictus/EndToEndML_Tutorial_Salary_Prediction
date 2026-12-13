from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session

from app.dependencies import get_db, templates
from app.schemas.employee import EmployeeCreate, EmployeeSchema
from app.services import employee_service


router = APIRouter()


@router.get("/employees", response_class=HTMLResponse)
def employee_page(request: Request, db: Session = Depends(get_db)):
    db_departments, db_employees = employee_service.get_employee_page_data(db)
    return templates.TemplateResponse(
        request=request,
        name="employees.html",
        context={"departments": db_departments, "employees": db_employees},
    )


@router.post("/employees", response_model=EmployeeSchema)
def create_employee(employee_in: EmployeeCreate, db: Session = Depends(get_db)):
    try:
        return employee_service.create_employee(employee_in, db)
    except employee_service.DepartmentNotFoundError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
