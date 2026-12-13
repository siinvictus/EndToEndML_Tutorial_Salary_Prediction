from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session

from app.dependencies import get_db, templates
from app.schemas.department import DepartmentCreate, DepartmentSchema
from app.services import department_service


router = APIRouter()


@router.get("/departments", response_class=HTMLResponse)
def department_page(request: Request, db: Session = Depends(get_db)):
    db_departments = department_service.list_departments(db)
    return templates.TemplateResponse(
        request=request,
        name="departments.html",
        context={"departments": db_departments},
    )


@router.post("/departments", response_model=DepartmentSchema)
def create_department(department_in: DepartmentCreate, db: Session = Depends(get_db)):
    return department_service.create_department(department_in, db)
