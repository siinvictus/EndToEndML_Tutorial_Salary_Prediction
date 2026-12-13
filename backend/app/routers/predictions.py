from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session

from app.dependencies import get_db, templates
from app.schemas.prediction import PredictionCreate, PredictionExplanationSchema, PredictionSchema
from app.services import prediction_service, record_service


router = APIRouter()


@router.get("/predictions", response_class=HTMLResponse)
def predictions_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="predictions.html",
        context={},
    )


# Preserve the original route name and generated OpenAPI operation ID.
@router.get("/prediction_result", response_class=HTMLResponse, name="records_page")
def prediction_result_page(request: Request, db: Session = Depends(get_db)):
    db_employees, db_records = record_service.get_record_page_data(db)
    return templates.TemplateResponse(
        request=request,
        name="prediction_result.html",
        context={"employees": db_employees, "records": db_records},
    )


@router.post("/predictions", response_model=PredictionSchema)
def create_prediction(prediction_in: PredictionCreate, db: Session = Depends(get_db)):
    try:
        return prediction_service.create_prediction(prediction_in, db)
    except prediction_service.PredictionGenerationError as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not generate salary prediction: {error}",
        ) from error


@router.post("/predictions/{prediction_id}/explain", response_model=PredictionExplanationSchema)
def explain_prediction(prediction_id: int, db: Session = Depends(get_db)):
    try:
        return prediction_service.explain_prediction(prediction_id, db)
    except prediction_service.PredictionNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except prediction_service.PredictionExplanationError as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not explain salary prediction: {error}",
        ) from error
