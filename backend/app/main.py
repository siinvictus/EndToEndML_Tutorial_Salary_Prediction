from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.routers import departments, employees, home, predictions, records


app = FastAPI()
app.mount("/static", StaticFiles(directory="app/static"), name="static")


app.include_router(home.router)
app.include_router(departments.router)
app.include_router(employees.router)
app.include_router(records.router)
app.include_router(predictions.router)
