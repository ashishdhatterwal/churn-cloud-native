import json
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from app.config import DATA_DIR
from app.pipeline import get_runs

app = FastAPI(title="Cloud-Native Churn Prediction API", version="1.0.0", description="Assignment I: DataOps monitoring and model inference")

class Customer(BaseModel):
    tenure: int = Field(ge=0, le=100)
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)
    Contract: str
    InternetService: str
    PaymentMethod: str
    gender: str = "Female"
    SeniorCitizen: int = Field(default=0, ge=0, le=1)
    Partner: str = "No"
    Dependents: str = "No"
    PhoneService: str = "Yes"
    MultipleLines: str = "No"
    OnlineSecurity: str = "No"
    OnlineBackup: str = "No"
    DeviceProtection: str = "No"
    TechSupport: str = "No"
    StreamingTV: str = "No"
    StreamingMovies: str = "No"
    PaperlessBilling: str = "Yes"

@app.get("/health", tags=["Application"])
def health():
    return {"status": "ok", "model_ready": (DATA_DIR / "model.joblib").exists()}

@app.get("/deployment", tags=["Application"])
def deployment():
    return {"application": app.title, "version": app.version, "runtime": "FastAPI", "deployment": "Docker Compose (local or cloud VM)", "docs": "/docs", "openapi": "/openapi.json"}

@app.get("/flow", tags=["Application"])
def flow():
    return {"stages": ["ingestion", "validation", "preprocessing", "EDA", "training", "evaluation", "publish"], "schedule_seconds": 120}

@app.get("/pipeline/status", tags=["Monitoring"])
def status():
    runs = get_runs(1)
    return {"latest_run": runs[0] if runs else None}

@app.get("/pipeline/runs", tags=["Monitoring"])
def runs(limit: int = 20):
    return {"runs": get_runs(min(max(limit, 1), 100))}

@app.get("/model/metrics", tags=["Monitoring"])
def metrics():
    path = DATA_DIR / "report.json"
    if not path.exists():
        raise HTTPException(503, "Model not trained yet; wait for first worker run")
    report = json.loads(path.read_text())
    return {"metrics": report["metrics"], "feature_importance": report["feature_importance"], "updated_at": report["updated_at"]}

@app.get("/eda/report", tags=["Monitoring"])
def eda():
    path = DATA_DIR / "report.json"
    if not path.exists():
        raise HTTPException(503, "EDA not available yet")
    return json.loads(path.read_text())

@app.post("/predict", tags=["Prediction"])
def predict(customer: Customer):
    path = DATA_DIR / "model.joblib"
    if not path.exists():
        raise HTTPException(503, "Model not trained yet")
    # Only load locally produced, trusted joblib files.
    model = joblib.load(path)
    probability = float(model.predict_proba(pd.DataFrame([customer.model_dump()]))[0, 1])
    return {"churn_probability": round(probability, 4), "prediction": "Yes" if probability >= 0.5 else "No"}
