from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.db import check_db_health, save_predictions_batch
from src.model import CreditRiskMLP
from src.agents import DEFAULT_LLM_MODEL, assess_application


class CreditApplicationInput(BaseModel):
    external_id: str | None = None
    person_age: int = Field(ge=18, le=100)
    person_income: float = Field(gt=0)
    person_emp_length: float | None = Field(default=None, ge=0, le=60)
    loan_amnt: float = Field(gt=0)
    loan_int_rate: float | None = Field(default=None, ge=0, le=100)
    loan_percent_income: float = Field(ge=0, le=1)
    cb_person_cred_hist_length: int = Field(ge=0, le=100)
    person_home_ownership: Literal["RENT", "OWN", "MORTGAGE", "OTHER"]
    loan_intent: Literal[
        "PERSONAL",
        "EDUCATION",
        "MEDICAL",
        "VENTURE",
        "HOMEIMPROVEMENT",
        "DEBTCONSOLIDATION",
    ]
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"]
    cb_person_default_on_file: Literal["Y", "N"]


class PredictionResponse(BaseModel):
    application_id: int
    prediction_id: int
    external_id: str | None
    model_version: str
    default_probability: float
    predicted_label: int


class BatchPredictionRequest(BaseModel):
    applications: list[CreditApplicationInput] = Field(min_length=1, max_length=500)


class BatchPredictionResponse(BaseModel):
    count: int
    predictions: list[PredictionResponse]


class InferenceEngine:
    def __init__(self, artifacts_dir: Path) -> None:
        checkpoint = torch.load(
            artifacts_dir / "model.pt",
            map_location="cpu",
            weights_only=True,
        )
        self.model_version: str = checkpoint["model_version"]
        self.feature_columns: list[str] = (
            checkpoint["numeric_features"] + checkpoint["categorical_features"]
        )
        self.preprocessor = joblib.load(artifacts_dir / "preprocessor.joblib")
        self.model = CreditRiskMLP(input_dim=checkpoint["input_dim"])
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

    def predict_probabilities(self, items: list[CreditApplicationInput]) -> list[float]:
        rows = [item.model_dump(exclude={"external_id"}) for item in items]
        df = pd.DataFrame(rows, columns=self.feature_columns)
        features = self.preprocessor.transform(df).astype(np.float32)
        with torch.no_grad():
            logits = self.model(torch.tensor(features, dtype=torch.float32))
            probs = torch.sigmoid(logits).tolist()
        return [float(p) for p in probs]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = InferenceEngine(Path("artifacts"))
    yield


app = FastAPI(title="Credit Risk Scoring API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    try:
        db_ok = check_db_health()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {exc}") from exc
    if not db_ok:
        raise HTTPException(status_code=503, detail="Database health check failed")
    return {"status": "ok", "model_version": app.state.engine.model_version}


def run_scoring(
    items: list[CreditApplicationInput],
    threshold: float,
) -> list[PredictionResponse]:
    engine: InferenceEngine = app.state.engine
    probs = engine.predict_probabilities(items)

    records_to_save = []
    for item, prob in zip(items, probs):
        records_to_save.append(
            {
                "external_id": item.external_id,
                "raw_features": item.model_dump(exclude={"external_id"}),
                "default_probability": round(prob, 6),
                "predicted_label": int(prob >= threshold),
            }
        )

    saved_ids = save_predictions_batch(records_to_save, engine.model_version)

    results = []
    for item, record, (app_id, pred_id) in zip(items, records_to_save, saved_ids):
        results.append(
            PredictionResponse(
                application_id=app_id,
                prediction_id=pred_id,
                external_id=item.external_id,
                model_version=engine.model_version,
                default_probability=record["default_probability"],
                predicted_label=record["predicted_label"],
            )
        )
    return results


@app.post("/predict", response_model=PredictionResponse)
def predict_single(
    payload: CreditApplicationInput,
    threshold: float = Query(default=0.5, ge=0.0, le=1.0),
) -> PredictionResponse:
    return run_scoring([payload], threshold)[0]


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(
    payload: BatchPredictionRequest,
    threshold: float = Query(default=0.5, ge=0.0, le=1.0),
) -> BatchPredictionResponse:
    predictions = run_scoring(payload.applications, threshold)
    return BatchPredictionResponse(count=len(predictions), predictions=predictions)


@app.post("/assess")
def assess_new_application(
    payload: CreditApplicationInput,
    threshold: float = Query(default=0.5, ge=0.0, le=1.0),
    model_name: str = Query(default=DEFAULT_LLM_MODEL),
) -> dict:
    scored = run_scoring([payload], threshold)[0]
    return assess_application(
        application_id=scored.application_id,
        model_name=model_name,
    )