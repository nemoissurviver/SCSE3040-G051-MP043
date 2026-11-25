import logging
import json
import mlflow
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal

# Create FastAPI application
app = FastAPI(title="Parcel Delivery Prediction API")
logger = logging.getLogger("parcel_api")
logger.setLevel(logging.INFO)

handler = logging.StreamHandler()
handler.setFormatter(
    logging.Formatter('%(message)s')
)

logger.addHandler(handler)

# Load the champion model
model = mlflow.pyfunc.load_model("models/champion")


# Define the input data format
class ParcelData(BaseModel):
    distance_km: float
    weight_kg: float = Field(..., ge=0)
    hub_backlog: int = Field(..., le=9000)
    pin_code_tier: int
    declared_value_rs: float
    transfers: int
    service: Literal["standard", "express", "economy"]
    destination: Literal["Tier-2", "Rural", "Metro"]


# Home endpoint
@app.get("/")
def home():
    return {"message": "Parcel Delivery Prediction API is running"}


# Health check endpoint
@app.get("/health")
def health():
    return {"status": "ok"}


# Prediction endpoint
@app.post("/predict")
def predict_delivery(data: ParcelData):

    input_data = pd.DataFrame([data.model_dump()])

    prediction = model.predict(input_data)

    logger.info(json.dumps({
        "event": "prediction_created",
        "predicted_delivery_days": round(float(prediction[0]), 2)
    }))

    return {
        "predicted_delivery_days": round(float(prediction[0]), 2)
    }

