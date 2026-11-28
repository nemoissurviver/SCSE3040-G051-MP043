
import logging
import time

from fastapi import FastAPI, HTTPException, Request
from pythonjsonlogger.json import JsonFormatter

from app.schemas import ParcelPredictionRequest
from app.model_loader import predict_delivery_days, load_model


# --------------------------------------------------
# 1. Configure structured JSON logging
# --------------------------------------------------

handler = logging.StreamHandler()

formatter = JsonFormatter(
    "%(asctime)s %(levelname)s %(name)s %(message)s"
)

handler.setFormatter(formatter)

root_logger = logging.getLogger()
root_logger.setLevel(logging.INFO)
root_logger.handlers.clear()
root_logger.addHandler(handler)

logger = logging.getLogger("mp043_api")


# --------------------------------------------------
# 2. Create FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="MP043 Parcel Delivery Prediction API",
    description="Predict parcel delivery time using a trained ML model.",
    version="1.0.0",
)


# --------------------------------------------------
# 3. Load model when application starts
# --------------------------------------------------

@app.on_event("startup")
def startup_event():
    try:
        load_model()
        logger.info("Champion model loaded successfully")
    except Exception:
        logger.exception("Failed to load champion model")
        raise


# --------------------------------------------------
# 4. Request monitoring middleware
# --------------------------------------------------

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.perf_counter()

    try:
        response = await call_next(request)

        duration = round(
            (time.perf_counter() - start_time) * 1000, 2
        )

        logger.info(
            "HTTP request completed",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration,
            },
        )

        return response

    except Exception:
        logger.exception(
            "HTTP request failed",
            extra={
                "method": request.method,
                "path": request.url.path,
            },
        )
        raise


# --------------------------------------------------
# 5. Home endpoint
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "MP043 Parcel Delivery Prediction API is running"
    }


# --------------------------------------------------
# 6. Health endpoint
# --------------------------------------------------

@app.get("/health")
def health():
    try:
        load_model()

        return {
            "status": "healthy",
            "model": "loaded",
        }

    except Exception:
        logger.exception("Health check failed")

        raise HTTPException(
            status_code=503,
            detail="Model is not available",
        )


# --------------------------------------------------
# 7. Prediction endpoint
# --------------------------------------------------

@app.post("/predict")
def predict_parcel(request: ParcelPredictionRequest):

    try:
        input_data = request.model_dump()

        prediction = predict_delivery_days(input_data)

        logger.info(
            "Prediction generated successfully",
            extra={
                "predicted_delivery_days": round(prediction, 2),
                "destination": request.destination,
            },
        )

        return {
            "predicted_delivery_days": round(prediction, 2),
            "unit": "days",
        }

    except Exception:
        logger.exception("Prediction generation failed")

        raise HTTPException(
            status_code=500,
            detail="Prediction could not be generated.",
        )
