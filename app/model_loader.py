
from pathlib import Path
from functools import lru_cache

import mlflow.sklearn
import pandas as pd


# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Location of the trained MLflow model
MODEL_PATH = BASE_DIR / "models" / "champion"

# Features must match the training configuration and order
FEATURE_COLUMNS = [
    "distance_km",
    "weight_kg",
    "hub_backlog",
    "pin_code_tier",
    "declared_value_rs",
    "transfers",
    "service",
    "destination",
]


@lru_cache(maxsize=1)
def load_model():
    """
    Load the trained champion model from the local MLflow artifact.
    The model is loaded only once and reused for future predictions.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model directory not found: {MODEL_PATH}"
        )

    if not (MODEL_PATH / "MLmodel").exists():
        raise FileNotFoundError(
            f"MLmodel configuration not found in: {MODEL_PATH}"
        )

    print(f"Loading trained model from: {MODEL_PATH}")

    model = mlflow.sklearn.load_model(str(MODEL_PATH))

    print("Champion model loaded successfully.")

    return model


def predict_delivery_days(input_data: dict) -> float:
    """
    Generate a delivery-days prediction for one parcel.

    Args:
        input_data: Dictionary containing all eight model features.

    Returns:
        Predicted delivery days as a float.
    """

    missing_features = [
        feature
        for feature in FEATURE_COLUMNS
        if feature not in input_data
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # Create a DataFrame with the exact feature names and order
    input_df = pd.DataFrame(
        [
            {
                feature: input_data[feature]
                for feature in FEATURE_COLUMNS
            }
        ]
    )

    model = load_model()

    prediction = model.predict(input_df)

    return float(prediction[0])
