
from app.model_loader import load_model, predict_delivery_days


# Test 1: Load the trained model
model = load_model()

print("\nModel loading test: PASSED")
print("Model type:", type(model))


# Test 2: Make a sample prediction
sample_parcel = {
    "distance_km": 120.5,
    "weight_kg": 2.5,
    "hub_backlog": 1500,
    "pin_code_tier": 1,
    "declared_value_rs": 2500,
    "transfers": 2,
    "service": "Express",
    "destination": "Indore",
}

prediction = predict_delivery_days(sample_parcel)

print("\nPrediction test: PASSED")
print("Predicted delivery days:", prediction)
