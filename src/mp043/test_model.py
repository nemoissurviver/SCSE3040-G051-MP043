
import mlflow
import pandas as pd

# Load the registered champion model
model = mlflow.pyfunc.load_model(
    "models:/MP043_Parcel_Delivery_Model@champion"
)

print("Model loaded successfully!")

# Create sample parcel data
sample_data = pd.DataFrame([{
    "distance_km": 250,
    "weight_kg": 2.5,
    "hub_backlog": 20,
    "pin_code_tier": 2,
    "declared_value_rs": 1500,
    "transfers": 1,
    "service": "standard",
    "destination": "Metro"
}])

# Make prediction
prediction = model.predict(sample_data)

print("Predicted delivery days:", prediction[0])
