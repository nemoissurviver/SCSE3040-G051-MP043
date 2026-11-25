
import pandas as pd
import yaml
import hashlib
import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


# Load project settings
with open("params.yaml", "r") as file:
    config = yaml.safe_load(file)


# Load cleaned training data
df = pd.read_csv(config["data"]["train_path"])

features = config["features"]
target = config["data"]["target"]

X = df[features]
y = df[target]


# Identify numerical and categorical columns
categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_features = [
    col for col in features if col not in categorical_features
]


# Prepare preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ]
)


# Split data into training and validation sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=config["training"]["test_size"],
    random_state=config["training"]["random_state"]
)


# Calculate SHA-256 of original training file
with open("data/raw/train.csv", "rb") as file:
    data_hash = hashlib.sha256(file.read()).hexdigest()


# Configure MLflow
mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])

mlflow.set_experiment(
    config["mlflow"]["experiment_name"]
)


best_mae = float("inf")
best_run_id = None


# Train all three model configurations
for model_config in config["models"]:

    model_name = model_config["name"]

    print("\nTraining:", model_name)

    regressor = RandomForestRegressor(
        n_estimators=model_config["n_estimators"],
        max_depth=model_config["max_depth"],
        random_state=config["training"]["random_state"],
        n_jobs=-1
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", regressor)
        ]
    )

    with mlflow.start_run(run_name=model_name):

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)

        # Log parameters and results
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("data_sha256", data_hash)

        mlflow.log_params({
            "n_estimators": model_config["n_estimators"],
            "max_depth": model_config["max_depth"],
            "random_state": config["training"]["random_state"]
        })

        mlflow.log_metric("mae_validation", mae)

        # Save model in MLflow
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            serialization_format="cloudpickle"
        )

        run_id = mlflow.active_run().info.run_id

        print("MAE:", mae)
        print("Run ID:", run_id)

        # Find the best model
        if mae < best_mae:
            best_mae = mae
            best_run_id = run_id


# Register the best model
model_registry_name = "MP043_Parcel_Delivery_Model"

model_uri = f"runs:/{best_run_id}/model"

registered_model = mlflow.register_model(
    model_uri=model_uri,
    name=model_registry_name
)


# Assign champion alias
client = MlflowClient()

client.set_registered_model_alias(
    model_registry_name,
    "champion",
    registered_model.version
)


print("\nTraining completed!")
print("Best MAE:", best_mae)
print("Best Run ID:", best_run_id)
print("Registered Model:", model_registry_name)
print("Champion Version:", registered_model.version)
