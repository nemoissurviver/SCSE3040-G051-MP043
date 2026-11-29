import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from mp043.cleaning import clean_data


FEATURES = [
    "distance_km",
    "weight_kg",
    "hub_backlog",
    "pin_code_tier",
    "declared_value_rs",
    "transfers",
    "service",
    "destination",
]

NUMERIC = [
    "distance_km",
    "weight_kg",
    "hub_backlog",
    "pin_code_tier",
    "declared_value_rs",
    "transfers",
]

CATEGORICAL = ["service", "destination"]


def create_model():

    preprocessor = ColumnTransformer([
        ("num", "passthrough", NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            random_state=42
        ))
    ])


def main():

    train = pd.read_csv("data/raw/train.csv")
    later = pd.read_csv("data/raw/later.csv")

    train["distance_km"] = train["distance_km"].astype(float)
    later["distance_km"] = later["distance_km"].astype(float)

    train = clean_data(train)
    later = clean_data(later)

    X_train = train[FEATURES]
    y_train = train["delivery_days"]

    X_later = later[FEATURES]
    y_later = later["delivery_days"]

    X_later_train, X_test, y_later_train, y_test = train_test_split(
        X_later,
        y_later,
        test_size=0.2,
        random_state=42
    )

    # Baseline model: original training data only
    baseline = create_model()
    baseline.fit(X_train, y_train)

    baseline_predictions = baseline.predict(X_test)
    baseline_mae = mean_absolute_error(
        y_test, baseline_predictions
    )

    # Retrained model: original + newer training data
    combined_X = pd.concat(
        [X_train, X_later_train],
        ignore_index=True
    )

    combined_y = pd.concat(
        [y_train, y_later_train],
        ignore_index=True
    )

    retrained = create_model()
    retrained.fit(combined_X, combined_y)

    retrained_predictions = retrained.predict(X_test)
    retrained_mae = mean_absolute_error(
        y_test, retrained_predictions
    )

    print("\nRetraining Results")
    print("---------------------------")
    print(f"Baseline MAE:  {baseline_mae:.4f}")
    print(f"Retrained MAE: {retrained_mae:.4f}")

    if retrained_mae < baseline_mae:
        print("Result: Retraining improved performance.")
    elif retrained_mae > baseline_mae:
        print("Result: Retraining reduced performance.")
    else:
        print("Result: No change in performance.")

    report = pd.DataFrame({
        "model": ["Baseline", "Retrained"],
        "mae": [baseline_mae, retrained_mae]
    })

    report.to_csv(
        "reports/retraining_report.csv",
        index=False
    )

    print("\nReport saved to reports/retraining_report.csv")


if __name__ == "__main__":
    main()