import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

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


def main():

    train = pd.read_csv("data/raw/train.csv")
    later = pd.read_csv("data/raw/later.csv")

    train["distance_km"] = train["distance_km"].astype(float)
    later["distance_km"] = later["distance_km"].astype(float)

    train = clean_data(train)
    later = clean_data(later)

    X_train = train[FEATURES]
    y_train = train["delivery_days"]

    X_test = later[FEATURES]
    y_test = later["delivery_days"]

    preprocessor = ColumnTransformer([
        ("num", "passthrough", NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    later["predicted_delivery_days"] = predictions
    later["absolute_error"] = abs(
        later["delivery_days"] - later["predicted_delivery_days"]
    )

    fairness_report = later.groupby("destination").agg(
        sample_count=("absolute_error", "count"),
        mean_absolute_error=("absolute_error", "mean")
    ).reset_index()

    fairness_report.to_csv(
        "reports/fairness_report.csv",
        index=False
    )

    print("\nDestination-wise fairness evaluation:")
    print(fairness_report)

    worst_group = fairness_report.loc[
        fairness_report["mean_absolute_error"].idxmax()
    ]

    print("\nHighest error destination:", worst_group["destination"])
    print("MAE:", round(worst_group["mean_absolute_error"], 4))

    print("\nFairness report saved to reports/fairness_report.csv")


if __name__ == "__main__":
    main()