import pandas as pd
import numpy as np

from mp043.cleaning import clean_data


FEATURES = [
    "distance_km",
    "weight_kg",
    "hub_backlog",
    "pin_code_tier",
    "declared_value_rs",
    "transfers",
]


def calculate_psi(reference, current, bins=10):

    reference = reference.dropna()
    current = current.dropna()

    edges = np.quantile(
        reference,
        np.linspace(0, 1, bins + 1)
    )

    edges = np.unique(edges)

    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts = np.histogram(reference, bins=edges)[0]
    cur_counts = np.histogram(current, bins=edges)[0]

    ref_pct = ref_counts / len(reference)
    cur_pct = cur_counts / len(current)

    ref_pct = np.clip(ref_pct, 0.0001, None)
    cur_pct = np.clip(cur_pct, 0.0001, None)

    psi = np.sum(
        (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
    )

    return float(psi)


def main():

    train = pd.read_csv("data/raw/train.csv")
    later = pd.read_csv("data/raw/later.csv")

    train["distance_km"] = train["distance_km"].astype(float)
    later["distance_km"] = later["distance_km"].astype(float)

    train = clean_data(train)
    later = clean_data(later)

    results = {}

    for feature in FEATURES:

        psi = calculate_psi(
            train[feature],
            later[feature]
        )

        results[feature] = psi

        print(f"{feature}: PSI = {psi:.4f}")

    most_drifted = max(results, key=results.get)

    print("\nMost drifted feature:", most_drifted)

    report = pd.DataFrame(
        list(results.items()),
        columns=["feature", "psi"]
    )

    report.to_csv(
        "reports/drift_report.csv",
        index=False
    )

    print("\nDrift report saved to reports/drift_report.csv")


if __name__ == "__main__":
    main()
