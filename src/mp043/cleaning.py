
import pandas as pd


def clean_data(df):
    # 1. Remove duplicate rows
    df = df.drop_duplicates().copy()

    # 2. Correct distance for Metro destination
    metro_rows = df["destination"] == "Metro"

    df.loc[metro_rows, "distance_km"] = (
        df.loc[metro_rows, "distance_km"] / 1000
    )

    # 3. Replace sentinel value 999 with missing value
    df["pin_code_tier"] = df["pin_code_tier"].replace(999, pd.NA)

    # 4. Fill missing PIN code tier with the most common value
    most_common_tier = df["pin_code_tier"].mode()[0]
    df["pin_code_tier"] = (
    df["pin_code_tier"]
    .fillna(int(most_common_tier))
    .astype("int64")
)

    # 5. Remove the leaking column
    df = df.drop(columns=["days_from_tracking_page"], errors="ignore")

    return df


if __name__ == "__main__":

    # Load original training data
    df = pd.read_csv("data/raw/train.csv")

    print("Original shape:", df.shape)

    # Clean the data
    cleaned_df = clean_data(df)

    print("Cleaned shape:", cleaned_df.shape)

    print("\nMissing values:")
    print(cleaned_df.isnull().sum())

    print("\nDuplicate rows:")
    print(cleaned_df.duplicated().sum())

    # Save cleaned data separately
    cleaned_df.to_csv("data/cleaned_train.csv", index=False)

    print("\nCleaned dataset saved successfully!")
