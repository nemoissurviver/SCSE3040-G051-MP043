import pandas as pd


# Load the original training data
df = pd.read_csv("data/raw/train.csv")
holdout = pd.read_csv("data/raw/holdout_features.csv")
later = pd.read_csv("data/raw/later.csv")


print("TRAIN SHAPE:")
print(df.shape)

print("\nTRAIN COLUMNS:")
print(df.columns.tolist())

print("\nFIRST 5 ROWS:")
print(df.head())

print("\nDATA TYPES:")
print(df.dtypes)

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nDUPLICATE ROWS:")
print(df.duplicated().sum())

print("\nUNIQUE VALUES:")
for column in df.columns:
    print(f"\n{column}:")
    print(df[column].value_counts(dropna=False).head(20))

print("\nHOLDOUT COLUMNS:")
print(holdout.columns.tolist())

print("\nLATER SHAPE:")
print(later.shape)