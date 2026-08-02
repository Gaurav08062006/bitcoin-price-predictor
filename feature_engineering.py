import pandas as pd
from pathlib import Path

# Load the cleaned data (not the raw file anymore)
script_dir = Path(__file__).resolve().parent
csv_path = r"C:\Users\KIIT0001\Downloads\Real Time Predictor\Data\bitcoin_cleaned.csv"

df = pd.read_csv(csv_path, parse_dates=["Date"])

print("Loaded cleaned data:")
print(df.head())
print(df.dtypes)

# 7-day and 30-day moving averages of Price
df["MA_7"] = df["Price"].rolling(window=7).mean()
df["MA_30"] = df["Price"].rolling(window=30).mean()

print("\nAfter adding moving averages:")
print(df[["Date", "Price", "MA_7", "MA_30"]].head(35))

# Daily volatility: how much price swung between High and Low
df["Volatility"] = df["High"] - df["Low"]

print("\nAfter adding volatility:")
print(df[["Date", "High", "Low", "Volatility"]].head(10))

# Lag features: price from 1 day ago and 3 days ago
df["Price_lag1"] = df["Price"].shift(1)
df["Price_lag3"] = df["Price"].shift(3)

print("\nAfter adding lag features:")
print(df[["Date", "Price", "Price_lag1", "Price_lag3"]].head(10))

# Target: did price go UP the next day? (1 = yes, 0 = no)
df["Target"] = (df["Price"].shift(-1) > df["Price"]).astype(int)

print("\nAfter adding target:")
print(df[["Date", "Price", "Target"]].head(10))


print("\nRows before dropping NaN:", len(df))

# Drop any row that has a missing value in ANY column
df = df.dropna().reset_index(drop=True)

print("Rows after dropping NaN:", len(df))

print("\nFinal feature-engineered data:")
print(df.head())
print(df.dtypes)

output_path = script_dir / "Data" / "bitcoin_features.csv"
df.to_csv(output_path, index=False)
print(f"\nSaved feature-engineered data to {output_path}")