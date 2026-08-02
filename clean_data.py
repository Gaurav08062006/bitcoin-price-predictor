import pandas as pd

from pathlib import Path

# Load the raw data
script_dir = Path(__file__).resolve().parent
csv_path = script_dir / "Data" / "bitcoin_raw.csv"

if not csv_path.exists():
    raise FileNotFoundError(
        f"Could not find data file at {csv_path!r}.\n"
        f"Current script directory: {script_dir!r}\n"
        f"Files in script directory: {[p.name for p in script_dir.iterdir()]}")

print(f"Loading data from: {csv_path}")
df = pd.read_csv(csv_path)

# Look at it before touching anything
print("BEFORE:")
print(df.head())
print(df.dtypes)

# Fix the Date column: turn text like "Aug 02, 2020" into a real date
df["Date"] = pd.to_datetime(df["Date"], format="%b %d, %Y")

print("\nAFTER fixing Date:")
print(df.head())
print(df.dtypes)

# Fix Price, Open, High, Low: remove commas and convert to numbers
price_cols = ["Price", "Open", "High", "Low"]

for col in price_cols:
    df[col] = df[col].str.replace(",", "", regex=False).astype(float)
    df[col] = df[col].round(2)   # ← new line: round to 2 decimal places

print("\nAFTER fixing price columns:")
print(df.head())
print(df.dtypes)




import numpy as np

def convert_volume(value):
    value = value.strip()
    if value == "-":
        return np.nan   # missing value, not zero
    elif value.endswith("K"):
        return float(value[:-1]) * 1_000
    elif value.endswith("M"):
        return float(value[:-1]) * 1_000_000
    elif value.endswith("B"):
        return float(value[:-1]) * 1_000_000_000
    else:
        return float(value)

df["Vol."] = df["Vol."].apply(convert_volume)
# Convert Vol. into millions for a cleaner, consistent scale
df["Vol. (M)"] = (df["Vol."] / 1_000_000).round(3)

print("\nAFTER fixing Vol.:")
print(df.head())
print(df.dtypes)

# Fix Change %: remove the % symbol and convert to number
df["Change %"] = df["Change %"].str.replace("%", "", regex=False).astype(float)

print("\nAFTER fixing Change %:")
print(df.head())
print(df.dtypes)

# Sort oldest to newest (proper time order)
df = df.sort_values("Date").reset_index(drop=True)

# Check how many missing values we have
print("\nMissing values per column:")
print(df.isnull().sum())

# Fill missing Vol. using the previous day's value (common for time-series)
df["Vol."] = df["Vol."].ffill()

print("\nAfter filling missing Vol.:")
print(df.isnull().sum())

print("\nFinal cleaned data (first 5 rows, now oldest first):")
print(df.head())

# Save cleaned data for downstream steps
out_path = script_dir / "Data" / "bitcoin_cleaned.csv"
df.to_csv(out_path, index=False)
print(f"Saved cleaned data to: {out_path}")