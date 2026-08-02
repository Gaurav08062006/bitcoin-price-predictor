import pandas as pd
import sqlite3
from pathlib import Path

script_dir = Path(__file__).resolve().parent
csv_path = script_dir / "Data" / "bitcoin_features.csv"
db_path = script_dir / "Data" / "bitcoin.db"

# Load your existing cleaned/feature data
df = pd.read_csv(csv_path, parse_dates=["Date"])

# Create a SQL database and load the data into a table
conn = sqlite3.connect(db_path)
df.to_sql("bitcoin_prices", conn, if_exists="replace", index=False)

print(f"Loaded {len(df)} rows into SQL database at {db_path}")

conn.close()