import sqlite3
import pandas as pd
from pathlib import Path

script_dir = Path(__file__).resolve().parent
db_path = script_dir / "Data" / "bitcoin.db"

conn = sqlite3.connect(db_path)

# Query 1: Highest price ever recorded
query1 = """
SELECT Date, Price
FROM bitcoin_prices
ORDER BY Price DESC
LIMIT 5
"""
print("Top 5 highest price days:")
print(pd.read_sql(query1, conn))

# Query 2: Average price per year
query2 = """
SELECT strftime('%Y', Date) AS Year, ROUND(AVG(Price), 2) AS Avg_Price
FROM bitcoin_prices
GROUP BY Year
ORDER BY Year
"""
print("\nAverage price per year:")
print(pd.read_sql(query2, conn))

# Query 3: Most volatile days
query3 = """
SELECT Date, Price, Volatility
FROM bitcoin_prices
ORDER BY Volatility DESC
LIMIT 5
"""
print("\nTop 5 most volatile days:")
print(pd.read_sql(query3, conn))

conn.close()