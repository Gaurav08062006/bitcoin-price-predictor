import pandas as pd
from pathlib import Path

script_dir = Path(__file__).resolve().parent
csv_path = script_dir / "Data" / "bitcoin_features.csv"

df = pd.read_csv(csv_path, parse_dates=["Date"])

print("Loaded data:", df.shape)
print(df.columns.tolist())

feature_cols = ["MA_7", "MA_30", "Volatility", "Price_lag1", "Price_lag3", "Vol. (M)", "Change %"]
target_col = "Target"

X = df[feature_cols]
y = df[target_col]

print("\nFeatures (X):")
print(X.head())
print("\nTarget (y):")
print(y.head())


# Split by time: first 80% for training, last 20% for testing
split_index = int(len(df) * 0.8)

X_train = X[:split_index]
X_test = X[split_index:]
y_train = y[:split_index]
y_test = y[split_index:]

print(f"\nTraining set: {len(X_train)} rows")
print(f"Testing set: {len(X_test)} rows")

print(f"\nTraining date range: {df['Date'].iloc[0]} to {df['Date'].iloc[split_index-1]}")
print(f"Testing date range: {df['Date'].iloc[split_index]} to {df['Date'].iloc[-1]}")

from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("\nModel trained successfully!")

from sklearn.metrics import accuracy_score, classification_report

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
print(f"\nAccuracy on test data: {accuracy:.2%}")

print("\nDetailed performance report:")
print(classification_report(y_test, predictions, target_names=["Down/Same", "Up"]))

import joblib

model_path = script_dir / "Data" / "bitcoin_model.pkl"
joblib.dump(model, model_path)
print(f"\nModel saved to {model_path}")