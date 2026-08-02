import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Bitcoin Price Dashboard", layout="wide")
st.title("Bitcoin Price Analysis Dashboard")

script_dir = Path(__file__).resolve().parent
csv_path = script_dir / "Data" / "bitcoin_features.csv"
model_path = script_dir / "Data" / "bitcoin_model.pkl"

df = pd.read_csv(csv_path, parse_dates=["Date"])
model = joblib.load(model_path)

feature_cols = ["MA_7", "MA_30", "Volatility", "Price_lag1", "Price_lag3", "Vol. (M)", "Change %"]

# --- Price + Moving Averages Chart ---
st.subheader("Price Trend with Moving Averages")
price_chart = df.set_index("Date")[["Price", "MA_7", "MA_30"]]
st.line_chart(price_chart, x_label="Date", y_label="Price (USD)")

# --- Volatility Chart ---
st.subheader("Daily Volatility")
volatility_chart = df.set_index("Date")[["Volatility"]]
st.line_chart(volatility_chart, x_label="Date", y_label="Volatility (High - Low, USD)")


# --- Volume Chart ---
st.subheader("Trading Volume (Millions)")
volume_chart = df.set_index("Date")[["Vol. (M)"]].rename(columns={"Vol. (M)": "Volume_Millions"})
st.line_chart(volume_chart, x_label="Date", y_label="Volume (Millions)")


# --- Raw data table ---
with st.expander("View underlying data"):
    st.dataframe(df.tail(50))


# --- Model: create Predicted column for ALL rows ---
df["Predicted"] = model.predict(df[feature_cols])


# --- Next-day prediction ---
st.subheader("Model Prediction")
latest_row = df.iloc[-1]
latest_features = latest_row[feature_cols].values.reshape(1, -1)
next_prediction = model.predict(latest_features)[0]
direction = "UP" if next_prediction == 1 else "DOWN"
st.write(f"Based on the most recent data ({latest_row['Date'].date()}), the model predicts the price will go **{direction}** next.")


# --- Model accuracy over time (rolling) ---
st.subheader("Model Accuracy Over Time")


df["Correct"] = (df["Predicted"] == df["Target"]).astype(int)
df["Rolling_Accuracy"] = df["Correct"].rolling(window=30).mean() * 100


accuracy_chart = df.set_index("Date")[["Rolling_Accuracy"]].dropna()
st.line_chart(accuracy_chart, x_label="Date", y_label="Rolling Accuracy (%)") 


st.caption("30-day rolling accuracy (%) — shows whether the model performs better or worse during different market periods.")


# --- Recent predictions table ---
st.subheader("Recent Predictions vs Actual")


recent = df[["Date", "Price", "Predicted", "Target", "Correct"]].tail(15).copy()
recent["Predicted"] = recent["Predicted"].map({1: "UP", 0: "DOWN"})
recent["Target"] = recent["Target"].map({1: "UP", 0: "DOWN"})
recent["Correct"] = recent["Correct"].map({1: "Correct", 0: "Incorrect"})
recent["Date"] = recent["Date"].dt.strftime("%Y-%m-%d")


recent = recent.reset_index(drop=True)


st.dataframe(recent, use_container_width=True, hide_index=True)

# --- Feature Correlation Heatmap ---
st.subheader("Feature Correlation Heatmap")

corr_features = ["Price", "MA_7", "MA_30", "Volatility", "Price_lag1", "Price_lag3", "Vol. (M)", "Change %"]
corr_matrix = df[corr_features].corr()

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
st.pyplot(fig)

st.caption("Shows how strongly each feature relates to the others — helps explain which features are most useful to the model.")