# ==========================================
# DEPENDENCIES & INITIALIZATION
# ==========================================

import pandas as pd
import numpy as np
import sys

# Force UTF-8 console output so emoji (UP 🟩 / DOWN 🟥) print correctly on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import xgboost as xgb

# 1. Load the pre-trained master classification weights
model = xgb.XGBClassifier()
model.load_model("srilanka_stock_classifier.json")
print("-> Master stock classifier loaded successfully.")

# Explicit asset map to match training configurations
ticker_mapping = {
    "COMB-N0000.CM": 0, "DFCC-N0000.CM": 1, "DIAL-N0000.CM": 2,
    "HAYL-N0000.CM": 3, "HNB-N0000.CM": 4, "JKH-N0000.CM": 5,
    "LIOC-N0000.CM": 6, "NDB-N0000.CM": 7, "SAMP-N0000.CM": 8
}

# 2. Input your test market snapshot data
stock_name = "JKH-N0000.CM"
today_close_price = 190.50 

# Extract Asset_ID dynamically, fallback to 0 if testing a completely new stock
asset_id = ticker_mapping.get(stock_name, 0)

raw_test_data = {
    'Open': 190.75,
    'High': 192.20,
    'Low': 189.30,
    'Volume': 1120400,
    'RSI_14': 64.20,
    'RSI_7': 68.50,
    'Return_Lag1': 0.0045,   # Yesterday's return (e.g., +0.45%)
    'Return_Lag2': -0.0012,  # 2 days ago return (e.g., -0.12%)
    'Return_Lag3': 0.0080    # 3 days ago return (e.g., +0.80%)
}

# 3. Apply identical feature scaling layers to match training matrix shapes
scaled_test_snapshot = {
    'Asset_ID': [asset_id],
    'Open_Pct': [raw_test_data['Open'] / today_close_price],
    'High_Pct': [raw_test_data['High'] / today_close_price],
    'Low_Pct': [raw_test_data['Low'] / today_close_price],
    'Log_Volume': [np.log1p(raw_test_data['Volume'])],
    'RSI_14': [raw_test_data['RSI_14'] / 100.0],  # Bounded to 0.0-1.0 decimal
    'RSI_7': [raw_test_data['RSI_7'] / 100.0],    # Bounded to 0.0-1.0 decimal
    'Return_Lag1': [raw_test_data['Return_Lag1']],
    'Return_Lag2': [raw_test_data['Return_Lag2']],
    'Return_Lag3': [raw_test_data['Return_Lag3']]
}

# Format into a clean Pandas DataFrame matching the exact classification features
feature_columns = [
    'Asset_ID', 'Open_Pct', 'High_Pct', 'Low_Pct', 'Log_Volume', 
    'RSI_14', 'RSI_7', 'Return_Lag1', 'Return_Lag2', 'Return_Lag3'
]
X_test_live = pd.DataFrame(scaled_test_snapshot)[feature_columns]

# 4. Run model inference to calculate trend vectors
binary_prediction = model.predict(X_test_live)[0]
probability_up = model.predict_proba(X_test_live)[0, 1]

# 5. Trend Formulation
trend_direction = "UP 🟩" if binary_prediction == 1 else "DOWN/FLAT 🟥"
confidence = probability_up if binary_prediction == 1 else (1.0 - probability_up)

# 6. Display clear terminal console readouts
print(f"\n=================== LIVE TEST RUN: {stock_name} ===================")
print(f"Today's Closing Benchmark: {today_close_price:.2f} LKR")
print(f"Predicted Trend Direction: {trend_direction}")
print(f"Model Signal Confidence:   {confidence * 100:.2f}%")
print(f"Raw Probability Vector:    {probability_up:.5f} (Upward Weight)")
print("====================================================================")