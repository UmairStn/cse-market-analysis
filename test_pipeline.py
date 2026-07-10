import pandas as pd
import numpy as np
import xgboost as xgb

# 1. Load the pre-trained master model weights
model = xgb.XGBRegressor()
model.load_model("srilanka_stock_model.json")
print("-> Master stock model loaded successfully.")

# 2. Input your test market snapshot data
# (Replace these placeholders with real daily numbers of the stock you want to test)
stock_name = "JKH-N0000.CM"
today_close_price = 190.50  # Baseline price to reverse-scale tomorrow's forecast

raw_test_data = {
    'Open': 190.75,
    'High': 192.20,
    'Low': 189.30,
    'Volume': 1120400,
    'RSI_14': 64.20,
    'RSI_7': 68.50
}

# 3. Apply identical feature scaling layers to match training matrix shapes
scaled_test_snapshot = {
    'Open_Pct': [raw_test_data['Open'] / today_close_price],
    'High_Pct': [raw_test_data['High'] / today_close_price],
    'Low_Pct': [raw_test_data['Low'] / today_close_price],
    'Log_Volume': [np.log1p(raw_test_data['Volume'])],
    'RSI_14': [raw_test_data['RSI_14']],
    'RSI_7': [raw_test_data['RSI_7']]
}

# Format into a clean Pandas DataFrame matching the exact training columns
feature_columns = ['Open_Pct', 'High_Pct', 'Low_Pct', 'Log_Volume', 'RSI_14', 'RSI_7']
X_test_live = pd.DataFrame(scaled_test_snapshot)[feature_columns]

# 4. Run model inference to get the predicted decimal return
predicted_return = model.predict(X_test_live)[0]

# 5. Reverse scale math: convert decimal percentage return back into raw target price
tomorrow_predicted_price = today_close_price * (1 + predicted_return)
price_change = tomorrow_predicted_price - today_close_price
trend_direction = "UP 🟩" if predicted_return > 0 else "DOWN 🟥"

# 6. Display clear terminal console readouts
print(f"\n=================== LIVE TEST RUN: {stock_name} ===================")
print(f"Today's Closing Benchmark: {today_close_price:.2f} LKR")
print(f"Predicted Trend Direction: {trend_direction}")
print(f"Expected Return Movement:  {predicted_return * 100:+.2f}% ({price_change:+.2f} LKR)")
print(f"Target Price Forecast:     {tomorrow_predicted_price:.2f} LKR")
print("====================================================================")