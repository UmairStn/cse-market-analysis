import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, r2_score

# Explicit filenames verified from your project directory image
csv_files = [
    "COMB-N0000.CM.csv",
    "DFCC-N0000.CM.csv",
    "DIAL-N0000.CM.csv",
    "HAYL-N0000.CM.csv",
    "HNB-N0000.CM.csv",
    "JKH-N0000.CM.csv",
    "LIOC-N0000.CM.csv",
    "NDB-N0000.CM.csv",
    "SAMP-N0000.CM.csv"
]

train_dfs = []
test_dfs = []

print("Step 1: Processing files with relative scaling and chronological splitting...")

for file in csv_files:
    try:
        df_temp = pd.read_csv(file)
        df_temp['Date'] = pd.to_datetime(df_temp['Date'])
        df_temp = df_temp.sort_values('Date').reset_index(drop=True)
        
        # FEATURE SCALING: Convert raw prices into relative ratios
        df_temp['Open_Pct'] = df_temp['Open'] / df_temp['Close']
        df_temp['High_Pct'] = df_temp['High'] / df_temp['Close']
        df_temp['Low_Pct'] = df_temp['Low'] / df_temp['Close']
        
        # VOLUME TRANSFORM: Logarithmic scaling
        df_temp['Log_Volume'] = np.log1p(df_temp['Volume'])
        
        # INDICATOR STANDARD SCALE: Scale your RSI columns from 0-100 down to 0.0-1.0 
        # This matches the mathematical bounds of your price ratios perfectly
        df_temp['RSI_14'] = df_temp['RSI_14'] / 100.0
        df_temp['RSI_7'] = df_temp['RSI_7'] / 100.0
        
        # TARGET ENGINEERING: Next-day percentage return
        df_temp['Target_Return'] = df_temp['Close'].pct_change().shift(-1)
        
        # Clean up any NaN values created by shifting or historical lookback bounds safely
        df_temp.dropna(subset=['Open_Pct', 'High_Pct', 'Low_Pct', 'Log_Volume', 'RSI_14', 'RSI_7', 'Target_Return'], inplace=True)
        
        # ISOLATED SPLIT: Prevents cross-asset timeline leakage
        split_row = int(len(df_temp) * 0.8)
        train_dfs.append(df_temp.iloc[:split_row])
        test_dfs.append(df_temp.iloc[split_row:])
        print(f"-> Successfully processed: {file}")
        
    except Exception as e:
        print(f"Skipping file {file} due to processing error: {e}")

# Build comprehensive training and validation blocks
master_train = pd.concat(train_dfs, ignore_index=True).sort_values('Date').reset_index(drop=True)
master_test = pd.concat(test_dfs, ignore_index=True).sort_values('Date').reset_index(drop=True)

feature_columns = ['Open_Pct', 'High_Pct', 'Low_Pct', 'Log_Volume', 'RSI_14', 'RSI_7']

X_train, y_train = master_train[feature_columns], master_train['Target_Return']
X_test, y_test = master_test[feature_columns], master_test['Target_Return']

print("\nStep 2: Commencing training with regularized XGBoost architecture...")
model = xgb.XGBRegressor(
    n_estimators=150,
    max_depth=5,            # Adjusted to 5 layers to control noise over-fitting slightly better
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
model.fit(X_train, y_train)

# Performance Validation
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print(f"\n=================== PIPELINE RESULTS ===================")
print(f"Mean Absolute Error (MAE): {mae:.5f} (Decimal Return)")
print(f"R-Squared (R2) Score:      {r2:.4f}")
print(f"=========================================================")

model.save_model("srilanka_stock_model.json")
print("-> Master pipeline model saved as 'srilanka_stock_model.json'")