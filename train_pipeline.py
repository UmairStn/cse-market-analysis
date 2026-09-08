# ==========================================
# DEPENDENCIES & INITIALIZATION
# ==========================================

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score, roc_curve, auc, mean_absolute_error
import matplotlib.pyplot as plt

# Market data lives in the data/ folder (gitignored, not in the repo)
DATA_DIR = "data"

# Explicit list of the 9 Colombo Stock Exchange CSV files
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

# Map your files to unique IDs so the model tracks individual asset identities
ticker_mapping = {file: idx for idx, file in enumerate(csv_files)}

print("Step 1: Processing files with binary direction targets and structural lags...")


# ==========================================
# DATA ENGINEERING & SPLITTING
# ==========================================

for file in csv_files:
    try:
        df_temp = pd.read_csv(f"{DATA_DIR}/{file}")
        df_temp['Date'] = pd.to_datetime(df_temp['Date'])
        df_temp = df_temp.sort_values('Date').reset_index(drop=True)
        
        # 1. ASSET IDENTIFICATION
        df_temp['Asset_ID'] = ticker_mapping[file]
        
        # 2. FEATURE SCALING: Convert raw prices into relative ratios
        df_temp['Open_Pct'] = df_temp['Open'] / df_temp['Close']
        df_temp['High_Pct'] = df_temp['High'] / df_temp['Close']
        df_temp['Low_Pct'] = df_temp['Low'] / df_temp['Close']
        
        # VOLUME TRANSFORM: Logarithmic scaling
        df_temp['Log_Volume'] = np.log1p(df_temp['Volume'])
        
        # 3. RSI SCALE: Convert pre-calculated 0-100 values to 0.0-1.0 decimals
        df_temp['RSI_14'] = df_temp['RSI_14'] / 100.0
        df_temp['RSI_7'] = df_temp['RSI_7'] / 100.0
        
        # 4. AUTOREGRESSIVE FEATURES: Past daily returns (Lags)
        df_temp['Current_Return'] = df_temp['Close'].pct_change()
        df_temp['Return_Lag1'] = df_temp['Current_Return'].shift(1)
        df_temp['Return_Lag2'] = df_temp['Current_Return'].shift(2)
        df_temp['Return_Lag3'] = df_temp['Current_Return'].shift(3)
        
        # 5. CLASSIFICATION TARGET: 1 if next-day return is positive, 0 if negative/flat
        next_day_return = df_temp['Close'].pct_change().shift(-1)
        df_temp['Target_Direction'] = (next_day_return > 0).astype(int)
        
        # Drop rows broken by lags and forward shifts safely
        df_temp.dropna(subset=['Open_Pct', 'High_Pct', 'Low_Pct', 'Log_Volume', 'RSI_14', 'RSI_7', 'Return_Lag1', 'Return_Lag2', 'Return_Lag3', 'Target_Direction'], inplace=True)
        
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

# Feature set including tracking features and indicators
feature_columns = [
    'Asset_ID', 'Open_Pct', 'High_Pct', 'Low_Pct', 'Log_Volume', 
    'RSI_14', 'RSI_7', 'Return_Lag1', 'Return_Lag2', 'Return_Lag3'
]

X_train, y_train = master_train[feature_columns], master_train['Target_Direction']
X_test, y_test = master_test[feature_columns], master_test['Target_Direction']


# ==========================================
# XGBOOST CLASSIFICATION TRAINING
# ==========================================

print("\nStep 2: Commencing training with regularized XGBoost Classifier...")
model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=4,              # Shallow trees prevent overfitting noisy data
    learning_rate=0.02,
    subsample=0.7,
    colsample_bytree=0.7,
    random_state=42,
    eval_metric='logloss'     # Optimized loss tracking for binary classes
)
model.fit(X_train, y_train)

# Performance Validation
predictions = model.predict(X_test)
pred_probabilities = model.predict_proba(X_test)[:, 1]  # Probabilities for the "UP" class

# Metrics Calculation
accuracy = accuracy_score(y_test, predictions) * 100
mae = mean_absolute_error(y_test, pred_probabilities)

# Generate ROC Curve metrics
fpr, tpr, _ = roc_curve(y_test, pred_probabilities)
roc_auc = auc(fpr, tpr)

print(f"\n=================== PIPELINE RESULTS ===================")
print(f"Directional Accuracy (Hit Ratio): {accuracy:.2f}%")
print(f"Mean Absolute Error (MAE):        {mae:.5f} (Probability Deviation)")
print(f"Receiver Operating Curve (AUC):   {roc_auc:.4f}")
print(f"=========================================================")

model.save_model("srilanka_stock_classifier.json")
print("-> Master pipeline model saved as 'srilanka_stock_classifier.json'")


# ==========================================
# VISUAL EVALUATION PLOT (ROC CURVE)
# ==========================================

print("\nStep 3: Generating ROC Curve evaluation graph...")

plt.figure(figsize=(8, 6))

# Plot the ROC Curve
plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC Curve (AUC = {roc_auc:.2f})')

# Plot the baseline random guess line
plt.plot([0, 1], [0, 1], color='red', linestyle='--', lw=2, label='Random Guess (AUC = 0.50)')

# Labels and styling
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.title('Model Evaluation: ROC Curve for Market Direction')
plt.xlabel('False Positive Rate (Type I Error)')
plt.ylabel('True Positive Rate (Sensitivity)')
plt.legend(loc="lower right")
plt.grid(True, linestyle=':', alpha=0.6)

# Display the graph window
plt.show()