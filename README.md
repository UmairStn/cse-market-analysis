# CSE Stock Modeling

A clean, multi-asset data engineering pipeline designed to process historical equity data from the Colombo Stock Exchange (CSE) and predict next-day market **direction** (UP or DOWN/FLAT) using an XGBoost **classifier**.

Instead of training directly on raw nominal price scales, this architecture relies entirely on stationary relative price percentages, compressed log volume, and autoregressive return lags to capture underlying market momentum safely — without scale bias or data leakage.

> **Note:** This project was migrated from an XGBoost *regressor* (predicting next-day % return) to an XGBoost *classifier* (predicting next-day direction). The old regressor scripts are preserved in [`archive/`](#-archive).

---

## 📁 Repository Structure

```
main-script/
├── train_pipeline.py            # Production training pipeline (XGBoost classifier)
├── test_pipeline.py             # Inference script — loads model & predicts next-day direction
├── srilanka_stock_classifier.json  # Trained XGBoost classifier weights
├── data/                        # 9 historical stock CSV files (CSE data) — gitignored
├── archive/                     # Superseded regressor pipeline versions (not in git)
├── .gitignore
└── README.md                    # This file
```

| File | Purpose |
|---|---|
| `train_pipeline.py` | Main production training pipeline. Ingests all 9 CSV files, engineers relative-price features and return lags, splits chronologically (80/20) per stock, trains an XGBoost classifier, evaluates directional accuracy / ROC AUC, and saves the model. |
| `test_pipeline.py` | Live inference script. Loads the saved classifier, applies the same feature transformations to a single day's market snapshot, and forecasts the next-day trend direction with a confidence score. |
| `archive/` | Older pipeline iterations (regressor-based, verbose teaching version) kept for reference. Not tracked by git. |

---

## ⚙️ Core Data Engineering Formulas

To avoid scale distortion across different stock prices, the pipeline automatically strips out raw prices and transforms data points on every single day using these operations:

| Transformation | Formula | Purpose |
|---|---|---|
| **Asset Identification** | `Asset_ID = ticker index (0–8)` | Lets the model learn per-stock behavioral patterns |
| **Open Price Ratio** | `Open_Pct = Open / Close` | Strips rupee scale; values centered near 1.0 |
| **High Price Ratio** | `High_Pct = High / Close` | Bounded feature for intraday range |
| **Low Price Ratio** | `Low_Pct = Low / Close` | Bounded feature for intraday range |
| **Volume Compression** | `Log_Volume = ln(Volume + 1)` | Tames extreme volume spikes |
| **RSI Normalization** | `RSI = RSI / 100` | Scales 0–100 indicator to 0.0–1.0 |
| **Autoregressive Lags** | `Return_LagN = Close.pct_change().shift(N)` | Past 1/2/3-day returns feed momentum into the model |
| **Direction Target** | `Target_Direction = 1 if next-day return > 0 else 0` | Binary classification label (UP vs DOWN/FLAT) |

---

## 🚀 Setup & Installation

### 1. Prerequisites

- **Python 3.8+** installed on your system
- **9 historical CSV files** from the Colombo Stock Exchange placed in the `data/` folder (see [Data Format](#-data-format) below). This folder is **gitignored** — after cloning the repo you must add the CSVs yourself.

### 2. Create a Virtual Environment (Recommended)

```bash
# Open a terminal in the project directory
cd "c:\NIBMhnd\ML\project\main-script"

# Create a virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\Activate
# On macOS / Linux:
# source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install pandas numpy xgboost scikit-learn matplotlib
```

> Optionally, create a `requirements.txt` for reproducibility:
> ```bash
> pip freeze > requirements.txt
> ```

---

## 📊 Data Format

Each CSV file must contain the following columns (dates must be parseable by pandas):

| Column | Description |
|---|---|
| `Date` | Trading date (e.g., `2015-01-02`) |
| `Open` | Opening price (LKR) |
| `High` | Highest price of the day (LKR) |
| `Low` | Lowest price of the day (LKR) |
| `Close` | Closing price (LKR) |
| `Volume` | Number of shares traded |
| `RSI_14` | 14-period RSI (0–100 scale) |
| `RSI_7` | 7-period RSI (0–100 scale) |

**Supported stock symbols** (place all in the `data/` folder):

```
COMB-N0000.CM.csv    DFCC-N0000.CM.csv    DIAL-N0000.CM.csv
HAYL-N0000.CM.csv    HNB-N0000.CM.csv     JKH-N0000.CM.csv
LIOC-N0000.CM.csv    NDB-N0000.CM.csv     SAMP-N0000.CM.csv
```

---

## 🚀 How to Run

### Train the Model

Run the main training pipeline to process all 9 stocks, train the XGBoost classifier, and save the weights:

```bash
python train_pipeline.py
```

**What happens step-by-step:**

1. Each CSV is loaded, sorted by date, and feature-engineered (price ratios, log volume, RSI scaling, Asset ID, 3 return lags).
2. The next-day **direction label** (`Target_Direction`: 1 = UP, 0 = DOWN/FLAT) is computed.
3. Each stock is split chronologically: **80% training / 20% testing** (per stock, to prevent cross-asset timeline leakage).
4. All training splits are concatenated into one master set; same for testing.
5. An XGBoost **classifier** is trained with regularization (shallow trees, subsampling) using log loss.
6. The model is evaluated on the held-out 20% and prints **directional accuracy**, **MAE** (probability deviation), and **ROC AUC**, then displays the ROC curve plot.
7. The trained model is saved to `srilanka_stock_classifier.json`.

**Expected terminal output:**
```
Step 1: Processing files with binary direction targets and structural lags...
-> Successfully processed: COMB-N0000.CM.csv
-> Successfully processed: DFCC-N0000.CM.csv
... (all 9 files)

Step 2: Commencing training with regularized XGBoost Classifier...

=================== PIPELINE RESULTS ===================
Directional Accuracy (Hit Ratio): 58.30%
Mean Absolute Error (MAE):        0.47459 (Probability Deviation)
Receiver Operating Curve (AUC):   0.5863
=========================================================
-> Master pipeline model saved as 'srilanka_stock_classifier.json'

Step 3: Generating ROC Curve evaluation graph...
```

### Run Inference (Test)

After training, predict the next day's trend direction for any stock:

```bash
python test_pipeline.py
```

**Before running**, edit `test_pipeline.py` to set your test values (note the return lags — yesterday's and the prior two days' returns):

```python
stock_name = "JKH-N0000.CM"          # Ticker to test
today_close_price = 190.50           # Today's actual closing price (LKR)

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
```

**Expected output:**
```
-> Master stock classifier loaded successfully.

=================== LIVE TEST RUN: JKH-N0000.CM ===================
Today's Closing Benchmark: 190.50 LKR
Predicted Trend Direction: DOWN/FLAT 🟥
Model Signal Confidence:   59.34%
Raw Probability Vector:    0.40659 (Upward Weight)
====================================================================
```

---

## 🧪 Performance Metrics

After training, the pipeline reports three key metrics:

- **Directional Accuracy (Hit Ratio)** — the percentage of test days where the predicted direction (UP vs DOWN/FLAT) matched reality. Anything above ~50% beats a coin flip.
- **MAE (Probability Deviation)** — the average distance between the model's predicted UP-probability and the true 0/1 label.
- **ROC AUC** — how well the model ranks UP days above DOWN days across all decision thresholds (0.50 = random, 1.00 = perfect).

A ROC curve plot is also generated comparing the model against a random-guess baseline.

---

## 📦 Output Artifacts

| File | Description |
|---|---|
| `srilanka_stock_classifier.json` | Serialized XGBoost classifier weights. Loaded by `test_pipeline.py` for inference. |

---

## 🗄️ Archive

Older pipeline iterations are kept in `archive/` for reference (gitignored, local only):

| File | What it was |
|---|---|
| `archive/train_pipeline2_regressor_verbose.py` | The original XGBoost **regressor** pipeline (predicted next-day % return) with verbose line-by-line teaching comments. |
| `archive/train_pipeline3_regressor_experiment.py` | A regressor experiment (6 features, no lags). |

---

## 🧹 Cleaning Up

To reset the project (e.g., retrain from scratch):

```bash
# Remove the trained model
rm srilanka_stock_classifier.json

# (Optional) Remove the virtual environment
rm -rf venv
```
