# CSE Stock Modeling

A clean, multi-asset data engineering pipeline designed to process historical equity data from the Colombo Stock Exchange (CSE) and model trajectory trends using XGBoost.

Instead of training directly on raw nominal price scales, this architecture relies entirely on stationary relative price percentages and compressed log volume to capture underlying market momentum safely without scale bias or data leakage.

---

## 📁 Repository Structure

```
main-script/
├── train_pipeline.py       # Production training pipeline (concise)
├── train_pipeline2.py      # Training pipeline with verbose comments
├── train_pipeline copy.py  # Backup copy of the training pipeline
├── test_pipeline.py        # Inference script — loads model & predicts next-day price
├── srilanka_stock_model.json  # Trained XGBoost model weights
├── *.csv                   # 9 historical stock CSV files (CSE data)
├── .gitignore              # Ignores train_pipeline2.py
└── README.md               # This file
```

| File | Purpose |
|---|---|
| `train_pipeline.py` | Main production training pipeline. Ingests all 9 CSV files, engineers relative-price features, splits chronologically (80/20), trains an XGBoost regressor, and saves the model. |
| `train_pipeline2.py` | Identical logic to `train_pipeline.py` but with verbose inline explanations — useful for learning or teaching. |
| `test_pipeline.py` | Live inference script. Loads the saved model, applies the same feature transformations to a single day's market snapshot, and forecasts the next closing price in LKR. |

---

## ⚙️ Core Data Engineering Formulas

To avoid scale distortion across different stock prices, the pipeline automatically strips out raw prices and transforms data points on every single day using these operations:

| Transformation | Formula | Purpose |
|---|---|---|
| **Open Price Ratio** | `Open_Pct = Open / Close` | Strips rupee scale; values centered near 1.0 |
| **High Price Ratio** | `High_Pct = High / Close` | Bounded feature for intraday range |
| **Low Price Ratio** | `Low_Pct = Low / Close` | Bounded feature for intraday range |
| **Volume Compression** | `Log_Volume = ln(Volume + 1)` | Tames extreme volume spikes |
| **RSI Normalization** | `RSI = RSI / 100` | Scales 0–100 indicator to 0.0–1.0 |
| **Target Return** | `Target_Return = (Closeⱼ / Closeⱼ₋₁) - 1` | Next-day percentage return |

---

## 🚀 Setup & Installation

### 1. Prerequisites

- **Python 3.8+** installed on your system
- **9 historical CSV files** from the Colombo Stock Exchange placed in the project root (see [Data Format](#-data-format) below)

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
pip install pandas numpy xgboost scikit-learn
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

**Supported stock symbols** (place all in the project root):

```
COMB-N0000.CM.csv    DFCC-N0000.CM.csv    DIAL-N0000.CM.csv
HAYL-N0000.CM.csv    HNB-N0000.CM.csv     JKH-N0000.CM.csv
LIOC-N0000.CM.csv    NDB-N0000.CM.csv     SAMP-N0000.CM.csv
```

---

## 🚀 How to Run

### Train the Model

Run the main training pipeline to process all 9 stocks, train the XGBoost model, and save the weights:

```bash
python train_pipeline.py
```

**What happens step-by-step:**

1. Each CSV is loaded, sorted by date, and feature-engineered (price ratios, log volume, RSI scaling).
2. The next-day percentage return (`Target_Return`) is computed.
3. Each stock is split chronologically: **80% training / 20% testing**.
4. All training splits are concatenated into one master set; same for testing.
5. An XGBoost regressor is trained on ~150 trees with regularization.
6. The model is evaluated on the held-out 20% and prints **MAE** and **R²** scores.
7. The trained model is saved to `srilanka_stock_model.json`.

**Expected terminal output:**
```
Step 1: Processing files with relative scaling and chronological splitting...
-> Successfully processed: COMB-N0000.CM.csv
-> Successfully processed: DFCC-N0000.CM.csv
... (all 9 files)

Step 2: Commencing training with regularized XGBoost architecture...

=================== PIPELINE RESULTS ===================
Mean Absolute Error (MAE): 0.01304 (Decimal Return)
R-Squared (R2) Score:      -0.0000
=========================================================
-> Master pipeline model saved as 'srilanka_stock_model.json'
```

### Run Inference (Test)

After training, predict the next day's closing price for any stock:

```bash
python test_pipeline.py
```

**Before running**, edit `test_pipeline.py` to set your test values:

```python
stock_name = "JKH-N0000.CM"          # Ticker to test
today_close_price = 190.50           # Today's actual closing price (LKR)

raw_test_data = {
    'Open': 190.75,
    'High': 192.20,
    'Low': 189.30,
    'Volume': 1120400,
    'RSI_14': 64.20,
    'RSI_7': 68.50
}
```

**Expected output:**
```
-> Master stock model loaded successfully.

=================== LIVE TEST RUN: JKH-N0000.CM ===================
Today's Closing Benchmark: 190.50 LKR
Predicted Trend Direction: UP 🟩
Expected Return Movement:  +0.85% (+1.62 LKR)
Target Price Forecast:     192.12 LKR
====================================================================
```

---

## 🔄 Pipeline Variants

| Script | When to use |
|---|---|
| `train_pipeline.py` | **Default** — clean, concise, production-ready training. |
| `train_pipeline2.py` | **Learning / teaching** — same logic but every line is explained in plain English. |
| `train_pipeline copy.py` | **Backup** — a snapshot of the pipeline; not used directly. |

---

## 🧪 Performance Metrics

After training, the pipeline reports two key metrics:

- **Mean Absolute Error (MAE)** — the average magnitude of error in decimal return space (e.g., `0.0123` ≈ 1.23% average error).
- **R² (R-Squared)** — the proportion of return variance captured by the model (closer to 1.0 is better).

---

## 📦 Output Artifacts

| File | Description |
|---|---|
| `srilanka_stock_model.json` | Serialized XGBoost model weights. Loaded by `test_pipeline.py` for inference. |

---

## 🧹 Cleaning Up

To reset the project (e.g., retrain from scratch):

```bash
# Remove the trained model
rm srilanka_stock_model.json

# (Optional) Remove the virtual environment
rm -rf venv
```