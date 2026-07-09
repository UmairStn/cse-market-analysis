# CSE Stock Modeling

A clean, multi-asset data engineering pipeline designed to process historical equity data from the Colombo Stock Exchange (CSE) and model trajectory trends using XGBoost. 

Instead of training directly on raw nominal price scales, this architecture relies entirely on stationary relative price percentages and compressed log volume to capture underlying market momentum safely without scale bias or data leakage.

---

## 📁 Repository Structure

* **`train_pipeline.py`**: The main production-grade training pipeline. It ingests the 9 distinct stock data blocks, scales raw prices to close ratios, handles log volume conversions, applies chronological timeline splits (80/20), and serializes the final model weights.
* **`test_9_stock_model.py`**: The live 2026 inference evaluation script. It loads the saved model configuration and applies identical relative feature transformations on fresh market data snapshots to output trend forecasts in clean Sri Lankan Rupees (LKR).
* **`research_notebooks/notebook_workspace.ipynb`**: Interactive Jupyter Notebook environment used as an experimental sandbox to run visual validations, inspect output matrices, and generate evaluation plots.

---

## ⚙️ Core Data Engineering Formulas

To avoid scale distortion across different stock prices, the pipeline automatically strips out raw prices and transforms data points on every single day using these operations:

* **Open Price Ratio:**  
  `Open_Pct = Open / Close`
* **High Price Ratio:**  
  `High_Pct = High / Close`
* **Low Price Ratio:**  
  `Low_Pct = Low / Close`
* **Volume Scale Compression:**  
  `Log_Volume = ln(Volume + 1)`

---

## 🚀 How to Run the Scripts

### Prerequisites
Make sure your 9 historical asset `.csv` files are placed directly in the root directory alongside the scripts. Ensure you have the required dependencies installed:
```bash
pip install pandas numpy xgboost scikit-learn