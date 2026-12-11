# Remaining Useful Life Prediction for Predictive Maintenance

**Bachelor's Thesis – Technical University of Cluj-Napoca, Automation and Computer Science (2026)**

An end-to-end machine learning pipeline that predicts the **Remaining Useful Life (RUL)** of components from telemetry data, comparing deep learning and classical models, with interpretability analysis and an interactive decision-support app.

The pipeline is evaluated on two datasets:

- **EVIoT-PredictiveMaint** – electric vehicle telemetry (brakes, tires, suspension, motor, environment)
- **NASA C-MAPSS** – the standard turbofan engine degradation benchmark

## Results

Test-set performance (R² / RMSE):

| Model | EVIoT | NASA C-MAPSS |
|---|---|---|
| Bidirectional LSTM | 0.84 / 3.59 | 0.62 / 18.26 |
| Transformer | 0.87 / 3.24 | **0.77 / 14.20** |
| Random Forest | **0.88 / 3.10** | 0.72 / 15.69 |
| XGBoost | 0.87 / 3.20 | 0.77 / 14.45 |

- **Random Forest** performed best on EVIoT, while the **Transformer** performed best on C-MAPSS.
- The model ranking differs between datasets, which is analysed in the thesis as part of the cross-dataset comparison.

<p align="center">
  <img src="reports/figures_cmapss/model_comparison_bar.png" width="48%" alt="Model comparison on C-MAPSS">
  <img src="reports/figures_cmapss/pred_vs_true_transformer.png" width="48%" alt="Transformer: predicted vs true RUL">
</p>

## Approach

1. **Exploratory data analysis** – distributions, correlations and sensor trajectories
2. **Preprocessing & feature engineering** – rolling statistics, differences and interaction features; RUL capped at 150 cycles
3. **Sliding windows** – sequences of 64 time steps, chronological 70 / 15 / 15 train / validation / test split
4. **Models**
   - Stacked **Bidirectional LSTM** (128 → 64 units, batch normalization, dropout)
   - **Transformer encoder** with multi-head self-attention (4 heads, 2 blocks) and sinusoidal positional encoding
   - **Random Forest** and **XGBoost** baselines trained on aggregated window features (mean, std, min, max, last value, trend)
5. **Evaluation** – MAE, MSE, RMSE, R², MAPE and a custom **asymmetric score** that penalises over-optimistic predictions (predicting more remaining life than there actually is)
6. **Interpretability** – SHAP values, permutation importance and attention heatmaps
7. **Ablation study** – contribution of each feature group (brakes, tires & suspension, motor, environment)

## Decision-Support App

A **Streamlit** application that lets a user upload telemetry data and get:

- RUL predictions from each model
- a **green / yellow / red** maintenance zone for each prediction
- the predicted RUL evolution and progressive degradation over a cycle
- model comparison, learning curves, confusion matrices, feature importance and ablation results
- exportable results

## Tech Stack

Python · TensorFlow / Keras · scikit-learn · XGBoost · SHAP · pandas · NumPy · Matplotlib · Streamlit

## Project Structure

```
rul-predictive-maintenance/
├── app/              # Streamlit decision-support application
├── src/              # Pipeline: EDA, preprocessing, training, evaluation, interpretability
├── reports/          # Generated figures for both datasets
├── data/raw/         # Datasets (not included, see below)
├── run_eviot.sh      # Full pipeline on EVIoT
└── run_cmapss.sh     # Full pipeline on NASA C-MAPSS + cross-dataset comparison
```

## Getting Started

**Requirements:** Python 3.10+

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Data** (not included in the repository):

- EVIoT: place the CSV file at `data/raw/eviot.csv`
- NASA C-MAPSS: place `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` in `data/raw/cmapss/`

**Run the pipeline:**

```bash
bash run_eviot.sh            # EVIoT pipeline
bash run_cmapss.sh           # C-MAPSS pipeline (default subset FD001)
bash run_cmapss.sh FD002     # another C-MAPSS subset
```

**Start the app:**

```bash
streamlit run app/app.py
```
