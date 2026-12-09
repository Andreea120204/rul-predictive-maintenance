# Modele clasice de referinta: Random Forest si XGBoost.
# Extrage features agregate din fiecare fereastra si antreneaza modele clasice.
# Rulare: python -m src.train_classical
import os
import json
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    DATA_PROCESSED, MODELS_DIR, REPORTS_FIGURES, REPORTS_METRICS,
    SEED
)


def extract_window_features(X_windows):
    # Extrage features agregate din fiecare fereastra:
    # mean, std, min, max, last, trend (slope) pentru fiecare feature.
    # Input: (n_windows, seq_len, n_features)
    # Output: (n_windows, n_features * 6)
    n_windows, seq_len, n_features = X_windows.shape
    features_list = []

    for feat_idx in range(n_features):
        data = X_windows[:, :, feat_idx]  # (n_windows, seq_len)

        feat_mean = data.mean(axis=1)
        feat_std = data.std(axis=1)
        feat_min = data.min(axis=1)
        feat_max = data.max(axis=1)
        feat_last = data[:, -1]

        # Trend: slope of linear regression
        x = np.arange(seq_len, dtype=np.float32)
        x_mean = x.mean()
        x_var = ((x - x_mean) ** 2).sum()
        feat_trend = ((data - data.mean(axis=1, keepdims=True)) * (x - x_mean)).sum(axis=1) / (x_var + 1e-8)

        features_list.extend([feat_mean, feat_std, feat_min, feat_max, feat_last, feat_trend])

    return np.column_stack(features_list).astype(np.float32)


# Pipeline modele clasice: transforma ferestrele in features agregate, antreneaza
# Random Forest si XGBoost, salveaza modelele, metricile, istoricul si feature importance.
def main():
    print("Train classical (Random Forest + XGBoost)")

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_FIGURES, exist_ok=True)
    os.makedirs(REPORTS_METRICS, exist_ok=True)

    # Incarca date
    data = np.load(os.path.join(DATA_PROCESSED, "dataset_windows.npz"))
    X_train_win, y_train = data["X_train"], data["y_train"]
    X_val_win, y_val = data["X_val"], data["y_val"]
    print(f"  Train windows: {X_train_win.shape}")
    print(f"  Val windows: {X_val_win.shape}")

    # Extrage features agregate
    print("  Extrag features agregate (mean, std, min, max, last, trend)...")
    X_train = extract_window_features(X_train_win)
    X_val = extract_window_features(X_val_win)
    print(f"  Train features: {X_train.shape}")
    print(f"  Val features: {X_val.shape}")

    # Metadata feature names
    meta_path = os.path.join(DATA_PROCESSED, "metadata.json")
    with open(meta_path, "r") as f:
        metadata = json.load(f)
    feat_names = metadata["feature_cols"]
    agg_names = []
    for feat in feat_names:
        for agg in ["mean", "std", "min", "max", "last", "trend"]:
            agg_names.append(f"{feat}_{agg}")

    # Random Forest
    print("\n  --- Random Forest ---")
    from sklearn.ensemble import RandomForestRegressor

    rf = RandomForestRegressor(
        n_estimators=10,
        max_depth=20,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=SEED,
        warm_start=True
    )

    # Learning curve: adauga arbori incremental
    rf_loss_hist, rf_val_loss_hist = [], []
    rf_mae_hist, rf_val_mae_hist = [], []
    steps = list(range(10, 201, 10))

    for n_est in steps:
        rf.n_estimators = n_est
        rf.fit(X_train, y_train)
        p_tr = rf.predict(X_train)
        p_val = rf.predict(X_val)
        rf_loss_hist.append(float(np.mean((y_train - p_tr) ** 2)))
        rf_val_loss_hist.append(float(np.mean((y_val - p_val) ** 2)))
        rf_mae_hist.append(float(np.mean(np.abs(y_train - p_tr))))
        rf_val_mae_hist.append(float(np.mean(np.abs(y_val - p_val))))

    rf_mae = rf_val_mae_hist[-1]
    rf_mse = rf_val_loss_hist[-1]
    rf_rmse = float(np.sqrt(rf_mse))
    print(f"  RF Val MAE: {rf_mae:.4f}, MSE: {rf_mse:.4f}, RMSE: {rf_rmse:.4f}")

    # Salvare model
    rf_path = os.path.join(MODELS_DIR, "random_forest.joblib")
    joblib.dump(rf, rf_path)

    rf_metrics = {
        "model": "Random Forest",
        "val_mae": rf_mae,
        "val_mse": rf_mse,
        "val_rmse": rf_rmse,
        "val_loss": rf_mse,
        "n_estimators": 200,
        "max_depth": 20,
        "n_aggregated_features": X_train.shape[1]
    }
    with open(os.path.join(REPORTS_METRICS, "rf_metrics.json"), "w") as f:
        json.dump(rf_metrics, f, indent=2)

    # History JSON (per step, acelasi format ca DL)
    rf_history = {
        "loss": rf_loss_hist,
        "val_loss": rf_val_loss_hist,
        "mae": rf_mae_hist,
        "val_mae": rf_val_mae_hist
    }
    with open(os.path.join(REPORTS_METRICS, "rf_history.json"), "w") as f:
        json.dump(rf_history, f, indent=2)
    print(f"  Salvat: rf_history.json")

    # Feature importance (RF)
    importances = rf.feature_importances_
    top_k = min(20, len(agg_names))
    top_idx = np.argsort(importances)[-top_k:][::-1]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(top_k), importances[top_idx][::-1], color="#4CAF50")
    ax.set_yticks(range(top_k))
    ax.set_yticklabels([agg_names[i] for i in top_idx][::-1], fontsize=8)
    ax.set_xlabel("Feature Importance")
    ax.set_title("Random Forest — Top 20 Feature Importances")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS_FIGURES, "rf_feature_importance.png"), dpi=150)
    plt.close(fig)
    print("  Salvat: rf_feature_importance.png")

    # XGBoost
    print("\n  --- XGBoost ---")
    from xgboost import XGBRegressor

    xgb = XGBRegressor(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        random_state=SEED,
        n_jobs=-1,
        verbosity=0,
        eval_metric=["rmse", "mae"]
    )
    xgb.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=False
    )

    # Extrage metrici per boosting round din evals_result
    evals = xgb.evals_result()
    train_rmse_hist = evals["validation_0"]["rmse"]
    val_rmse_hist = evals["validation_1"]["rmse"]

    xgb_pred_val = xgb.predict(X_val)
    xgb_mae = float(np.mean(np.abs(y_val - xgb_pred_val)))
    xgb_mse = float(np.mean((y_val - xgb_pred_val) ** 2))
    xgb_rmse = float(np.sqrt(xgb_mse))
    print(f"  XGB Val MAE: {xgb_mae:.4f}, MSE: {xgb_mse:.4f}, RMSE: {xgb_rmse:.4f}")

    # Salvare model
    xgb_path = os.path.join(MODELS_DIR, "xgboost.joblib")
    joblib.dump(xgb, xgb_path)

    xgb_metrics = {
        "model": "XGBoost",
        "val_mae": xgb_mae,
        "val_mse": xgb_mse,
        "val_rmse": xgb_rmse,
        "val_loss": xgb_mse,
        "n_estimators": 300,
        "max_depth": 8,
        "learning_rate": 0.05,
        "n_aggregated_features": X_train.shape[1]
    }
    with open(os.path.join(REPORTS_METRICS, "xgb_metrics.json"), "w") as f:
        json.dump(xgb_metrics, f, indent=2)

    # History JSON (per boosting round, acelasi format ca DL)
    xgb_history = {
        "loss": [float(r) ** 2 for r in train_rmse_hist],
        "val_loss": [float(r) ** 2 for r in val_rmse_hist],
        "mae": [float(v) for v in evals["validation_0"]["mae"]],
        "val_mae": [float(v) for v in evals["validation_1"]["mae"]]
    }
    with open(os.path.join(REPORTS_METRICS, "xgboost_history.json"), "w") as f:
        json.dump(xgb_history, f, indent=2)
    print(f"  Salvat: xgboost_history.json")

    # Feature importance (XGBoost)
    xgb_imp = xgb.feature_importances_
    top_idx_xgb = np.argsort(xgb_imp)[-top_k:][::-1]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(top_k), xgb_imp[top_idx_xgb][::-1], color="#FF9800")
    ax.set_yticks(range(top_k))
    ax.set_yticklabels([agg_names[i] for i in top_idx_xgb][::-1], fontsize=8)
    ax.set_xlabel("Feature Importance")
    ax.set_title("XGBoost — Top 20 Feature Importances")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS_FIGURES, "xgb_feature_importance.png"), dpi=150)
    plt.close(fig)
    print("  Salvat: xgb_feature_importance.png")

    # Salvare aggregate feature extractor metadata
    agg_meta = {
        "agg_feature_names": agg_names,
        "n_base_features": len(feat_names),
        "aggregations": ["mean", "std", "min", "max", "last", "trend"]
    }
    with open(os.path.join(DATA_PROCESSED, "classical_features_meta.json"), "w") as f:
        json.dump(agg_meta, f, indent=2)

    print("\n  TRAIN CLASSICAL — OK")


if __name__ == "__main__":
    main()
