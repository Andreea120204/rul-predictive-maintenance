# Ablation study: compara subseturi de features cu XGBoost.
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    DATA_RAW, DATA_PROCESSED, REPORTS_FIGURES, REPORTS_METRICS,
    BRAKE_FEATURES, TIRE_SUSPENSION_FEATURES, ENVIRONMENT_FEATURES,
    MOTOR_FEATURES, BASE_FEATURES, CYCLE_FEATURES,
    FAILURE_COL, MAX_RUL_CAP,
    ROLLING_WINDOWS, ROLLING_FEATURES, DIFF_FEATURES, INTERACTION_FEATURES,
    SEQ_LEN, HORIZON, STRIDE, TRAIN_RATIO, VAL_RATIO, SEED
)
from src.check_project import find_csv, load_csv_robust, find_target
from src.eda import detect_time_col
from src.preprocess_eviot import (
    add_cycle_features,
    add_rolling_features,
    add_diff_features,
    add_interaction_features,
    create_windows
)
from src.train_classical import extract_window_features
from sklearn.preprocessing import StandardScaler


def run_ablation_experiment(df, feature_cols, group_name, y_train_full, y_val_full):
    # Un experiment de ablation pe un subset de features.
    from xgboost import XGBRegressor

    X_data = df[feature_cols].ffill().bfill().fillna(0).values

    n = len(df)
    train_end = int(n * TRAIN_RATIO)
    val_end = int(n * (TRAIN_RATIO + VAL_RATIO))

    scaler = StandardScaler()
    X_train_raw = scaler.fit_transform(X_data[:train_end])
    X_val_raw = scaler.transform(X_data[train_end:val_end])

    y_train_raw = df["RUL"].values[:train_end].astype(np.float32)
    y_val_raw = df["RUL"].values[train_end:val_end].astype(np.float32)

    X_train_win, y_train = create_windows(X_train_raw, y_train_raw, SEQ_LEN, HORIZON, STRIDE)
    X_val_win, y_val = create_windows(X_val_raw, y_val_raw, SEQ_LEN, HORIZON, STRIDE)

    if X_train_win.shape[0] < 100 or X_val_win.shape[0] < 100:
        return None

    X_train_agg = extract_window_features(X_train_win)
    X_val_agg = extract_window_features(X_val_win)

    model = XGBRegressor(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=SEED, n_jobs=-1, verbosity=0
    )
    model.fit(X_train_agg, y_train, eval_set=[(X_val_agg, y_val)], verbose=False)

    pred_val = model.predict(X_val_agg)
    mae = float(np.mean(np.abs(y_val - pred_val)))
    mse = float(np.mean((y_val - pred_val) ** 2))
    rmse = float(np.sqrt(mse))

    return {
        "group": group_name,
        "n_features": len(feature_cols),
        "val_mae": mae,
        "val_mse": mse,
        "val_rmse": rmse,
        "features": feature_cols
    }


# Studiu de ablatie: antreneaza XGBoost pe mai multe subseturi de features (doar frane,
# doar motor, doar mediu, toate, etc.) si compara performanta ca sa vada ce grup de
# senzori contribuie cel mai mult la predictia RUL.
def main():
    print("Ablation study")

    os.makedirs(REPORTS_FIGURES, exist_ok=True)
    os.makedirs(REPORTS_METRICS, exist_ok=True)

    # Dataset
    csv_path = find_csv(DATA_RAW)
    df = load_csv_robust(csv_path)

    time_col = detect_time_col(df)
    if time_col:
        df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
        df = df.sort_values(time_col).reset_index(drop=True)

    df = add_cycle_features(df, FAILURE_COL, MAX_RUL_CAP)

    # Features derivate
    rolling_cols = add_rolling_features(df, ROLLING_FEATURES, ROLLING_WINDOWS)
    diff_cols = add_diff_features(df, DIFF_FEATURES)
    interaction_cols = add_interaction_features(df, INTERACTION_FEATURES)

    # Grupuri de features
    brake_only = [c for c in BRAKE_FEATURES + TIRE_SUSPENSION_FEATURES if c in df.columns]
    motor_only = [c for c in MOTOR_FEATURES if c in df.columns]
    env_only = [c for c in ENVIRONMENT_FEATURES if c in df.columns]
    all_base = [c for c in BASE_FEATURES if c in df.columns]
    all_plus_derived = all_base + rolling_cols + diff_cols + interaction_cols

    cycle_only = [c for c in CYCLE_FEATURES if c in df.columns]
    sensors_no_cycle = [c for c in all_base if c not in CYCLE_FEATURES and c in df.columns]

    groups = {
        "1_brake_tire": brake_only,
        "2_motor": motor_only,
        "3_environment": env_only,
        "4_all_base": all_base,
        "5_all_plus_derived": all_plus_derived,
        "6_cycle_only": cycle_only,
        "7_sensors_no_cycle": sensors_no_cycle,
    }

    results = []
    for group_name, feat_cols in groups.items():
        print(f"\n  Experiment: {group_name} ({len(feat_cols)} features)...")
        result = run_ablation_experiment(df, feat_cols, group_name, None, None)
        if result:
            results.append(result)
            print(f"    MAE: {result['val_mae']:.4f}, MSE: {result['val_mse']:.4f}, RMSE: {result['val_rmse']:.4f}")
        else:
            print(f"    SKIP (insufficient data)")

    # Salvare
    results_df = pd.DataFrame([
        {"Grup": r["group"], "N_Features": r["n_features"],
         "Val_MAE": r["val_mae"], "Val_MSE": r["val_mse"], "Val_RMSE": r["val_rmse"]}
        for r in results
    ])
    csv_path = os.path.join(REPORTS_METRICS, "ablation.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"\n  Tabel salvat: {csv_path}")
    print(results_df.to_string(index=False))

    # Plot
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(results))
    width = 0.25
    names = [r["group"] for r in results]
    maes = [r["val_mae"] for r in results]
    mses = [r["val_mse"] for r in results]
    rmses = [r["val_rmse"] for r in results]

    bars1 = ax.bar(x - width, maes, width, label="MAE", color="#2196F3")
    bars2 = ax.bar(x, mses, width, label="MSE", color="#FF9800")
    bars3 = ax.bar(x + width, rmses, width, label="RMSE", color="#FF5722")

    ax.set_xlabel("Grup de features")
    ax.set_ylabel("Valoare metrica")
    ax.set_title("Ablation Study — Comparatie subseturi de features")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=9)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8)
    for bar in bars3:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS_FIGURES, "ablation_comparison.png"), dpi=150)
    plt.close(fig)
    print(f"  Grafic salvat: ablation_comparison.png")

    print("\n  ABLATION STUDY — OK")


if __name__ == "__main__":
    main()
