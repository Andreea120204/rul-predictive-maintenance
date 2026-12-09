# Preprocessing pentru datasetul NASA C-MAPSS Turbofan Engine Degradation.
# Produce output compatibil cu pipeline-ul existent (dataset_windows.npz).
# Datasetul C-MAPSS contine date reale de degradare a motoarelor turbofan,
# cu senzori fizici si traiectorii run-to-failure.
# Rulare: DATASET=cmapss python -m src.preprocess_cmapss
import os
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

from src.config import (
    DATA_PROCESSED, REPORTS_FIGURES, REPORTS_METRICS,
    CMAPSS_DIR, CMAPSS_SUBSET, CMAPSS_MAX_RUL_CAP,
    CMAPSS_SEQ_LEN, CMAPSS_STRIDE, CMAPSS_COLUMNS,
    CMAPSS_CONST_SENSORS, CMAPSS_ROLLING_SENSORS, CMAPSS_DIFF_SENSORS,
    CMAPSS_ROLLING_WINDOWS, CMAPSS_TRAIN_RATIO,
    HORIZON, SEED
)

# Nume descriptive ale senzorilor (pentru documentatie si plots)
SENSOR_DESCRIPTIONS = {
    "s1":  "Fan inlet temperature (T2)",
    "s2":  "LPC outlet temperature (T24)",
    "s3":  "HPC outlet temperature (T30)",
    "s4":  "LPT outlet temperature (T50)",
    "s5":  "Fan inlet pressure (P2)",
    "s6":  "Bypass-duct pressure (P15)",
    "s7":  "HPC outlet pressure (P30)",
    "s8":  "Physical fan speed (Nf)",
    "s9":  "Physical core speed (Nc)",
    "s10": "Engine pressure ratio (epr)",
    "s11": "HPC outlet static pressure (Ps30)",
    "s12": "Fuel flow / Ps30 ratio (phi)",
    "s13": "Corrected fan speed (NRf)",
    "s14": "Corrected core speed (NRc)",
    "s15": "Bypass Ratio (BPR)",
    "s16": "Burner fuel-air ratio (farB)",
    "s17": "Bleed enthalpy (htBleed)",
    "s18": "Demanded fan speed (Nf_dmd)",
    "s19": "Demanded corrected fan speed (PCNfR_dmd)",
    "s20": "HPT coolant bleed (W31)",
    "s21": "LPT coolant bleed (W32)",
}


def load_cmapss(subset):
    # Incarca datele C-MAPSS: train, test, RUL ground truth.
    train_path = os.path.join(CMAPSS_DIR, f"train_{subset}.txt")
    test_path = os.path.join(CMAPSS_DIR, f"test_{subset}.txt")
    rul_path = os.path.join(CMAPSS_DIR, f"RUL_{subset}.txt")

    train_df = pd.read_csv(train_path, sep=r"\s+", header=None, names=CMAPSS_COLUMNS)
    test_df = pd.read_csv(test_path, sep=r"\s+", header=None, names=CMAPSS_COLUMNS)
    rul_df = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["RUL"])

    return train_df, test_df, rul_df


def add_rul_train(df, max_cap):
    # RUL pentru datele de antrenament (run-to-failure):
    # RUL = max_cycle_engine - cycle_curent, clamp la max_cap.
    max_cycles = df.groupby("unit_id")["cycle"].transform("max")
    df["RUL"] = (max_cycles - df["cycle"]).clip(upper=max_cap).astype(np.float32)
    return df


def add_rul_test(df, rul_df, max_cap):
    # RUL pentru datele de test:
    # RUL_FD00x.txt da RUL la ULTIMUL ciclu observat.
    # RUL(t) = RUL_last + (max_observed_cycle - t), clamp la max_cap.
    unit_ids = sorted(df["unit_id"].unique())
    rul_map = dict(zip(unit_ids, rul_df["RUL"].values))

    max_cycles = df.groupby("unit_id")["cycle"].transform("max")
    rul_at_last = df["unit_id"].map(rul_map)
    df["RUL"] = (rul_at_last + max_cycles - df["cycle"]).clip(upper=max_cap).astype(np.float32)
    return df


def identify_constant_sensors(df, threshold=0.001):
    # Identifica senzori cu varianta aproape zero (constanti).
    sensor_cols = [c for c in df.columns if c.startswith("s")]
    stds = df[sensor_cols].std()
    return set(stds[stds < threshold].index)


def add_rolling_features(df, sensors, windows):
    # Rolling mean/std per motor, pe senzorii cheie de degradare.
    new_cols = []
    for sensor in sensors:
        if sensor not in df.columns:
            continue
        for w in windows:
            col_mean = f"{sensor}_rmean_{w}"
            col_std = f"{sensor}_rstd_{w}"
            df[col_mean] = (
                df.groupby("unit_id")[sensor]
                .transform(lambda x: x.rolling(w, min_periods=1).mean())
            )
            df[col_std] = (
                df.groupby("unit_id")[sensor]
                .transform(lambda x: x.rolling(w, min_periods=1).std().fillna(0))
            )
            new_cols.extend([col_mean, col_std])
    return new_cols


def add_diff_features(df, sensors):
    # Rate of change per motor — viteza degradarii.
    new_cols = []
    for sensor in sensors:
        if sensor not in df.columns:
            continue
        col_diff = f"{sensor}_diff"
        df[col_diff] = df.groupby("unit_id")[sensor].diff().fillna(0)
        new_cols.append(col_diff)
    return new_cols


def create_windows_per_engine(df, feature_cols, seq_len, horizon, stride):
    # Creeaza ferestre sliding PER MOTOR.
    # Nu se amesteca date din motoare diferite.
    X_list, y_list = [], []
    for uid in sorted(df["unit_id"].unique()):
        eng = df[df["unit_id"] == uid]
        X_eng = eng[feature_cols].values
        y_eng = eng["RUL"].values

        for i in range(0, len(X_eng) - seq_len - horizon + 1, stride):
            X_list.append(X_eng[i:i + seq_len])
            y_list.append(y_eng[i + seq_len + horizon - 1])

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32)


def plot_eda_cmapss(train_df, feature_cols, removed_sensors):
    # Genereaza ploturi EDA pentru C-MAPSS.
    os.makedirs(REPORTS_FIGURES, exist_ok=True)

    # Distributia RUL
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(train_df["RUL"], bins=50, color="#2196F3", edgecolor="white", alpha=0.85)
    ax.set_xlabel("RUL (cicluri)")
    ax.set_ylabel("Frecventa")
    ax.set_title(f"Distributia RUL — C-MAPSS {CMAPSS_SUBSET} (cap={CMAPSS_MAX_RUL_CAP})")
    ax.axvline(CMAPSS_MAX_RUL_CAP, color="red", linestyle="--", label=f"Cap={CMAPSS_MAX_RUL_CAP}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS_FIGURES, "cmapss_hist_RUL.png"), dpi=150)
    plt.close(fig)

    # Traiectorii senzori pentru cateva motoare
    sample_engines = sorted(train_df["unit_id"].unique())[:5]
    sensor_cols = [c for c in feature_cols if c.startswith("s") and "_" not in c][:6]

    fig, axes = plt.subplots(len(sensor_cols), 1, figsize=(14, 3 * len(sensor_cols)), sharex=True)
    if len(sensor_cols) == 1:
        axes = [axes]

    for ax, sensor in zip(axes, sensor_cols):
        for uid in sample_engines:
            eng = train_df[train_df["unit_id"] == uid]
            ax.plot(eng["cycle"], eng[sensor], alpha=0.7, linewidth=0.8, label=f"Motor {uid}")
        desc = SENSOR_DESCRIPTIONS.get(sensor, sensor)
        ax.set_ylabel(desc, fontsize=8)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Ciclu operational")
    axes[0].set_title(f"Traiectorii senzori — C-MAPSS {CMAPSS_SUBSET} (primele 5 motoare)")
    axes[0].legend(fontsize=7, ncol=5)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS_FIGURES, "cmapss_sensor_trajectories.png"), dpi=150)
    plt.close(fig)

    # RUL vs ciclu pentru cateva motoare
    fig, ax = plt.subplots(figsize=(12, 5))
    for uid in sample_engines:
        eng = train_df[train_df["unit_id"] == uid]
        ax.plot(eng["cycle"], eng["RUL"], linewidth=1.2, label=f"Motor {uid}")
    ax.set_xlabel("Ciclu operational")
    ax.set_ylabel("RUL")
    ax.set_title(f"RUL vs Ciclu — C-MAPSS {CMAPSS_SUBSET}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS_FIGURES, "cmapss_rul_over_cycle.png"), dpi=150)
    plt.close(fig)

    # Heatmap corelatii senzori cu RUL
    base_sensors = [c for c in feature_cols if c.startswith("s") and "_" not in c]
    corr_with_rul = train_df[base_sensors + ["RUL"]].corr()["RUL"].drop("RUL").sort_values()

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#F44336" if v < 0 else "#4CAF50" for v in corr_with_rul.values]
    ax.barh(corr_with_rul.index, corr_with_rul.values, color=colors)
    ax.set_xlabel("Corelatie cu RUL")
    ax.set_title(f"Corelatia senzorilor cu RUL — C-MAPSS {CMAPSS_SUBSET}")
    ax.grid(axis="x", alpha=0.3)
    for i, (name, val) in enumerate(zip(corr_with_rul.index, corr_with_rul.values)):
        desc = SENSOR_DESCRIPTIONS.get(name, "")
        ax.text(0.01, i, f"  {desc}", va="center", fontsize=6, alpha=0.7)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS_FIGURES, "cmapss_sensor_rul_correlation.png"), dpi=150)
    plt.close(fig)

    print(f"  [EDA] Salvate 4 ploturi in {REPORTS_FIGURES}")


# Pipeline complet de preprocesare C-MAPSS: incarca datele NASA, calculeaza RUL pentru
# train si test, elimina senzorii constanti, adauga features derivate, imparte pe motoare
# in train/val, scaleaza, construieste ferestrele per motor si salveaza tot.
def main():
    print(f"PREPROCESSING C-MAPSS — {CMAPSS_SUBSET}")

    os.makedirs(DATA_PROCESSED, exist_ok=True)
    os.makedirs(REPORTS_METRICS, exist_ok=True)
    os.makedirs(REPORTS_FIGURES, exist_ok=True)

    # Incarcare date
    print("\n  [1] Incarcare date...")
    train_df, test_df, rul_df = load_cmapss(CMAPSS_SUBSET)
    print(f"      Train: {train_df.shape} ({train_df['unit_id'].nunique()} motoare)")
    print(f"      Test:  {test_df.shape} ({test_df['unit_id'].nunique()} motoare)")
    print(f"      RUL ground truth: {len(rul_df)} motoare")

    # Calcul RUL
    print("\n  [2] Calcul RUL...")
    train_df = add_rul_train(train_df, CMAPSS_MAX_RUL_CAP)
    test_df = add_rul_test(test_df, rul_df, CMAPSS_MAX_RUL_CAP)
    print(f"      Train RUL: min={train_df['RUL'].min():.0f}, "
          f"max={train_df['RUL'].max():.0f}, mean={train_df['RUL'].mean():.1f}")
    print(f"      Test RUL:  min={test_df['RUL'].min():.0f}, "
          f"max={test_df['RUL'].max():.0f}, mean={test_df['RUL'].mean():.1f}")

    # Eliminare senzori constanti
    print("\n  [3] Identificare senzori constanti...")
    auto_const = identify_constant_sensors(train_df)
    const_sensors = CMAPSS_CONST_SENSORS | auto_const
    print(f"      Senzori constanti eliminati: {sorted(const_sensors)}")

    sensor_cols = [f"s{i}" for i in range(1, 22) if f"s{i}" not in const_sensors]
    op_cols = ["op1", "op2", "op3"]
    base_feature_cols = op_cols + sensor_cols
    print(f"      Features de baza: {len(base_feature_cols)} "
          f"(3 op settings + {len(sensor_cols)} senzori)")

    # Feature engineering
    print("\n  [4] Feature engineering...")

    # Rolling pe ambele seturi (per motor)
    active_rolling = [s for s in CMAPSS_ROLLING_SENSORS if s not in const_sensors]
    rolling_cols_train = add_rolling_features(train_df, active_rolling, CMAPSS_ROLLING_WINDOWS)
    rolling_cols_test = add_rolling_features(test_df, active_rolling, CMAPSS_ROLLING_WINDOWS)
    print(f"      Rolling features: {len(rolling_cols_train)}")

    active_diff = [s for s in CMAPSS_DIFF_SENSORS if s not in const_sensors]
    diff_cols_train = add_diff_features(train_df, active_diff)
    diff_cols_test = add_diff_features(test_df, active_diff)
    print(f"      Diff features: {len(diff_cols_train)}")

    all_feature_cols = base_feature_cols + rolling_cols_train + diff_cols_train
    print(f"      Total features: {len(all_feature_cols)}")

    # EDA
    print("\n  [5] EDA plots...")
    plot_eda_cmapss(train_df, base_feature_cols, sorted(const_sensors))

    # Split train in train/val (per motor)
    print("\n  [6] Split train/val per motor...")
    np.random.seed(SEED)
    all_engines = sorted(train_df["unit_id"].unique())
    n_train_engines = int(len(all_engines) * CMAPSS_TRAIN_RATIO)
    shuffled = np.random.permutation(all_engines)
    train_engines = set(shuffled[:n_train_engines])
    val_engines = set(shuffled[n_train_engines:])

    df_train = train_df[train_df["unit_id"].isin(train_engines)].copy()
    df_val = train_df[train_df["unit_id"].isin(val_engines)].copy()
    df_test = test_df.copy()

    print(f"      Train: {len(train_engines)} motoare, {len(df_train)} randuri")
    print(f"      Val:   {len(val_engines)} motoare, {len(df_val)} randuri")
    print(f"      Test:  {test_df['unit_id'].nunique()} motoare, {len(df_test)} randuri")

    # Scalare (fit doar pe train)
    print("\n  [7] Scalare StandardScaler...")
    df_train[all_feature_cols] = df_train[all_feature_cols].fillna(0)
    df_val[all_feature_cols] = df_val[all_feature_cols].fillna(0)
    df_test[all_feature_cols] = df_test[all_feature_cols].fillna(0)

    scaler = StandardScaler()
    df_train[all_feature_cols] = scaler.fit_transform(df_train[all_feature_cols].values)
    df_val[all_feature_cols] = scaler.transform(df_val[all_feature_cols].values)
    df_test[all_feature_cols] = scaler.transform(df_test[all_feature_cols].values)

    # Windowing per motor
    print("\n  [8] Creere ferestre sliding (per motor)...")
    X_train, y_train = create_windows_per_engine(
        df_train, all_feature_cols, CMAPSS_SEQ_LEN, HORIZON, CMAPSS_STRIDE
    )
    X_val, y_val = create_windows_per_engine(
        df_val, all_feature_cols, CMAPSS_SEQ_LEN, HORIZON, CMAPSS_STRIDE
    )
    X_test, y_test = create_windows_per_engine(
        df_test, all_feature_cols, CMAPSS_SEQ_LEN, HORIZON, CMAPSS_STRIDE
    )

    print(f"      Train: X={X_train.shape}, y={y_train.shape}")
    print(f"      Val:   X={X_val.shape}, y={y_val.shape}")
    print(f"      Test:  X={X_test.shape}, y={y_test.shape}")

    # Statistici RUL
    print(f"\n  [9] Statistici RUL (train windows):")
    print(f"      mean={y_train.mean():.2f}, std={y_train.std():.2f}")
    print(f"      min={y_train.min():.2f}, max={y_train.max():.2f}")

    # Salvare
    print("\n  [10] Salvare...")
    np.savez_compressed(
        os.path.join(DATA_PROCESSED, "dataset_windows.npz"),
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test
    )
    print(f"       dataset_windows.npz")

    joblib.dump(scaler, os.path.join(DATA_PROCESSED, "scaler.joblib"))
    print(f"       scaler.joblib")

    # Praguri semafor din distributia train
    p33 = float(np.percentile(y_train, 33))
    p66 = float(np.percentile(y_train, 66))

    metadata = {
        "dataset": f"C-MAPSS {CMAPSS_SUBSET}",
        "dataset_type": "NASA Turbofan Engine Degradation",
        "feature_cols": all_feature_cols,
        "base_feature_cols": base_feature_cols,
        "derived_feature_cols": rolling_cols_train + diff_cols_train,
        "removed_sensors": sorted(const_sensors),
        "target_col": "RUL",
        "max_rul_cap": CMAPSS_MAX_RUL_CAP,
        "seq_len": CMAPSS_SEQ_LEN,
        "horizon": HORIZON,
        "stride": CMAPSS_STRIDE,
        "splits": {
            "train_engines": [int(x) for x in sorted(train_engines)],
            "val_engines": [int(x) for x in sorted(val_engines)],
            "test_engines": [int(x) for x in sorted(df_test["unit_id"].unique())],
            "train": int(len(df_train)),
            "val": int(len(df_val)),
            "test": int(len(df_test))
        },
        "windows": {
            "train": int(X_train.shape[0]),
            "val": int(X_val.shape[0]),
            "test": int(X_test.shape[0])
        },
        "thresholds": {
            "green_above": p66,
            "yellow_range": [p33, p66],
            "red_below": p33
        },
        "n_features": len(all_feature_cols),
        "rul_stats": {
            "train_mean": float(y_train.mean()),
            "train_std": float(y_train.std()),
            "train_min": float(y_train.min()),
            "train_max": float(y_train.max()),
        },
        "sensor_descriptions": {
            s: SENSOR_DESCRIPTIONS[s]
            for s in sensor_cols if s in SENSOR_DESCRIPTIONS
        }
    }

    meta_path = os.path.join(DATA_PROCESSED, "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"       metadata.json")

    # Salvare feature names pentru modelele clasice
    agg_meta = {
        "agg_feature_names": [
            f"{feat}_{agg}"
            for feat in all_feature_cols
            for agg in ["mean", "std", "min", "max", "last", "trend"]
        ],
        "n_base_features": len(all_feature_cols),
        "aggregations": ["mean", "std", "min", "max", "last", "trend"]
    }
    with open(os.path.join(DATA_PROCESSED, "classical_features_meta.json"), "w") as f:
        json.dump(agg_meta, f, indent=2)

    print(f"\n  PREPROCESSING C-MAPSS {CMAPSS_SUBSET} — OK")


if __name__ == "__main__":
    main()
