# Preprocesare EVIoT: reconstruiesc RUL-ul, adaug features si construiesc ferestrele temporale.
# Rulare: python -m src.preprocess_eviot
import os
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

from src.config import (
    DATA_RAW, DATA_PROCESSED, REPORTS_METRICS,
    TARGET_COL, FAILURE_COL, MAX_RUL_CAP,
    BASE_FEATURES, CYCLE_FEATURES, ROLLING_WINDOWS, ROLLING_FEATURES,
    DIFF_FEATURES, INTERACTION_FEATURES,
    SEQ_LEN, HORIZON, STRIDE, TRAIN_RATIO, VAL_RATIO, SEED
)
from src.check_project import find_csv, load_csv_robust, find_target
from src.eda import detect_time_col


def compute_rul_from_failures(df, failure_col, max_cap):
    # Calculeaza RUL ca numar de timesteps pana la urmatorul eveniment de failure.
    # Failure_Probability == 1 indica un eveniment de defectiune.
    # RUL = 0 la momentul failure, creste inapoi in timp.
    # Valorile sunt clamp-uite la max_cap.
    failure_mask = (df[failure_col] == 1).values
    n = len(df)
    rul = np.zeros(n, dtype=np.float32)

    # Parcurgem invers: de la sfarsit la inceput
    # La fiecare failure, RUL = 0; intre failures, creste
    next_failure_dist = max_cap  # distanta pana la urmatorul failure
    for i in range(n - 1, -1, -1):
        if failure_mask[i]:
            rul[i] = 0
            next_failure_dist = 0
        else:
            next_failure_dist += 1
            rul[i] = min(next_failure_dist, max_cap)

    return rul


def add_cycle_features(df, failure_col, max_cap):
    # Construieste cicluri de viata din Failure_Probability events.
    # Fiecare segment intre doua failure events = un ciclu.
    # Adauga features de pozitie in ciclu + recalculeaza RUL ca countdown liniar.
    failure_mask = (df[failure_col] == 1).values
    n = len(df)

    # cycle_id: fiecare failure marcheaza sfarsitul unui ciclu
    cycle_id = np.cumsum(failure_mask)

    cycle_position = np.zeros(n, dtype=np.float32)
    time_since = np.zeros(n, dtype=np.float32)
    cycle_len_norm = np.zeros(n, dtype=np.float32)
    rul = np.zeros(n, dtype=np.float32)

    for cid in np.unique(cycle_id):
        mask = (cycle_id == cid)
        idx = np.where(mask)[0]
        clen = len(idx)
        positions = np.arange(clen, dtype=np.float32)

        cycle_position[idx] = positions / max(clen - 1, 1)
        time_since[idx] = positions / max_cap
        cycle_len_norm[idx] = clen / max_cap
        rul[idx] = np.clip(clen - 1 - positions, 0, max_cap).astype(np.float32)

    df["cycle_position"] = cycle_position
    df["time_since_failure"] = time_since
    df["cycle_length_norm"] = cycle_len_norm
    df["RUL"] = rul

    return df


def add_rolling_features(df, features, windows):
    # Adauga rolling mean si rolling std pe ferestere specificate.
    # Capteaza TRENDUL de degradare.
    new_cols = []
    for feat in features:
        if feat not in df.columns:
            continue
        for w in windows:
            col_mean = f"{feat}_rmean_{w}"
            col_std = f"{feat}_rstd_{w}"
            df[col_mean] = df[feat].rolling(window=w, min_periods=1).mean()
            df[col_std] = df[feat].rolling(window=w, min_periods=1).std().fillna(0)
            new_cols.extend([col_mean, col_std])
    return new_cols


def add_diff_features(df, features):
    # Adauga rate of change (diff) — viteza degradarii e mai predictiva
    # decat valoarea absoluta.
    new_cols = []
    for feat in features:
        if feat not in df.columns:
            continue
        col_diff = f"{feat}_diff"
        df[col_diff] = df[feat].diff().fillna(0)
        new_cols.append(col_diff)
    return new_cols


def add_interaction_features(df, interactions):
    # Adauga interactiuni fizic justificate.
    new_cols = []
    for feat_a, feat_b in interactions:
        if feat_a not in df.columns or feat_b not in df.columns:
            continue
        col_name = f"{feat_a}_x_{feat_b}"
        df[col_name] = df[feat_a] * df[feat_b]
        new_cols.append(col_name)
    return new_cols


def create_windows(X, y, seq_len, horizon, stride):
    # Creaza ferestre sliding pentru secvente temporale.
    X_win, y_win = [], []
    for i in range(0, len(X) - seq_len - horizon + 1, stride):
        X_win.append(X[i:i + seq_len])
        y_win.append(y[i + seq_len + horizon - 1])
    return np.array(X_win, dtype=np.float32), np.array(y_win, dtype=np.float32)


# Pipeline complet de preprocesare EVIoT: incarca CSV-ul, reconstruieste ciclurile de
# viata si RUL-ul, adauga features derivate (rolling, diff, interactiuni), imparte in
# train/val/test in ordine cronologica, scaleaza, construieste ferestrele si salveaza tot.
def main():
    print("Feature selection + preprocessing")

    os.makedirs(DATA_PROCESSED, exist_ok=True)
    os.makedirs(REPORTS_METRICS, exist_ok=True)

    # Incarca dataset
    csv_path = find_csv(DATA_RAW)
    df = load_csv_robust(csv_path)
    print(f"  Dataset: {df.shape}")

    # Detecteaza si sorteaza dupa timp
    time_col = detect_time_col(df)
    if time_col:
        df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
        df = df.sort_values(time_col).reset_index(drop=True)
        print(f"  Sortat dupa: {time_col}")
    else:
        print("  Se foloseste ordinea randurilor.")

    # Cicluri de viata + recalculare RUL
    n_failures = (df[FAILURE_COL] == 1).sum()
    print(f"\n  [CYCLE] Failure events in dataset: {n_failures}")
    print(f"  [CYCLE] Construiesc cicluri de viata + features de pozitie in ciclu.")

    df = add_cycle_features(df, FAILURE_COL, MAX_RUL_CAP)

    print(f"  [CYCLE] RUL recalculat: min={df['RUL'].min():.0f}, "
          f"max={df['RUL'].max():.0f}, mean={df['RUL'].mean():.1f}")
    print(f"  [CYCLE] cycle_position: min={df['cycle_position'].min():.3f}, "
          f"max={df['cycle_position'].max():.3f}")

    # Verificare autocorrelatie noua
    rul_vals = df["RUL"].values
    ac1 = np.corrcoef(rul_vals[:-1], rul_vals[1:])[0, 1]
    print(f"  [CYCLE] Autocorrelatie RUL lag-1: {ac1:.4f}")
    cp_corr = np.corrcoef(df["cycle_position"].values, rul_vals)[0, 1]
    print(f"  [CYCLE] Corr(cycle_position, RUL): {cp_corr:.4f}")

    # Selectia features (explicit, din config)
    # Verificam ca toate coloanele BASE_FEATURES exista
    feature_cols = [c for c in BASE_FEATURES if c in df.columns]
    missing = [c for c in BASE_FEATURES if c not in df.columns]
    if missing:
        print(f"  WARN: Coloane lipsa din BASE_FEATURES: {missing}")
    print(f"\n  Features de baza selectate ({len(feature_cols)}):")
    for f in feature_cols:
        print(f"    - {f}")

    # Feature engineering temporal (INAINTE de split, pe tot df-ul)
    print(f"\n  Feature engineering temporal:")

    rolling_cols = add_rolling_features(df, ROLLING_FEATURES, ROLLING_WINDOWS)
    print(f"    Rolling features adaugate: {len(rolling_cols)}")

    diff_cols = add_diff_features(df, DIFF_FEATURES)
    print(f"    Diff features adaugate: {len(diff_cols)}")

    interaction_cols = add_interaction_features(df, INTERACTION_FEATURES)
    print(f"    Interaction features adaugate: {len(interaction_cols)}")

    # Lista completa de features
    all_feature_cols = feature_cols + rolling_cols + diff_cols + interaction_cols
    print(f"\n  Total features (baza + derivate): {len(all_feature_cols)}")

    # Clean
    df = df.dropna(subset=["RUL"]).reset_index(drop=True)
    df[all_feature_cols] = df[all_feature_cols].ffill().bfill().fillna(0)
    print(f"  Dupa curatare: {df.shape}")

    # Split time-based
    n = len(df)
    train_end = int(n * TRAIN_RATIO)
    val_end = int(n * (TRAIN_RATIO + VAL_RATIO))

    df_train = df.iloc[:train_end]
    df_val = df.iloc[train_end:val_end]
    df_test = df.iloc[val_end:]
    print(f"  Split: train={len(df_train)}, val={len(df_val)}, test={len(df_test)}")

    # Scaling — fit DOAR pe train
    scaler = StandardScaler()
    X_train_raw = scaler.fit_transform(df_train[all_feature_cols].values)
    X_val_raw = scaler.transform(df_val[all_feature_cols].values)
    X_test_raw = scaler.transform(df_test[all_feature_cols].values)

    y_train_raw = df_train["RUL"].values.astype(np.float32)
    y_val_raw = df_val["RUL"].values.astype(np.float32)
    y_test_raw = df_test["RUL"].values.astype(np.float32)

    # Windowing
    X_train, y_train = create_windows(X_train_raw, y_train_raw, SEQ_LEN, HORIZON, STRIDE)
    X_val, y_val = create_windows(X_val_raw, y_val_raw, SEQ_LEN, HORIZON, STRIDE)
    X_test, y_test = create_windows(X_test_raw, y_test_raw, SEQ_LEN, HORIZON, STRIDE)

    print(f"\n  Windows:")
    print(f"    Train: X={X_train.shape}, y={y_train.shape}")
    print(f"    Val:   X={X_val.shape}, y={y_val.shape}")
    print(f"    Test:  X={X_test.shape}, y={y_test.shape}")

    # Statistici RUL
    print(f"\n  RUL stats (train windows):")
    print(f"    mean={y_train.mean():.2f}, std={y_train.std():.2f}")
    print(f"    min={y_train.min():.2f}, max={y_train.max():.2f}")

    # Save
    np.savez_compressed(
        os.path.join(DATA_PROCESSED, "dataset_windows.npz"),
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test
    )
    print(f"  Salvat: dataset_windows.npz")

    joblib.dump(scaler, os.path.join(DATA_PROCESSED, "scaler.joblib"))
    print(f"  Salvat: scaler.joblib")

    # Praguri din train
    p33 = float(np.percentile(y_train, 33))
    p66 = float(np.percentile(y_train, 66))

    metadata = {
        "feature_cols": all_feature_cols,
        "base_feature_cols": feature_cols,
        "derived_feature_cols": rolling_cols + diff_cols + interaction_cols,
        "target_col": "RUL",
        "time_col": time_col,
        "failure_col": FAILURE_COL,
        "max_rul_cap": MAX_RUL_CAP,
        "seq_len": SEQ_LEN,
        "horizon": HORIZON,
        "stride": STRIDE,
        "splits": {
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
        }
    }
    meta_path = os.path.join(DATA_PROCESSED, "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"  Salvat: metadata.json")


    print("\n  PREPROCESSING — OK")


if __name__ == "__main__":
    main()
