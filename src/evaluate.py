# Evaluare completa + comparatie modele pe setul de test.
import os
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    DATA_PROCESSED, MODELS_DIR, REPORTS_FIGURES, REPORTS_METRICS
)
from src.train_classical import extract_window_features


# Mean Absolute Error — eroarea medie absoluta (in cicluri de RUL).
def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


# Mean Squared Error — media patratelor erorilor (penalizeaza erorile mari).
def mse(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))


# Root Mean Squared Error — radacina din MSE, in aceleasi unitati ca RUL.
def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


# Coeficientul de determinare R2 — cat de bine explica modelul varianta datelor (1 = perfect).
def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / (ss_tot + 1e-8))


# Mean Absolute Percentage Error — eroarea medie procentuala.
def mape(y_true, y_pred):
    mask = np.abs(y_true) > 1e-3  # evita div by zero
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def asymmetric_score(y_true, y_pred, alpha_optimistic=2.0, alpha_pessimistic=1.0):
    # Penalizeaza mai mult predictiile optimiste (prezis > real = periculos).
    errors = y_pred - y_true
    scores = np.where(
        errors > 0,
        alpha_optimistic * np.abs(errors),
        alpha_pessimistic * np.abs(errors)
    )
    return float(np.mean(scores))


def semaphore_zone(rul, thresholds):
    # Clasifica RUL in zone: rosu/galben/verde.
    green_above = thresholds["green_above"]
    red_below = thresholds["red_below"]

    zones = np.where(
        rul > green_above, 2,
        np.where(rul > red_below, 1, 0)
    )
    return zones


def confusion_matrix_zones(y_true_zones, y_pred_zones, labels=(0, 1, 2)):
    # Confusion matrix pe cele 3 zone semafor.
    n_classes = len(labels)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for true_label, pred_label in zip(y_true_zones, y_pred_zones):
        if true_label in labels and pred_label in labels:
            cm[true_label][pred_label] += 1
    return cm


# Pipeline de evaluare: incarca toate modelele antrenate, le ruleaza pe setul de test,
# calculeaza metricile (MAE, MSE, RMSE, R2, MAPE), genereaza graficele comparative
# (predicted vs true, histograme erori, confusion matrix pe zone semafor) si
# alege modelul cu cea mai buna performanta.
def main():
    print("Evaluare completa")

    os.makedirs(REPORTS_FIGURES, exist_ok=True)
    os.makedirs(REPORTS_METRICS, exist_ok=True)

    # Date
    data = np.load(os.path.join(DATA_PROCESSED, "dataset_windows.npz"))
    X_test, y_test = data["X_test"], data["y_test"]
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    print(f"  Test: {X_test.shape}, y_test: {y_test.shape}")

    # Praguri
    meta_path = os.path.join(DATA_PROCESSED, "metadata.json")
    with open(meta_path, "r") as f:
        metadata = json.load(f)
    thresholds = metadata["thresholds"]

    results = {}
    predictions = {}

    # Modele DL
    import tensorflow as tf

    dl_models = {
        "LSTM": os.path.join(MODELS_DIR, "lstm.keras"),
        "Transformer": os.path.join(MODELS_DIR, "transformer.keras"),
    }

    for name, path in dl_models.items():
        if not os.path.exists(path):
            print(f"  SKIP: {name} — fisierul nu exista.")
            continue

        model = tf.keras.models.load_model(path)
        y_pred = model.predict(X_test, verbose=0).flatten()
        predictions[name] = y_pred

        eval_results = model.evaluate(X_test, y_test, verbose=0)
        test_loss = float(eval_results[0]) if isinstance(eval_results, list) else float(eval_results)

        m = {
            "mae": mae(y_test, y_pred),
            "mse": mse(y_test, y_pred),
            "rmse": rmse(y_test, y_pred),
            "r2": r2_score(y_test, y_pred),
            "mape": mape(y_test, y_pred),
            "asymmetric_score": asymmetric_score(y_test, y_pred),
            "loss": test_loss
        }
        results[name] = m
        print(f"  {name} — MAE: {m['mae']:.4f}, MSE: {m['mse']:.4f}, Loss: {m['loss']:.4f}, R2: {m['r2']:.4f}")

    # Modele clasice
    X_test_agg = extract_window_features(X_test)

    classical_models = {
        "Random Forest": os.path.join(MODELS_DIR, "random_forest.joblib"),
        "XGBoost": os.path.join(MODELS_DIR, "xgboost.joblib"),
    }

    for name, path in classical_models.items():
        if not os.path.exists(path):
            print(f"  SKIP: {name} — fisierul nu exista.")
            continue

        model = joblib.load(path)
        y_pred = model.predict(X_test_agg).astype(np.float32)
        predictions[name] = y_pred

        classical_mse = mse(y_test, y_pred)
        m = {
            "mae": mae(y_test, y_pred),
            "mse": classical_mse,
            "rmse": rmse(y_test, y_pred),
            "r2": r2_score(y_test, y_pred),
            "mape": mape(y_test, y_pred),
            "asymmetric_score": asymmetric_score(y_test, y_pred),
            "loss": classical_mse
        }
        results[name] = m
        print(f"  {name} — MAE: {m['mae']:.4f}, MSE: {m['mse']:.4f}, R2: {m['r2']:.4f}")

    # Tabel comparativ
    comp_df = pd.DataFrame(results).T
    comp_df.index.name = "Model"
    col_order = ["mae", "mse", "rmse", "r2", "mape", "asymmetric_score", "loss"]
    comp_df = comp_df[[c for c in col_order if c in comp_df.columns]]
    comp_path = os.path.join(REPORTS_METRICS, "model_comparison.csv")
    comp_df.to_csv(comp_path)
    print(f"\n  Comparatie salvata: {comp_path}")
    print(comp_df.to_string())

    # Bar chart MAE/MSE/RMSE
    all_names = list(results.keys())

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    colors = ["#2196F3"] * len(all_names)

    # MAE
    maes = [results[n]["mae"] for n in all_names]
    axes[0].barh(all_names, maes, color=colors)
    axes[0].set_xlabel("MAE")
    axes[0].set_title("MAE per model")
    axes[0].grid(axis="x", alpha=0.3)
    for i, v in enumerate(maes):
        axes[0].text(v + 0.1, i, f"{v:.2f}", va="center", fontsize=9)

    # MSE
    mses = [results[n]["mse"] for n in all_names]
    axes[1].barh(all_names, mses, color=colors)
    axes[1].set_xlabel("MSE")
    axes[1].set_title("MSE per model")
    axes[1].grid(axis="x", alpha=0.3)
    for i, v in enumerate(mses):
        axes[1].text(v + 0.1, i, f"{v:.2f}", va="center", fontsize=9)

    # RMSE
    rmses = [results[n]["rmse"] for n in all_names]
    axes[2].barh(all_names, rmses, color=colors)
    axes[2].set_xlabel("RMSE")
    axes[2].set_title("RMSE per model")
    axes[2].grid(axis="x", alpha=0.3)
    for i, v in enumerate(rmses):
        axes[2].text(v + 0.1, i, f"{v:.2f}", va="center", fontsize=9)

    fig.suptitle("Comparatie modele — Metrici pe setul de test", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS_FIGURES, "model_comparison_bar.png"), dpi=150)
    plt.close(fig)
    print("  Salvat: model_comparison_bar.png")

    # Loss per window
    fig_loss, ax_loss = plt.subplots(figsize=(14, 6))
    model_colors = {
        "LSTM": "#2196F3",
        "Transformer": "#9C27B0",
        "Random Forest": "#4CAF50",
        "XGBoost": "#FF9800",
    }
    for name, y_pred in predictions.items():
        per_window_loss = (y_test - y_pred) ** 2
        window_indices = np.arange(len(per_window_loss))
        window_size = max(1, len(per_window_loss) // 100)
        if len(per_window_loss) > window_size:
            cumsum = np.cumsum(np.insert(per_window_loss, 0, 0))
            rolling_loss = (cumsum[window_size:] - cumsum[:-window_size]) / window_size
            x_vals = np.arange(window_size - 1, len(per_window_loss))
        else:
            rolling_loss = per_window_loss
            x_vals = window_indices
        color = model_colors.get(name, "#607D8B")
        ax_loss.plot(x_vals, rolling_loss, label=name, color=color, linewidth=1.2, alpha=0.85)
    all_losses = np.concatenate([(y_test - yp) ** 2 for yp in predictions.values()])
    y_limit = float(np.percentile(all_losses, 95))
    ax_loss.set_ylim(0, y_limit)
    ax_loss.set_xlabel("Nr. fereastra (test set)", fontsize=12)
    ax_loss.set_ylabel("Loss (MSE per fereastra)", fontsize=12)
    ax_loss.set_title("Loss per fereastra — Comparatie modele", fontsize=14)
    ax_loss.legend(fontsize=10)
    ax_loss.grid(alpha=0.3)
    fig_loss.tight_layout()
    fig_loss.savefig(os.path.join(REPORTS_FIGURES, "loss_per_window.png"), dpi=150)
    plt.close(fig_loss)
    print("  Salvat: loss_per_window.png")

    # Scatter: predicted vs true
    for name, y_pred in predictions.items():
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(y_test, y_pred, alpha=0.15, s=3, color="#2196F3")
        lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
        ax.plot(lims, lims, "--", color="#F44336", linewidth=2, label="Ideal (y=x)")
        ax.set_xlabel("RUL real", fontsize=12)
        ax.set_ylabel("RUL prezis", fontsize=12)
        ax.set_title(f"{name} — Predicted vs True RUL (R2={results[name]['r2']:.3f})", fontsize=13)
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fname = f"pred_vs_true_{name.lower().replace(' ', '_')}.png"
        fig.savefig(os.path.join(REPORTS_FIGURES, fname), dpi=150)
        plt.close(fig)
        print(f"  Salvat: {fname}")

    # Histograme erori
    for name, y_pred in predictions.items():
        errors = y_test - y_pred
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(errors, bins=60, color="#4CAF50", edgecolor="white", alpha=0.85)
        ax.axvline(0, color="#F44336", linestyle="--", linewidth=2)
        ax.set_xlabel("Eroare (Real - Prezis)", fontsize=12)
        ax.set_ylabel("Frecventa", fontsize=12)
        ax.set_title(f"{name} — Distributia erorilor", fontsize=14)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fname = f"error_hist_{name.lower().replace(' ', '_')}.png"
        fig.savefig(os.path.join(REPORTS_FIGURES, fname), dpi=150)
        plt.close(fig)
        print(f"  Salvat: {fname}")

    # Confusion matrix semafor
    zone_labels = {0: "Rosu", 1: "Galben", 2: "Verde"}
    y_true_zones = semaphore_zone(y_test, thresholds)

    for name, y_pred in predictions.items():
        y_pred_zones = semaphore_zone(y_pred, thresholds)
        cm = confusion_matrix_zones(y_true_zones, y_pred_zones)

        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
        ax.set_xticks([0, 1, 2])
        ax.set_yticks([0, 1, 2])
        ax.set_xticklabels(["Rosu", "Galben", "Verde"])
        ax.set_yticklabels(["Rosu", "Galben", "Verde"])
        ax.set_xlabel("Prezis")
        ax.set_ylabel("Real")
        ax.set_title(f"{name} — Confusion Matrix (zone semafor)")

        for i in range(3):
            for j in range(3):
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        fontsize=14, color=color)

        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        fname = f"confusion_matrix_{name.lower().replace(' ', '_')}.png"
        fig.savefig(os.path.join(REPORTS_FIGURES, fname), dpi=150)
        plt.close(fig)
        print(f"  Salvat: {fname}")

    # Best model
    if results:
        best_name = min(results, key=lambda k: results[k]["mae"])
        print(f"\n  BEST MODEL: {best_name} (MAE={results[best_name]['mae']:.4f})")
    else:
        best_name = "N/A"

    metadata["best_model"] = best_name.lower().replace(" ", "_")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    # Salvare metrici per model
    for name, m in results.items():
        slug = name.lower().replace(" ", "_")
        test_path = os.path.join(REPORTS_METRICS, f"{slug}_test_metrics.json")
        with open(test_path, "w") as f:
            json.dump({"model": name, **{f"test_{k}": v for k, v in m.items()}}, f, indent=2)


    print("\n  EVALUARE — OK")


if __name__ == "__main__":
    main()
