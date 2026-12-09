# Analiza exploratorie (EDA) — statistici, distributii, corelatii.
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import DATA_RAW, REPORTS_FIGURES
from src.check_project import find_csv, load_csv_robust, find_target


def detect_time_col(df):
    # Cauta o coloana de tip timestamp in DataFrame.
    for col in df.columns:
        if any(kw in col.lower() for kw in ["timestamp", "time", "date"]):
            try:
                parsed = pd.to_datetime(df[col], errors="coerce")
                if parsed.notna().sum() > len(df) * 0.5:
                    return col
            except Exception:
                continue
    return None


# Analiza exploratorie completa: incarca datasetul, afiseaza statistici descriptive
# si valori lipsa, genereaza distributia RUL, corelatiile si scatter-urile cu cele mai
# corelate features, apoi listeaza features candidate pentru modelare.
def main():
    print("EDA")

    os.makedirs(REPORTS_FIGURES, exist_ok=True)

    # Incarca dataset
    csv_path = find_csv(DATA_RAW)
    df = load_csv_robust(csv_path)
    target = find_target(df)
    print(f"  Dataset: {df.shape}, Target: {target}")

    # Sorteaza dupa timp daca exista
    time_col = detect_time_col(df)
    if time_col:
        df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
        df = df.sort_values(time_col).reset_index(drop=True)
        print(f"  Coloană timp detectată: {time_col}")
    else:
        print("  Nu s-a detectat coloană de timp; se folosește indexul.")

    # Statistici
    print(f"\n  Shape: {df.shape}")
    print(f"  Dtypes:\n{df.dtypes.value_counts().to_string()}")
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False).head(15)
    if len(missing) > 0:
        print(f"\n  Missing values (top 15):\n{missing.to_string()}")
    else:
        print("\n  Nu există valori lipsă.")
    print(f"\n  Describe (numeric):")
    print(df.describe().T.to_string())

    # Coloane numerice
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Distributia RUL
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(df[target].dropna(), bins=60, color="#2196F3", edgecolor="white", alpha=0.85)
    ax.set_xlabel("RUL (Remaining Useful Life)", fontsize=12)
    ax.set_ylabel("Frecvență", fontsize=12)
    ax.set_title("Distribuția RUL", fontsize=14)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS_FIGURES, "hist_RUL.png"), dpi=150)
    plt.close(fig)
    print("  Salvat: hist_RUL.png")

    # RUL in timp
    fig, ax = plt.subplots(figsize=(12, 4))
    x = df[time_col] if time_col else df.index
    ax.plot(x, df[target], linewidth=0.3, color="#FF5722", alpha=0.7)
    ax.set_xlabel(time_col if time_col else "Index", fontsize=12)
    ax.set_ylabel("RUL", fontsize=12)
    ax.set_title("RUL în funcție de timp / ordine", fontsize=14)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS_FIGURES, "rul_over_index_or_time.png"), dpi=150)
    plt.close(fig)
    print("  Salvat: rul_over_index_or_time.png")

    # Heatmap corelatii
    corr_cols = [c for c in numeric_cols if c != target][:19] + [target]
    corr_matrix = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(14, 11))
    im = ax.imshow(corr_matrix.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(corr_cols)))
    ax.set_yticks(range(len(corr_cols)))
    ax.set_xticklabels(corr_cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(corr_cols, fontsize=8)
    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            val = corr_matrix.values[i, j]
            color = "white" if abs(val) > 0.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=6, color=color)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Matricea de corelație (top 20 coloane numerice)", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS_FIGURES, "corr_heatmap.png"), dpi=150)
    plt.close(fig)
    print("  Salvat: corr_heatmap.png")

    # Top 5 features corelate cu RUL
    from src.config import LABEL_LIKE
    exclude_labels = LABEL_LIKE
    corr_with_target = df[numeric_cols].corr()[target].drop(target, errors="ignore")
    # Exclude label-like
    corr_filtered = corr_with_target[
        ~corr_with_target.index.str.lower().str.contains(
            "|".join(exclude_labels)
        )
    ]
    top5 = corr_filtered.abs().sort_values(ascending=False).head(5)
    print(f"\n  Top 5 features corelate cu {target}:")
    for feat, corr_val in top5.items():
        print(f"    {feat}: {corr_filtered[feat]:.4f}")

    for i, feat in enumerate(top5.index):
        fig, ax = plt.subplots(figsize=(8, 5))
        sample = df.sample(min(5000, len(df)), random_state=42)
        ax.scatter(sample[feat], sample[target], alpha=0.2, s=5, color="#4CAF50")
        ax.set_xlabel(feat, fontsize=12)
        ax.set_ylabel(target, fontsize=12)
        corr_val = corr_filtered[feat]
        ax.set_title(f"{feat} vs {target} (r={corr_val:.3f})", fontsize=13)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fname = f"top5_scatter_{i+1}_{feat}.png"
        fig.savefig(os.path.join(REPORTS_FIGURES, fname), dpi=150)
        plt.close(fig)
        print(f"  Salvat: {fname}")

    # Features candidate (top 15)
    top15 = corr_filtered.abs().sort_values(ascending=False).head(15)
    candidate_features = list(top15.index)
    print(f"\n  Features candidate (top 15 corelație):")
    for f in candidate_features:
        print(f"    - {f} (|r|={corr_filtered[f]:.4f})")


    print("\n  EDA — OK")


if __name__ == "__main__":
    main()
