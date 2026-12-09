# Comparatie intre rezultatele pe datasetul EVIoT-PredictiveMaint si NASA C-MAPSS.
# Genereaza tabele si ploturi comparative pentru documentatia lucrarii de licenta.
# Rulare: DATASET=cmapss python -m src.compare_datasets
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import PROJECT_ROOT, REPORTS_FIGURES, REPORTS_METRICS


# Cai fixe catre ambele seturi de rezultate
METRICS_ORIGINAL = os.path.join(PROJECT_ROOT, "reports", "metrics_eviot")
METRICS_CMAPSS = os.path.join(PROJECT_ROOT, "reports", "metrics_cmapss")
FIGURES_OUT = REPORTS_FIGURES  # salvam in directorul activ (cmapss)

MODELS = ["lstm", "transformer", "random_forest", "xgboost"]
MODEL_DISPLAY = {
    "lstm": "LSTM",
    "transformer": "Transformer",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}


def load_test_metrics(metrics_dir):
    # Incarca metricile de test pentru toate modelele dintr-un director.
    results = {}
    for model_slug in MODELS:
        path = os.path.join(metrics_dir, f"{model_slug}_test_metrics.json")
        if os.path.exists(path):
            with open(path, "r") as f:
                data = json.load(f)
            results[model_slug] = data
    return results


# Compara rezultatele modelelor pe cele doua dataseturi (EVIoT vs NASA C-MAPSS):
# incarca metricile de test, genereaza tabele si grafice comparative si verifica daca
# ranking-ul modelelor este consistent intre datele simulate si cele reale.
def main():
    print("COMPARATIE DATASET EVIoT vs C-MAPSS")

    os.makedirs(FIGURES_OUT, exist_ok=True)

    # Verifica daca ambele seturi de metrici exista
    if not os.path.exists(METRICS_ORIGINAL):
        print(f"  [SKIP] Metrici dataset EVIoT nu exista: {METRICS_ORIGINAL}")
        print(f"  Ruleaza mai intai pipeline-ul EVIoT (run_eviot.sh)")
        return

    if not os.path.exists(METRICS_CMAPSS):
        print(f"  [SKIP] Metrici C-MAPSS nu exista: {METRICS_CMAPSS}")
        print(f"  Ruleaza mai intai pipeline-ul C-MAPSS (run_cmapss.sh)")
        return

    orig = load_test_metrics(METRICS_ORIGINAL)
    cmapss = load_test_metrics(METRICS_CMAPSS)

    if not orig or not cmapss:
        print("  [SKIP] Nu sunt suficiente metrici pentru comparatie.")
        return

    common_models = sorted(set(orig.keys()) & set(cmapss.keys()))
    print(f"\n  Modele disponibile in ambele: {[MODEL_DISPLAY[m] for m in common_models]}")

    # Tabel comparativ
    metrics_to_compare = ["test_mae", "test_mse", "test_rmse"]
    rows = []
    for model in common_models:
        name = MODEL_DISPLAY[model]
        for metric in metrics_to_compare:
            val_orig = orig[model].get(metric, float("nan"))
            val_cmapss = cmapss[model].get(metric, float("nan"))
            rows.append({
                "Model": name,
                "Metric": metric.replace("test_", "").upper(),
                "EVIoT-PredictiveMaint": val_orig,
                "C-MAPSS (NASA)": val_cmapss,
            })

    comp_df = pd.DataFrame(rows)
    comp_path = os.path.join(FIGURES_OUT, "comparison_table.csv")
    comp_df.to_csv(comp_path, index=False)
    print(f"\n  Tabel salvat: {comp_path}")
    print(comp_df.to_string(index=False))

    # Bar chart side-by-side
    for metric in metrics_to_compare:
        metric_label = metric.replace("test_", "").upper()

        vals_orig = [orig[m].get(metric, 0) for m in common_models]
        vals_cmapss = [cmapss[m].get(metric, 0) for m in common_models]
        names = [MODEL_DISPLAY[m] for m in common_models]

        x = np.arange(len(names))
        width = 0.35

        fig, ax = plt.subplots(figsize=(10, 6))
        bars1 = ax.bar(x - width / 2, vals_orig, width, label="EVIoT-PredictiveMaint",
                       color="#2196F3", alpha=0.85)
        bars2 = ax.bar(x + width / 2, vals_cmapss, width, label="C-MAPSS (NASA)",
                       color="#FF5722", alpha=0.85)

        ax.set_ylabel(metric_label)
        ax.set_title(f"Comparatie {metric_label} — EVIoT vs C-MAPSS")
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

        # Valori pe bare
        for bar in bars1:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=9)
        for bar in bars2:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=9)

        fig.tight_layout()
        fig.savefig(os.path.join(FIGURES_OUT, f"comparison_{metric_label.lower()}.png"), dpi=150)
        plt.close(fig)
        print(f"  Salvat: comparison_{metric_label.lower()}.png")

    # Radar chart per model
    radar_metrics = ["test_mae", "test_mse", "test_rmse"]
    for model in common_models:
        name = MODEL_DISPLAY[model]
        vals_o = [abs(orig[model].get(m, 0)) for m in radar_metrics]
        vals_c = [abs(cmapss[model].get(m, 0)) for m in radar_metrics]
        labels = [m.replace("test_", "").upper() for m in radar_metrics]

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Grouped bar chart (mai clar decat radar pt 3 metrici)
        x = np.arange(len(labels))
        axes[0].bar(x - 0.2, vals_o, 0.35, label="EVIoT", color="#2196F3", alpha=0.85)
        axes[0].bar(x + 0.2, vals_c, 0.35, label="C-MAPSS", color="#FF5722", alpha=0.85)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(labels)
        axes[0].set_title(f"{name} — Metrici comparate")
        axes[0].legend()
        axes[0].grid(axis="y", alpha=0.3)

        # Diferenta procentuala
        diffs = []
        for vo, vc in zip(vals_o, vals_c):
            if vo > 0:
                diffs.append(((vc - vo) / vo) * 100)
            else:
                diffs.append(0)

        colors = ["#4CAF50" if d < 0 else "#F44336" for d in diffs]
        axes[1].barh(labels, diffs, color=colors)
        axes[1].set_xlabel("Diferenta % (C-MAPSS vs EVIoT)")
        axes[1].set_title(f"{name} — Diferenta relativa")
        axes[1].axvline(0, color="black", linewidth=0.5)
        axes[1].grid(axis="x", alpha=0.3)
        for i, d in enumerate(diffs):
            axes[1].text(d, i, f" {d:+.1f}%", va="center", fontsize=10)

        fig.suptitle(f"Comparatie {name}: EVIoT-PredictiveMaint vs NASA C-MAPSS", fontsize=13)
        fig.tight_layout()
        fig.savefig(os.path.join(FIGURES_OUT, f"comparison_{model}.png"), dpi=150)
        plt.close(fig)
        print(f"  Salvat: comparison_{model}.png")

    # Summary
    print("\n  " + "=" * 56)
    print("  REZUMAT COMPARATIE")
    print("  " + "=" * 56)

    # Best model per dataset
    best_orig = min(orig, key=lambda m: orig[m].get("test_mae", float("inf")))
    best_cmapss = min(cmapss, key=lambda m: cmapss[m].get("test_mae", float("inf")))

    print(f"\n  Best model (MAE) pe EVIoT:     {MODEL_DISPLAY[best_orig]} "
          f"(MAE={orig[best_orig].get('test_mae', 0):.4f})")
    print(f"  Best model (MAE) pe C-MAPSS:   {MODEL_DISPLAY[best_cmapss]} "
          f"(MAE={cmapss[best_cmapss].get('test_mae', 0):.4f})")

    # Consistenta ranking
    rank_orig = sorted(common_models, key=lambda m: orig[m].get("test_mae", float("inf")))
    rank_cmapss = sorted(common_models, key=lambda m: cmapss[m].get("test_mae", float("inf")))

    print(f"\n  Ranking MAE EVIoT:     {' > '.join(MODEL_DISPLAY[m] for m in rank_orig)}")
    print(f"  Ranking MAE C-MAPSS:   {' > '.join(MODEL_DISPLAY[m] for m in rank_cmapss)}")

    if rank_orig == rank_cmapss:
        print("\n  Ranking-ul este CONSISTENT intre cele doua dataset-uri!")
    else:
        print("\n  Ranking-ul DIFERA — modelele au performante relative diferite")
        print("  pe date reale vs simulate.")

    # Salvare summary JSON
    summary = {
        "best_model_eviot": MODEL_DISPLAY[best_orig],
        "best_model_cmapss": MODEL_DISPLAY[best_cmapss],
        "ranking_eviot": [MODEL_DISPLAY[m] for m in rank_orig],
        "ranking_cmapss": [MODEL_DISPLAY[m] for m in rank_cmapss],
        "ranking_consistent": rank_orig == rank_cmapss,
        "metrics": {
            MODEL_DISPLAY[m]: {
                "eviot": {k: v for k, v in orig[m].items() if k.startswith("test_")},
                "cmapss": {k: v for k, v in cmapss[m].items() if k.startswith("test_")}
            }
            for m in common_models
        }
    }
    summary_path = os.path.join(FIGURES_OUT, "comparison_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Summary salvat: {summary_path}")

    print("\n  COMPARATIE — OK")


if __name__ == "__main__":
    main()
