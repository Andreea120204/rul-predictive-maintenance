# Interpretabilitate: SHAP, permutation importance, attention weights.
import os
import json
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    DATA_PROCESSED, MODELS_DIR, REPORTS_FIGURES, SEED
)
from src.train_classical import extract_window_features


def plot_shap_summary(model, X_sample, feature_names, model_name, save_dir):
    # SHAP summary + bar plot pentru modele tree-based.
    import shap

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    fig, ax = plt.subplots(figsize=(12, 10))
    shap.summary_plot(
        shap_values, X_sample,
        feature_names=feature_names,
        max_display=20,
        show=False
    )
    plt.title(f"{model_name} — SHAP Feature Importance (Top 20)", fontsize=13)
    plt.tight_layout()
    fname = f"shap_summary_{model_name.lower().replace(' ', '_')}.png"
    plt.savefig(os.path.join(save_dir, fname), dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  Salvat: {fname}")

    fig, ax = plt.subplots(figsize=(12, 8))
    shap.summary_plot(
        shap_values, X_sample,
        feature_names=feature_names,
        plot_type="bar",
        max_display=20,
        show=False
    )
    plt.title(f"{model_name} — Mean |SHAP| (Top 20)", fontsize=13)
    plt.tight_layout()
    fname = f"shap_bar_{model_name.lower().replace(' ', '_')}.png"
    plt.savefig(os.path.join(save_dir, fname), dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  Salvat: {fname}")

    return shap_values


def plot_attention_weights(model_path, X_sample, save_dir):
    # Heatmap cu attention weights din Transformer.
    import tensorflow as tf

    model = tf.keras.models.load_model(model_path)

    mha_layers = [l for l in model.layers if "mha_block" in l.name]

    if not mha_layers:
        print("  WARN: Nu s-au gasit layere MHA cu prefix 'mha_block'.")
        return

    sample = X_sample[:1]  # un singur exemplu
    attention_maps = []

    try:
        inp = model.input
        attn_outputs = []

        for mha_layer in mha_layers:
            pass

        x = tf.constant(sample, dtype=tf.float32)

        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.InputLayer):
                continue
            elif "mha_block" in layer.name:
                attn_out, attn_weights = layer(x, x, return_attention_scores=True)
                attention_maps.append(attn_weights.numpy())
                x = attn_out
            elif isinstance(layer, tf.keras.layers.Add):
                try:
                    x = layer([x, x])
                except Exception:
                    pass
            else:
                try:
                    x = layer(x)
                except Exception:
                    pass
    except Exception as e:
        print(f"  WARN: Forward pass manual a esuat: {e}")
        try:
            x = tf.constant(sample, dtype=tf.float32)
            for layer in model.layers:
                if isinstance(layer, tf.keras.layers.InputLayer):
                    continue
                elif "mha_block" in layer.name:
                    _, attn_w = layer(x, x, return_attention_scores=True)
                    attention_maps = [attn_w.numpy()]
                    break
                else:
                    try:
                        x = layer(x)
                    except Exception:
                        pass
        except Exception as e2:
            print(f"  WARN: Nu s-au putut extrage attention weights: {e2}")
            return

    if not attention_maps:
        print("  Nu s-au extras attention weights.")
        return

    attn = attention_maps[0]
    if len(attn.shape) == 4:
        attn = attn[0]  # (num_heads, seq_len, seq_len)

    attn_avg = attn.mean(axis=0)
    fig3, ax3 = plt.subplots(figsize=(8, 6))
    im = ax3.imshow(attn_avg, cmap="viridis", aspect="auto")
    ax3.set_xlabel("Key timestep")
    ax3.set_ylabel("Query timestep")
    ax3.set_title("Transformer — Average Attention (Block 1, all heads)")
    fig3.colorbar(im, ax=ax3, shrink=0.8)
    fig3.tight_layout()
    fig3.savefig(os.path.join(save_dir, "attention_avg_heatmap.png"), dpi=150)
    plt.close(fig3)
    print("  Salvat: attention_avg_heatmap.png")


def permutation_importance_dl(model, X_test, y_test, n_repeats=3, n_sample=500):
    # Permutation importance pe date windowed (shuffle pe features, nu timesteps).
    if X_test.shape[0] > n_sample:
        idx = np.random.choice(X_test.shape[0], n_sample, replace=False)
        X_sub = X_test[idx]
        y_sub = y_test[idx]
    else:
        X_sub = X_test
        y_sub = y_test

    baseline_pred = model.predict(X_sub, verbose=0).flatten()
    baseline_mae = float(np.mean(np.abs(y_sub - baseline_pred)))

    n_features = X_sub.shape[2]
    importances = np.zeros(n_features)

    for feat_idx in range(n_features):
        feat_scores = []
        for _ in range(n_repeats):
            X_permuted = X_sub.copy()
            perm_order = np.random.permutation(X_sub.shape[0])
            X_permuted[:, :, feat_idx] = X_sub[perm_order, :, feat_idx]

            perm_pred = model.predict(X_permuted, verbose=0).flatten()
            perm_mae = float(np.mean(np.abs(y_sub - perm_pred)))
            feat_scores.append(perm_mae - baseline_mae)
        importances[feat_idx] = np.mean(feat_scores)

    return importances


def plot_permutation_importance(importances, feature_names, model_name, save_dir, color="#2196F3"):
    # Bar chart cu top 20 features dupa permutation importance.
    top_k = min(20, len(feature_names))
    top_idx = np.argsort(importances)[-top_k:][::-1]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(top_k), importances[top_idx][::-1], color=color)
    ax.set_yticks(range(top_k))
    ax.set_yticklabels([feature_names[i] for i in top_idx][::-1], fontsize=8)
    ax.set_xlabel("Importance (delta MAE)")
    ax.set_title(f"{model_name} — Permutation Importance (Top 20)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    slug = model_name.lower().replace(" ", "_")
    fname = f"{slug}_feature_importance.png"
    fig.savefig(os.path.join(save_dir, fname), dpi=150)
    plt.close(fig)
    print(f"  Salvat: {fname}")


# Pipeline de interpretabilitate: calculeaza SHAP pentru modelele tree-based (RF, XGBoost)
# si permutation importance pentru modelele deep learning (LSTM, Transformer), ca sa arate
# ce features influenteaza cel mai mult predictiile.
def main():
    print("Interpretabilitate (SHAP + permutation importance)")

    os.makedirs(REPORTS_FIGURES, exist_ok=True)
    np.random.seed(SEED)

    # Date
    data = np.load(os.path.join(DATA_PROCESSED, "dataset_windows.npz"))
    X_test = data["X_test"]
    y_test = data["y_test"]

    # Features agregate
    X_test_agg = extract_window_features(X_test)

    meta_path = os.path.join(DATA_PROCESSED, "metadata.json")
    with open(meta_path, "r") as f:
        metadata = json.load(f)
    feature_cols = metadata["feature_cols"]

    classical_meta_path = os.path.join(DATA_PROCESSED, "classical_features_meta.json")
    if os.path.exists(classical_meta_path):
        with open(classical_meta_path, "r") as f:
            classical_meta = json.load(f)
        agg_names = classical_meta["agg_feature_names"]
    else:
        agg_names = []
        for feat in feature_cols:
            for agg in ["mean", "std", "min", "max", "last", "trend"]:
                agg_names.append(f"{feat}_{agg}")

    # Subsample pt SHAP
    n_shap = min(500, X_test_agg.shape[0])
    idx = np.random.choice(X_test_agg.shape[0], n_shap, replace=False)
    X_shap = X_test_agg[idx]

    # SHAP: Random Forest
    rf_path = os.path.join(MODELS_DIR, "random_forest.joblib")
    if os.path.exists(rf_path):
        print("\n  --- SHAP: Random Forest ---")
        rf = joblib.load(rf_path)
        plot_shap_summary(rf, X_shap, agg_names, "Random Forest", REPORTS_FIGURES)
    else:
        print("  SKIP: Random Forest nu exista.")

    # SHAP: XGBoost
    xgb_path = os.path.join(MODELS_DIR, "xgboost.joblib")
    if os.path.exists(xgb_path):
        print("\n  --- SHAP: XGBoost ---")
        xgb = joblib.load(xgb_path)
        plot_shap_summary(xgb, X_shap, agg_names, "XGBoost", REPORTS_FIGURES)
    else:
        print("  SKIP: XGBoost nu exista.")

    # Permutation Importance: LSTM
    import tensorflow as tf
    lstm_path = os.path.join(MODELS_DIR, "lstm.keras")
    if os.path.exists(lstm_path):
        print("\n  --- Permutation Importance: LSTM ---")
        lstm_model = tf.keras.models.load_model(lstm_path)
        lstm_imp = permutation_importance_dl(lstm_model, X_test, y_test)
        plot_permutation_importance(lstm_imp, feature_cols, "LSTM", REPORTS_FIGURES, color="#2196F3")
    else:
        print("  SKIP: LSTM nu exista.")

    # Permutation Importance: Transformer
    transformer_path = os.path.join(MODELS_DIR, "transformer.keras")
    if os.path.exists(transformer_path):
        print("\n  --- Permutation Importance: Transformer ---")
        transformer_model = tf.keras.models.load_model(transformer_path)
        transformer_imp = permutation_importance_dl(transformer_model, X_test, y_test)
        plot_permutation_importance(transformer_imp, feature_cols, "Transformer", REPORTS_FIGURES, color="#9C27B0")
    else:
        print("  SKIP: Transformer nu exista.")

    print("\n  INTERPRETABILITATE — OK")


if __name__ == "__main__":
    main()
