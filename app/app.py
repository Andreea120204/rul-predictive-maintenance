# Aplicatie Streamlit pentru predictia RUL si suport decizional.
# Suporta atat datasetul EVIoT-PredictiveMaint cat si NASA C-MAPSS.
# Rulare: streamlit run app/app.py
import os
import sys
import json
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Adauga root-ul proiectului in path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# Configurare cai per dataset
DATASETS = {
    "eviot": {
        "label": "EVIoT-PredictiveMaint",
        "data_processed": os.path.join(PROJECT_ROOT, "data", "processed_eviot"),
        "models_dir": os.path.join(PROJECT_ROOT, "models_eviot"),
        "figures_dir": os.path.join(PROJECT_ROOT, "reports", "figures_eviot"),
        "metrics_dir": os.path.join(PROJECT_ROOT, "reports", "metrics_eviot"),
        "raw_csv": os.path.join(PROJECT_ROOT, "data", "raw", "eviot.csv"),
        "icon": "\U0001f3cd",
        "title": "Predictia RUL — EVIoT-PredictiveMaint Dataset",
        "subtitle": "Modele: LSTM, Transformer, Random Forest, XGBoost",
        "rul_unit": "cicluri operationale",
        "decisions": {
            "green": "Stare buna, nu necesita interventie",
            "yellow": "Uzura moderata — de monitorizat",
            "red": "Uzura critica — necesita inlocuire",
        },
    },
    "cmapss": {
        "label": "NASA C-MAPSS (Turbofan)",
        "data_processed": os.path.join(PROJECT_ROOT, "data", "processed_cmapss"),
        "models_dir": os.path.join(PROJECT_ROOT, "models_cmapss"),
        "figures_dir": os.path.join(PROJECT_ROOT, "reports", "figures_cmapss"),
        "metrics_dir": os.path.join(PROJECT_ROOT, "reports", "metrics_cmapss"),
        "raw_csv": None,
        "icon": "\u2708",
        "title": "Predictia RUL — NASA C-MAPSS Turbofan",
        "subtitle": "Modele: LSTM, Transformer, Random Forest, XGBoost",
        "rul_unit": "cicluri operationale",
        "decisions": {
            "green": "Stare buna, functionare normala",
            "yellow": "Degradare moderata — de monitorizat",
            "red": "Degradare avansata — necesita interventie",
        },
    },
}


def load_resources(ds_config):
    # Incarca metadata, scaler si modelele disponibile.
    meta_path = os.path.join(ds_config["data_processed"], "metadata.json")
    with open(meta_path, "r") as f:
        metadata = json.load(f)

    scaler = joblib.load(os.path.join(ds_config["data_processed"], "scaler.joblib"))

    models = {}

    # Deep learning models
    for name, fname in [("LSTM", "lstm.keras"), ("Transformer", "transformer.keras")]:
        path = os.path.join(ds_config["models_dir"], fname)
        if os.path.exists(path):
            import tensorflow as tf
            models[name] = {"model": tf.keras.models.load_model(path), "type": "dl"}

    # Classical models
    for name, fname in [("Random Forest", "random_forest.joblib"),
                         ("XGBoost", "xgboost.joblib")]:
        path = os.path.join(ds_config["models_dir"], fname)
        if os.path.exists(path):
            models[name] = {"model": joblib.load(path), "type": "classical"}

    return metadata, scaler, models


def extract_window_features_single(X_windows):
    # Extrage features agregate dintr-un set de windows (pentru modele clasice).
    n_windows, seq_len, n_features = X_windows.shape
    features_list = []
    for feat_idx in range(n_features):
        data = X_windows[:, :, feat_idx]
        feat_mean = data.mean(axis=1)
        feat_std = data.std(axis=1)
        feat_min = data.min(axis=1)
        feat_max = data.max(axis=1)
        feat_last = data[:, -1]
        x = np.arange(seq_len, dtype=np.float32)
        x_mean = x.mean()
        x_var = ((x - x_mean) ** 2).sum()
        feat_trend = ((data - data.mean(axis=1, keepdims=True)) * (x - x_mean)).sum(axis=1) / (x_var + 1e-8)
        features_list.extend([feat_mean, feat_std, feat_min, feat_max, feat_last, feat_trend])
    return np.column_stack(features_list).astype(np.float32)


def preprocess_upload(df, metadata, scaler):
    # Preproceseaza datele uploadate.
    # Setam valori neutre pentru cycle features (daca e datasetul EVIoT)
    for cycle_col in ["cycle_position", "time_since_failure", "cycle_length_norm"]:
        if cycle_col in metadata.get("feature_cols", []) and cycle_col not in df.columns:
            df[cycle_col] = 0.5

    feature_cols = metadata["feature_cols"]
    base_cols = metadata.get("base_feature_cols", feature_cols)
    derived_cols = metadata.get("derived_feature_cols", [])

    # Verificam coloanele de baza
    missing_base = [c for c in base_cols if c not in df.columns]
    if missing_base:
        return None, None, missing_base

    # Adauga features derivate daca lipsesc
    for col in derived_cols:
        if col not in df.columns:
            # Rolling features
            if "_rmean_" in col or "_rstd_" in col:
                parts = col.rsplit("_", 2)
                base_feat = parts[0]
                agg = parts[1]
                window = int(parts[2])
                if base_feat in df.columns:
                    if agg == "rmean":
                        df[col] = df[base_feat].rolling(window=window, min_periods=1).mean()
                    elif agg == "rstd":
                        df[col] = df[base_feat].rolling(window=window, min_periods=1).std().fillna(0)
            elif "_diff" in col:
                base_feat = col.replace("_diff", "")
                if base_feat in df.columns:
                    df[col] = df[base_feat].diff().fillna(0)
            elif "_x_" in col:
                parts = col.split("_x_")
                if len(parts) == 2 and parts[0] in df.columns and parts[1] in df.columns:
                    df[col] = df[parts[0]] * df[parts[1]]

    # Verificam ca avem destule coloane
    available_cols = [c for c in feature_cols if c in df.columns]
    if len(available_cols) < len(feature_cols) * 0.8:
        missing = [c for c in feature_cols if c not in df.columns]
        return None, None, missing

    # Fill missing derived columns with 0
    for c in feature_cols:
        if c not in df.columns:
            df[c] = 0.0

    # Selecteaza features
    X = df[feature_cols].copy()
    X = X.ffill().bfill().fillna(0)

    # Scalare
    X_scaled = scaler.transform(X.values)

    # Windowing
    seq_len = metadata["seq_len"]
    stride = 1

    if len(X_scaled) < seq_len:
        return None, None, f"Date insuficiente: {len(X_scaled)} randuri, minim necesar: {seq_len}"

    windows = []
    for i in range(0, len(X_scaled) - seq_len + 1, stride):
        windows.append(X_scaled[i:i + seq_len])

    X_windows = np.array(windows, dtype=np.float32)
    return X_windows, X, None


def get_decision(rul_value, thresholds, decisions):
    # Returneaza decizia pe baza pragurilor.
    green = thresholds["green_above"]
    red = thresholds["red_below"]

    if rul_value > green:
        return "VERDE", "#4CAF50", decisions["green"]
    elif rul_value > red:
        return "GALBEN", "#FF9800", decisions["yellow"]
    else:
        return "ROSU", "#F44336", decisions["red"]


# Punctul de intrare al aplicatiei Streamlit: construieste interfata cu tab-uri
# (Predictie, Comparatie Modele, Feature Importance, Comparatie Datasets), permite
# incarcarea unui CSV de telemetrie, ruleaza modelul ales si afiseaza RUL-ul prezis
# impreuna cu decizia semafor (verde/galben/rosu).
def main():
    st.set_page_config(
        page_title="Predictie RUL",
        page_icon="\U0001f527",
        layout="wide"
    )

    # Sidebar: selectie dataset
    st.sidebar.header("Dataset")

    # Verificam ce dataset-uri au date procesate
    available_ds = {}
    for key, cfg in DATASETS.items():
        meta_path = os.path.join(cfg["data_processed"], "metadata.json")
        if os.path.exists(meta_path):
            available_ds[key] = cfg

    if not available_ds:
        st.error("Niciun dataset procesat gasit. Rulati pipeline-ul (run_eviot.sh sau run_cmapss.sh).")
        return

    ds_key = st.sidebar.radio(
        "Alege datasetul:",
        list(available_ds.keys()),
        format_func=lambda k: available_ds[k]["label"],
        index=list(available_ds.keys()).index("cmapss") if "cmapss" in available_ds else 0,
    )
    ds_config = available_ds[ds_key]

    # Titlu
    st.title(ds_config["title"])
    st.markdown(f"**{ds_config['subtitle']}** — LSTM, Transformer, Random Forest, XGBoost")
    st.markdown("---")

    # Incarcare resurse
    cache_key = f"resources_{ds_key}"
    if cache_key not in st.session_state:
        try:
            metadata, scaler, models = load_resources(ds_config)
            st.session_state[cache_key] = (metadata, scaler, models)
        except Exception as e:
            st.error(f"Eroare la incarcarea resurselor: {e}")
            st.info(f"Asigurati-va ca ati rulat pipeline-ul pentru {ds_config['label']}.")
            return

    metadata, scaler, models = st.session_state[cache_key]

    if not models:
        st.error(f"Nu s-au gasit modele antrenate in {ds_config['models_dir']}/")
        return

    # Tabs
    tabs = ["Predictie", "Comparatie Modele", "Feature Importance"]
    # Adauga tab comparatie dataset-uri daca ambele exista
    both_exist = "eviot" in available_ds and "cmapss" in available_ds
    if both_exist:
        tabs.append("Comparatie Datasets")

    tab_objects = st.tabs(tabs)
    tab_predict = tab_objects[0]
    tab_compare = tab_objects[1]
    tab_shap = tab_objects[2]
    tab_ds_compare = tab_objects[3] if both_exist else None

    FIGURES_DIR = ds_config["figures_dir"]
    METRICS_DIR = ds_config["metrics_dir"]
    DATA_PROCESSED = ds_config["data_processed"]

    # Tab 1: predictie
    with tab_predict:
        # Sidebar — configurare model
        st.sidebar.markdown("---")
        st.sidebar.header("Configurare")

        model_options = list(models.keys())
        selected_model = st.sidebar.selectbox("Model:", model_options, index=0)

        st.sidebar.markdown("---")
        st.sidebar.markdown("**Features de baza necesare:**")
        base_cols = metadata.get("base_feature_cols", metadata["feature_cols"])
        for f in base_cols[:15]:
            # Adauga descrierea senzorului C-MAPSS daca exista
            desc = metadata.get("sensor_descriptions", {}).get(f, "")
            label = f"`{f}`" + (f" — {desc}" if desc else "")
            st.sidebar.markdown(f"- {label}")
        if len(base_cols) > 15:
            st.sidebar.markdown(f"- ... si inca {len(base_cols) - 15}")

        st.sidebar.markdown("---")
        st.sidebar.markdown(f"**Seq length:** {metadata['seq_len']}")
        th = metadata["thresholds"]
        st.sidebar.markdown(f"**Praguri semafor:**")
        st.sidebar.markdown(f"- Verde: > {th['green_above']:.1f}")
        st.sidebar.markdown(f"- Galben: {th['red_below']:.1f} - {th['green_above']:.1f}")
        st.sidebar.markdown(f"- Rosu: < {th['red_below']:.1f}")

        # Upload CSV
        st.header("1. Incarcati datele de telemetrie")
        uploaded = st.file_uploader("CSV cu date de telemetrie", type=["csv"])

        if uploaded is not None:
            try:
                df = pd.read_csv(uploaded)
            except Exception:
                df = pd.read_csv(uploaded, encoding="latin-1")

            st.success(f"Fisier incarcat: {df.shape[0]} randuri x {df.shape[1]} coloane")

            with st.expander("Preview date", expanded=False):
                st.dataframe(df.head(20))

            # Preprocess
            X_windows, X_features, error = preprocess_upload(df, metadata, scaler)

            if error is not None:
                if isinstance(error, list):
                    st.error(f"Coloane lipsa: {error}")
                    st.info(f"Coloanele necesare sunt: {base_cols}")
                else:
                    st.error(str(error))
                return

            st.success(f"Preprocesare reusita: {X_windows.shape[0]} ferestre create")

            # Predictie cu modelul selectat
            model_info = models[selected_model]
            model_obj = model_info["model"]

            st.header("2. Rezultate predictie")

            with st.spinner("Se calculeaza predictiile..."):
                if model_info["type"] == "dl":
                    preds = model_obj.predict(X_windows, verbose=0).flatten()
                else:
                    X_agg = extract_window_features_single(X_windows)
                    preds = model_obj.predict(X_agg).flatten()

            last_rul = float(preds[-1])
            status, color, recommendation = get_decision(
                last_rul, metadata["thresholds"], ds_config["decisions"]
            )

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("RUL prezis (ultima fereastra)", f"{last_rul:.1f}")
            with col2:
                st.metric("Status", status)
            with col3:
                st.metric("Model folosit", selected_model)

            # Status colorat
            st.markdown(
                f'<div style="background-color:{color};padding:20px;border-radius:10px;'
                f'color:white;font-size:18px;text-align:center;">'
                f'<b>{status}</b> — {recommendation}</div>',
                unsafe_allow_html=True
            )

            st.markdown("---")

            # Grafic RUL
            st.header("3. Evolutia RUL prezis")
            fig, ax = plt.subplots(figsize=(12, 4))
            ax.plot(preds, color="#2196F3", linewidth=1)
            ax.axhline(y=th["green_above"], color="#4CAF50", linestyle="--",
                        label=f"Prag verde ({th['green_above']:.0f})", alpha=0.7)
            ax.axhline(y=th["red_below"], color="#F44336", linestyle="--",
                        label=f"Prag rosu ({th['red_below']:.0f})", alpha=0.7)
            ax.fill_between(range(len(preds)), th["green_above"],
                            max(preds.max(), th["green_above"]) * 1.1,
                            alpha=0.1, color="#4CAF50")
            ax.fill_between(range(len(preds)), th["red_below"],
                            th["green_above"], alpha=0.1, color="#FF9800")
            ax.fill_between(range(len(preds)), 0, th["red_below"],
                            alpha=0.1, color="#F44336")
            ax.set_xlabel("Fereastra temporala")
            ax.set_ylabel("RUL prezis (cicluri)")
            ax.set_title(f"Evolutia RUL prezis — {selected_model}")
            ax.legend()
            ax.grid(alpha=0.3)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.header("4. Degradare progresiva — un singur ciclu")
            seq_len = metadata["seq_len"]
            cycles = np.arange(seq_len, seq_len + len(preds))
            smooth_w = max(5, min(15, len(preds) // 10))
            preds_smooth = pd.Series(preds).rolling(
                window=smooth_w, min_periods=1, center=True
            ).mean().values

            fig_se, ax_se = plt.subplots(figsize=(12, 4.5))
            ax_se.fill_between(cycles, th["green_above"],
                               max(preds.max(), th["green_above"]) * 1.05,
                               alpha=0.08, color="#4CAF50")
            ax_se.fill_between(cycles, th["red_below"], th["green_above"],
                               alpha=0.08, color="#FF9800")
            ax_se.fill_between(cycles, 0, th["red_below"],
                               alpha=0.08, color="#F44336")

            ax_se.scatter(cycles, preds, s=10, color="#90CAF9",
                          alpha=0.5, label="RUL prezis (raw)")
            ax_se.plot(cycles, preds_smooth, color="#1565C0", linewidth=2.2,
                       label=f"Tendinta (rolling mean, w={smooth_w})")
            ax_se.axhline(y=th["green_above"], color="#4CAF50",
                          linestyle="--", alpha=0.6,
                          label=f"Prag verde ({th['green_above']:.0f})")
            ax_se.axhline(y=th["red_below"], color="#F44336",
                          linestyle="--", alpha=0.6,
                          label=f"Prag rosu ({th['red_below']:.0f})")

            ax_se.scatter([cycles[0]], [preds[0]], s=80, color="#4CAF50",
                          zorder=5, edgecolor="black", label="Start")
            ax_se.scatter([cycles[-1]], [preds[-1]], s=80, color="#F44336",
                          zorder=5, edgecolor="black", label="End")

            ax_se.set_xlabel("Ciclu operational")
            ax_se.set_ylabel("RUL prezis (cicluri)")
            ax_se.set_title(
                f"Degradare RUL pentru un singur ciclu — {selected_model} "
                f"(start: {preds[0]:.1f} -> end: {preds[-1]:.1f})"
            )
            ax_se.legend(loc="upper right", fontsize=8)
            ax_se.grid(alpha=0.3)
            fig_se.tight_layout()
            st.pyplot(fig_se)
            plt.close(fig_se)

            # Export CSV
            st.header("5. Export rezultate")
            export_df = pd.DataFrame({
                "window_index": range(len(preds)),
                "rul_predicted": preds,
                "status": [get_decision(p, metadata["thresholds"], ds_config["decisions"])[0]
                           for p in preds]
            })
            csv_export = export_df.to_csv(index=False)
            st.download_button(
                label="Descarca rezultatele ca CSV",
                data=csv_export,
                file_name="rul_predictions.csv",
                mime="text/csv"
            )

        else:
            st.info("Incarcati un fisier CSV cu date de telemetrie pentru a incepe predictia.")

        # Referinta: RUL real vs prezis pe setul de test
        st.markdown("---")
        st.header("Referinta — RUL real vs prezis (test set)")
        test_data_path = os.path.join(DATA_PROCESSED, "dataset_windows.npz")
        if os.path.exists(test_data_path) and selected_model in models:
            data = np.load(test_data_path)
            X_test_ref, y_test_ref = data["X_test"], data["y_test"]

            model_info = models[selected_model]
            model_obj = model_info["model"]

            with st.spinner(f"Se calculeaza predictiile {selected_model} pe test set..."):
                if model_info["type"] == "dl":
                    preds_ref = model_obj.predict(X_test_ref, verbose=0).flatten()
                else:
                    X_agg_ref = extract_window_features_single(X_test_ref)
                    preds_ref = model_obj.predict(X_agg_ref).flatten()

            n_total = len(y_test_ref)

            # Slider
            n_show = st.slider(
                "Numar de ferestre afisate", min_value=50, max_value=n_total,
                value=min(500, n_total), step=50,
                help="Alege cate puncte sa apara in grafic (din totalul de test)"
            )

            idx = np.linspace(0, n_total - 1, n_show, dtype=int)
            y_real_sub = y_test_ref[idx]
            y_pred_sub = preds_ref[idx]

            fig_line, ax_line = plt.subplots(figsize=(14, 5))
            ax_line.plot(y_real_sub, color="#2196F3", linewidth=1.0, alpha=0.8, label="RUL real")
            ax_line.plot(y_pred_sub, color="#FF5722", linewidth=1.0, alpha=0.8, label="RUL prezis")
            ax_line.axhline(y=th["green_above"], color="#4CAF50", linestyle="--", alpha=0.4)
            ax_line.axhline(y=th["red_below"], color="#F44336", linestyle="--", alpha=0.4)
            ax_line.set_xlabel("Fereastra (test set)")
            ax_line.set_ylabel("RUL (cicluri)")
            ax_line.set_title(f"{selected_model} — RUL real vs prezis ({n_show} din {n_total} ferestre)")
            ax_line.legend()
            ax_line.grid(alpha=0.3)
            fig_line.tight_layout()
            st.pyplot(fig_line)
            plt.close(fig_line)

    # Tab 2: comparatie modele
    with tab_compare:
        st.header(f"Comparatie intre modele — {ds_config['label']}")

        comp_path = os.path.join(METRICS_DIR, "model_comparison.csv")
        if os.path.exists(comp_path):
            comp_df = pd.read_csv(comp_path, index_col=0)
            if "Mean Baseline" in comp_df.index:
                comp_df = comp_df.drop("Mean Baseline")

            # Tabel
            st.subheader("Tabel comparativ — Metrici pe setul de test")
            highlight_cols = [c for c in ["mae", "mse", "rmse", "loss"] if c in comp_df.columns]
            st.dataframe(
                comp_df.style
                .highlight_min(axis=0, subset=highlight_cols, color="#c8e6c9")
                .format("{:.4f}")
            )

            # Bar chart comparativ
            fig_path = os.path.join(FIGURES_DIR, "model_comparison_bar.png")
            if os.path.exists(fig_path):
                st.subheader("Comparatie vizuala MAE / MSE / RMSE")
                st.image(fig_path)

            # Loss per window
            loss_path = os.path.join(FIGURES_DIR, "loss_per_window.png")
            if os.path.exists(loss_path):
                st.subheader("Loss per fereastra — Comparatie modele")
                st.image(loss_path)

            # Learning Curves
            st.subheader("Learning Curves — Train vs Validation")

            x_labels = {
                "LSTM": "Epoch", "Transformer": "Epoch",
                "Random Forest": "Nr. estimatori", "XGBoost": "Boosting Round"
            }

            for model_name, hist_file in [("LSTM", "lstm_history.json"),
                                           ("Transformer", "transformer_history.json"),
                                           ("Random Forest", "rf_history.json"),
                                           ("XGBoost", "xgboost_history.json")]:
                hist_path = os.path.join(METRICS_DIR, hist_file)
                if os.path.exists(hist_path):
                    with open(hist_path, "r") as f:
                        hist = json.load(f)
                    x_range = range(1, len(hist["loss"]) + 1)
                    x_lab = x_labels.get(model_name, "Iteratie")

                    fig_lc, axes_lc = plt.subplots(1, 3, figsize=(18, 5))

                    axes_lc[0].plot(x_range, hist["loss"], label="Train Loss", color="#2196F3")
                    axes_lc[0].plot(x_range, hist["val_loss"], label="Val Loss", color="#FF5722")
                    axes_lc[0].set_xlabel(x_lab)
                    axes_lc[0].set_ylabel("Loss (MSE)")
                    axes_lc[0].set_title(f"{model_name} — Loss")
                    axes_lc[0].legend()
                    axes_lc[0].grid(alpha=0.3)

                    axes_lc[1].plot(x_range, hist["mae"], label="Train MAE", color="#2196F3")
                    axes_lc[1].plot(x_range, hist["val_mae"], label="Val MAE", color="#FF5722")
                    axes_lc[1].set_xlabel(x_lab)
                    axes_lc[1].set_ylabel("MAE")
                    axes_lc[1].set_title(f"{model_name} — MAE")
                    axes_lc[1].legend()
                    axes_lc[1].grid(alpha=0.3)

                    axes_lc[2].plot(x_range, hist["loss"], label="Train MSE", color="#2196F3")
                    axes_lc[2].plot(x_range, hist["val_loss"], label="Val MSE", color="#FF5722")
                    axes_lc[2].set_xlabel(x_lab)
                    axes_lc[2].set_ylabel("MSE")
                    axes_lc[2].set_title(f"{model_name} — MSE")
                    axes_lc[2].legend()
                    axes_lc[2].grid(alpha=0.3)

                    fig_lc.suptitle(f"{model_name} Learning Curves", fontsize=14)
                    fig_lc.tight_layout()
                    st.pyplot(fig_lc)
                    plt.close(fig_lc)

            # Confusion Matrix
            st.subheader("Confusion Matrix — Zone semafor")
            cm_slugs = ["lstm", "transformer", "random_forest", "xgboost"]
            cm_files = [os.path.join(FIGURES_DIR, f"confusion_matrix_{s}.png") for s in cm_slugs]
            cm_existing = [p for p in cm_files if os.path.exists(p)]
            for i in range(0, len(cm_existing), 2):
                cols = st.columns(2)
                cols[0].image(cm_existing[i])
                if i + 1 < len(cm_existing):
                    cols[1].image(cm_existing[i + 1])

        else:
            st.warning("Fisierul model_comparison.csv nu exista. Rulati pipeline-ul complet.")

        # Ablation Study
        ablation_path = os.path.join(METRICS_DIR, "ablation.csv")
        if os.path.exists(ablation_path):
            st.subheader("Ablation Study — Subseturi de features")
            abl_df = pd.read_csv(ablation_path)
            st.dataframe(abl_df)
            abl_fig_path = os.path.join(FIGURES_DIR, "ablation_comparison.png")
            if os.path.exists(abl_fig_path):
                st.image(abl_fig_path)

    # Tab 3: feature importance
    with tab_shap:
        st.header("Feature Importance — Top 20 per model")

        fi_map = {
            "Random Forest": "rf_feature_importance.png",
            "XGBoost": "xgb_feature_importance.png",
            "LSTM": "lstm_feature_importance.png",
            "Transformer": "transformer_feature_importance.png",
        }

        fi_comp_path = os.path.join(METRICS_DIR, "model_comparison.csv")
        if os.path.exists(fi_comp_path):
            fi_comp = pd.read_csv(fi_comp_path, index_col=0)
            if "Mean Baseline" in fi_comp.index:
                fi_comp = fi_comp.drop("Mean Baseline")

            if "mae" in fi_comp.columns and len(fi_comp) > 0:
                best_name = fi_comp["mae"].idxmin()
                fname = fi_map.get(best_name)
                if fname:
                    fpath = os.path.join(FIGURES_DIR, fname)
                    if os.path.exists(fpath):
                        st.image(fpath)
                    else:
                        st.warning(f"Nu s-a gasit fisierul {fname} in {FIGURES_DIR}.")
                else:
                    st.warning(f"Nu exista mapping de feature importance pentru {best_name}.")
            else:
                st.warning("Coloana 'mae' lipseste din model_comparison.csv.")
        else:
            st.warning("Fisierul model_comparison.csv nu exista. Rulati pipeline-ul complet.")

    # Tab 4: comparatie datasets
    if tab_ds_compare is not None:
        with tab_ds_compare:
            st.header("Comparatie: EVIoT-PredictiveMaint vs NASA C-MAPSS")
            st.markdown("Performanta modelelor pe EVIoT-PredictiveMaint vs NASA C-MAPSS.")

            # Incarca comparison summary daca exista
            comp_figures = os.path.join(PROJECT_ROOT, "reports", "figures_cmapss")
            summary_path = os.path.join(comp_figures, "comparison_summary.json")

            if os.path.exists(summary_path):
                with open(summary_path, "r") as f:
                    summary = json.load(f)

                # Key findings
                st.subheader("Rezultate cheie")
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Best model (EVIoT)",
                              summary.get("best_model_eviot", "N/A"))
                    rank = summary.get("ranking_eviot", [])
                    if rank:
                        st.markdown(f"**Ranking MAE:** {' > '.join(rank)}")
                with col2:
                    st.metric("Best model (C-MAPSS)",
                              summary.get("best_model_cmapss", "N/A"))
                    rank = summary.get("ranking_cmapss", [])
                    if rank:
                        st.markdown(f"**Ranking MAE:** {' > '.join(rank)}")

                consistent = summary.get("ranking_consistent", False)
                if consistent:
                    st.success("Ranking-ul este CONSISTENT intre cele doua dataset-uri!")
                else:
                    st.warning(
                        "Ranking-ul DIFERA — pe date reale, modelele deep learning "
                        "(Transformer) capteaza mai bine degradarea temporala decat "
                        "modelele clasice."
                    )

                # Tabel comparativ detaliat
                st.subheader("Metrici detaliate")
                table_path = os.path.join(comp_figures, "comparison_table.csv")
                if os.path.exists(table_path):
                    table_df = pd.read_csv(table_path)
                    fmt = {
                        "EVIoT-PredictiveMaint": "{:.4f}",
                        "C-MAPSS (NASA)": "{:.4f}",
                    }
                    if "MSE" in table_df.columns:
                        fmt["MSE"] = "{:.4f}"
                    st.dataframe(table_df.style.format(fmt))

                # Per model comparison
                st.subheader("Comparatie per model")
                per_model = [
                    ("comparison_lstm.png", "LSTM"),
                    ("comparison_transformer.png", "Transformer"),
                    ("comparison_random_forest.png", "Random Forest"),
                    ("comparison_xgboost.png", "XGBoost"),
                ]
                for i in range(0, len(per_model), 2):
                    cols = st.columns(2)
                    for j in range(2):
                        if i + j < len(per_model):
                            fname, title = per_model[i + j]
                            fpath = os.path.join(comp_figures, fname)
                            if os.path.exists(fpath):
                                cols[j].image(fpath, caption=title)

            else:
                st.warning(
                    "Comparatia nu a fost generata inca. "
                    "Rulati `DATASET=cmapss python -m src.compare_datasets` "
                    "dupa ce ambele pipeline-uri au fost executate."
                )


if __name__ == "__main__":
    main()
