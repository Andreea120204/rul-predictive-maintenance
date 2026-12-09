#!/usr/bin/env bash
# Ruleaza intreg pipeline-ul pe datasetul NASA C-MAPSS (aeronautic).
# La final compara rezultatele cu EVIoT (necesita ca run_eviot.sh sa fi rulat inainte).
# Rulare: bash run_cmapss.sh          (default FD001)
#         bash run_cmapss.sh FD002    (alt subset)
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Comuta tot pipeline-ul pe caile C-MAPSS
export DATASET=cmapss
export CMAPSS_SUBSET="${1:-FD001}"

echo "Pipeline C-MAPSS ($CMAPSS_SUBSET) — estimarea RUL"

# Activeaza virtualenv daca exista
if [ -d ".venv" ]; then
    source .venv/bin/activate
    echo "[OK] Virtualenv activat"
else
    echo "[WARN] Virtualenv nu exista — se foloseste Python-ul din sistem"
fi

echo ""
echo ">>> Preprocesare C-MAPSS ($CMAPSS_SUBSET)"
python -m src.preprocess_cmapss

echo ""
echo ">>> Antrenare LSTM"
python -m src.train_lstm

echo ""
echo ">>> Antrenare Transformer"
python -m src.train_transformer

echo ""
echo ">>> Antrenare modele clasice (Random Forest + XGBoost)"
python -m src.train_classical

echo ""
echo ">>> Evaluare (toate modelele)"
python -m src.evaluate

echo ""
echo ">>> Interpretabilitate (SHAP + attention)"
python -m src.interpretability

echo ""
echo ">>> Comparatie cu datasetul EVIoT"
python -m src.compare_datasets

echo ""
echo "Gata. Rezultate in reports/figures_cmapss/ si reports/metrics_cmapss/"
