#!/usr/bin/env bash
# Ruleaza intreg pipeline-ul pe datasetul EVIoT (automotive): de la date brute pana la modele antrenate, evaluare si figuri. Rulare: bash run_eviot.sh
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "Pipeline EVIoT — estimarea RUL"

# Activeaza virtualenv daca exista
if [ -d ".venv" ]; then
    source .venv/bin/activate
    echo "[OK] Virtualenv activat"
else
    echo "[WARN] Virtualenv nu exista — se foloseste Python-ul din sistem"
fi

echo ""
echo ">>> Verificare proiect"
python -m src.check_project

echo ""
echo ">>> Analiza exploratorie (EDA)"
python -m src.eda

echo ""
echo ">>> Preprocesare (selectie features + feature engineering + ferestre)"
python -m src.preprocess_eviot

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
echo ">>> Studiu de ablatie"
python -m src.ablation

echo ""
echo ">>> Evaluare (toate modelele)"
python -m src.evaluate

echo ""
echo ">>> Interpretabilitate (SHAP + attention)"
python -m src.interpretability

echo ""
echo "Gata. Porneste aplicatia cu: streamlit run app/app.py"
