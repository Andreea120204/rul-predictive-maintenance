# Verificare proiect: detecteaza dataset-ul, identifica target-ul.
import os
import glob
import pandas as pd
from src.config import DATA_RAW, TARGET_COL


def find_csv(data_dir):
    # Gaseste primul CSV din data/raw.
    candidates = glob.glob(os.path.join(data_dir, "*.csv"))
    if not candidates:
        all_files = glob.glob(os.path.join(data_dir, "*"))
        candidates = [f for f in all_files if os.path.isfile(f)]
    if not candidates:
        raise FileNotFoundError(f"Nu s-a găsit niciun fișier în {data_dir}")
    return candidates[0]


def load_csv_robust(path, nrows=None):
    # Incarca CSV cu fallback pe encoding.
    try:
        return pd.read_csv(path, nrows=nrows)
    except UnicodeDecodeError:
        return pd.read_csv(path, nrows=nrows, encoding="latin-1")


def find_target(df):
    # Gaseste coloana RUL (case-insensitive).
    cols_lower = {c.lower().strip(): c for c in df.columns}
    if "rul" in cols_lower:
        return cols_lower["rul"]
    candidates = [c for key, c in cols_lower.items() if "rul" in key]
    if candidates:
        return candidates[0]
    return None


# Verificare initiala a proiectului: gaseste fisierul CSV, il incarca, confirma ca
# exista coloana RUL (target) si afiseaza primele coloane. Ruleaza inainte de restul pipeline-ului.
def main():
    print("Check project")

    # Gaseste CSV
    csv_path = find_csv(DATA_RAW)
    print(f"  Dataset găsit: {csv_path}")

    # Incarca
    df = load_csv_robust(csv_path)
    print(f"  Shape: {df.shape}")

    # Identifica target
    target = find_target(df)
    if target is None:
        print(f"\n  EROARE: Nu s-a găsit coloana RUL!")
        print(f"  Coloane disponibile: {list(df.columns)}")
        raise SystemExit(1)
    print(f"  Target identificat: '{target}'")

    # Top 20 coloane
    print(f"\n  Top 20 coloane:")
    for i, c in enumerate(df.columns[:20], 1):
        print(f"    {i:2d}. {c} ({df[c].dtype})")


    print("\n  CHECK PROJECT — OK")


if __name__ == "__main__":
    main()
