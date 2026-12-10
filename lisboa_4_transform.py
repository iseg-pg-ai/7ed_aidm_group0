import pandas as pd
import numpy as np
from pathlib import Path

pd.set_option("display.max_columns", None)   # mostrar todas as colunas, sem "..."
pd.set_option("display.width", 500)          # deixar a linha ir até 250 caracteres

DATA = Path(__file__).parent / "data"

def titulo(texto):
    """Imprime uma linha em branco e o título de secção"""
    print()
    print(f"=== {texto} ===")
    print()

dj = pd.read_csv(DATA / "3_joined.csv", parse_dates=["first_review", "last_review"], dtype={"numero": "Int64", "NrRNAL": "Int64", "NrUtentes": "Int64"})
print(dj.shape)
cols = ["numero", "NrRNAL", "NrUtentes", "first_review", "last_review"]
print(dj[cols].dtypes)


# --- Quantos anúncios tem cada host? ---

titulo("Quantos anúncios tem cada host?")

dj["host_n"] = dj.groupby("host_id")["id"].transform("count")
print(dj.shape)
print(f"Nº anúncios: Mínimo ({dj["host_n"].min()}); Máximo ({dj["host_n"].max()})")
