import pandas as pd
from pathlib import Path

DATA = Path(__file__).parent / "data"

def titulo(texto):
    """Imprime uma linha em branco e o título de secção"""
    print()
    print(f"=== {texto} ===")
    print()

df = pd.read_csv(DATA / "1_loaded.csv", parse_dates=["first_review", "last_review"])

print(df.shape)
print(df.dtypes)
