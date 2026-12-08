import pandas as pd
from pathlib import Path

pd.set_option("display.max_columns", None)   # mostrar todas as colunas, sem "..."
pd.set_option("display.width", 500)          # deixar a linha ir até 250 caracteres

DATA = Path(__file__).parent / "data"

def titulo(texto):
    """Imprime uma linha em branco e o título de secção"""
    print()
    print(f"=== {texto} ===")
    print()

df = pd.read_csv(DATA / "2_clean.csv", parse_dates=["first_review", "last_review"])
rn = pd.read_csv(DATA / "Alojamento_Local.csv", usecols=["NrRNAL", "Concelho", "Freguesia", "DataRegisto", "NrUtentes", "Modalidade"], low_memory=False)

print(df.shape)
print(rn.shape)

# print(df["license"].value_counts(dropna=False).head(30))
# print(df["license"].sample(50, random_state=1 ))


