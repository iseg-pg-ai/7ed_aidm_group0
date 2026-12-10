import pandas as pd
import numpy as np
from pathlib import Path

# pd.set_option("display.max_columns", None)   # mostrar todas as colunas, sem "..."
# pd.set_option("display.width", 500)          # deixar a linha ir até 250 caracteres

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


# --- Comparar a nossa contagem com a do AirBnB ---

titulo("Comparar a nossa contagem com a do AirBnB")

comparar_colunas = dj["host_n"] == dj["calculated_host_listings_count"]
print(comparar_colunas.value_counts())
print(f"Linhas em que a nossa contagem é maior: {(dj["host_n"] > dj['calculated_host_listings_count']).sum()}")
print("Sample:")
print(dj[~comparar_colunas][["host_id", "host_n", "calculated_host_listings_count"]].sample(10, random_state=42))


# --- Como os anfitriões se distribuem? ---

titulo("Como os anfitriões se distribuem?")

print("Distribuição de anfitriões por quantidade de anúncios por anfitrião (Top 3):")
anfitrioes = dj.drop_duplicates("host_id")
print(anfitrioes.value_counts("host_n").sort_index().head(3))


print()
print(f"Estatísticas:")
print(anfitrioes["host_n"].describe().round(2))

# --- Dividir os anúncios e  hosts por bandas ---

titulo(" Nº anúncios por faixa")

corte = pd.cut(dj["host_n"],
                         bins = [1, 2, 6, 21, np.inf],
                         labels = ["1", "2 a 5", "6 a 20", "mais de 20"],
                         right=False)

dj["host_band"] = corte

print(dj["host_band"].value_counts(sort=False))

titulo("Nº anfitriões por faixa ")

anfitrioes["host_band"] = corte

print(anfitrioes["host_band"].value_counts(sort=False))


# --- A diferença de capacidade ---

titulo("A diferença de capacidade")
em_lisboa = dj["em_lisboa"]
dj["dif_capacidade"] = (dj["accommodates"] - dj["NrUtentes"]).where(em_lisboa)
print(dj["dif_capacidade"].sample(10, random_state=42))
print(f"Nº anúncios que aceitam mais do que o registo: {(dj['dif_capacidade'] > 0).sum()}")
print(f"Nº anúncios que aceitam igual ao registo: {(dj['dif_capacidade'] == 0).sum()}")
print(f"Nº anúncios que aceitam menos do que o registo: {(dj['dif_capacidade'] < 0).sum()}")
print()
print(f"min: {dj["dif_capacidade"].min()}")
print(f"max: {dj["dif_capacidade"].max()}")
print(f"não vazios: {dj["dif_capacidade"].notna().sum()}")

titulo("Calcular os quartis")

q1 = dj["dif_capacidade"].quantile(0.25)
q3 = dj["dif_capacidade"].quantile(0.75)

iqr = q3 - q1
baixo = q1 - 1.5 * iqr
alto = q3 + 1.5 * iqr

comparar = ["room_type", "property_type", "accommodates", "NrUtentes", "Modalidade"]

print(f"Abaixo do limite de baixo: {(dj["dif_capacidade"] < baixo).sum()}")
print(f"Acima do limite de cima: {(dj["dif_capacidade"] > alto).sum()}")

print("Calcular quartis:")
print(f"q1: {q1}, q3: {q3}, iqr: {iqr}, baixo: {baixo}, alto: {alto}")
print()

minimo = dj["dif_capacidade"] == dj["dif_capacidade"].min()
print(dj[minimo][comparar])









