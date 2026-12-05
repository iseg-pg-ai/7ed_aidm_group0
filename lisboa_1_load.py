"""Parte 1, Load: lê os anúncios do Inside Airbnb e o RNAL, fica só com os
anúncios do concelho de Lisboa, cria price_num e grava 1_loaded.csv."""

from pathlib import Path
import pandas as pd

DATA = Path(__file__).parent / "data"

# --- Ler os ficheiros ---
# Anúncios recolhidos de 19 a 22 set 2026; RNAL descarregado a 3 dez 2026.

listings = pd.read_csv(DATA / "listings.csv.gz", low_memory=False)
rnal = pd.read_csv(DATA / "Alojamento_Local.csv", low_memory=False)

# --- Primeiro olhar ---
# (tamanho das tabelas, colunas vazias)

empty = listings.columns[listings.isna().all()]
print(f"Colunas completamente vazias: {len(empty)}: {empty}")

print(f"AirBnB dataset shape: {listings.shape}")
print(f"RNAL shape: {rnal.shape}")

# listings.info()

# --- Filtrar apenas o concelho de Lisboa, só nos anúncios AirBnB ---
# O dataset contém os concelhos vizinhos, por isso foram removidos.

mask = listings["neighbourhood_group_cleansed"] == "Lisboa"
print(f"Número de anúncios antes da filtragem: {len(listings)}")

listings = listings[mask]
print(f"Número de anúncios depois da filtragem: {len(listings)}")


# --- Preço como número ---
# O price é uma string ("$1,046.33"). Convertemos para float.

clean_price = listings["price"].str.replace("$", "").str.replace(",", "")
listings["price_num"] = clean_price.astype(float)

print(f"Novo data type do preço: {listings["price_num"].dtype}")
print(f"Antes e depois da conversão para float:") 
print(listings[["price", "price_num"]].head())

# Verificar se a conversão de valores de milhar (com ",") é bem feita.
# Um número fica com os mesmos dígitos depois da conversão.

price_mask = listings["price_num"] > 1000
expensive = listings[price_mask]
print(f"Alguns valores > 1000:")
print(expensive[["price", "price_num"]].head())
print(f"Total valores > 1000 encontrados no dataset: {price_mask.sum()}")
print(f"Total valores > 1000 contidos na filtragem: {len(expensive)}")

print(f"Total linhas vazias: price: {(listings["price"].isna().sum())}, price_num: {(listings["price_num"].isna().sum())}")
print(f"Preços mínimo e máximo encontrados: {listings["price_num"].min()}, {listings["price_num"].max()}")


# --- Corrigir nomes de freguesias ---

correccoes = {"Misericrdia": "Misericórdia",
              "Santo Antnio": "Santo António",
              "So Vicente": "São Vicente",
              "Penha de Frana": "Penha de França",
              "Parque das Naes": "Parque das Nações",
              "Alcntara": "Alcântara",
              "Belm": "Belém",
              "So Domingos de Benfica": "São Domingos de Benfica"}

listings["neighbourhood_cleansed_ok"] = listings["neighbourhood_cleansed"].replace(correccoes)
print("Comparar freguesias antes e depois:")
print(listings[["neighbourhood_cleansed", "neighbourhood_cleansed_ok"]].head(20))
print(f"Nº freguesias - Antes:")
print(listings["neighbourhood_cleansed"].value_counts()) 
print(f"Nº freguesias - Depois:")
print(listings["neighbourhood_cleansed_ok"].value_counts())

# --- Colunas a guardar ---

cols_to_keep = ["id", 
                "license", "host_id", 
                "calculated_host_listings_count",
                "neighbourhood_group_cleansed",
                "neighbourhood_cleansed",
                "neighbourhood_cleansed_ok",
                "room_type",
                "price_num",
                "accommodates",
                "first_review",
                "last_review",
                "availability_365",
                "number_of_reviews_ltm",
                "property_type",
                "name",
                "latitude",
                "longitude"]

print(f"Primeiras 10 linhas das colunas selecionadas:")
print(listings[cols_to_keep].head(10))


tipos = {"id": "identificador", 
        "license": "identificador",
        "host_id": "identificador", 
        "calculated_host_listings_count": "contagem",
        "neighbourhood_group_cleansed": "categoria",
        "neighbourhood_cleansed": "categoria",
        "neighbourhood_cleansed_ok": "categoria",
        "room_type": "categoria",
        "price_num": "medida",
        "accommodates": "contagem",
        "first_review": "data (temporal)",
        "last_review": "data (temporal)",
        "availability_365": "contagem",
        "number_of_reviews_ltm": "contagem",
        "property_type": "categoria",
        "name": "texto livre",
        "latitude": "medida",
        "longitude": "medida"}

for coluna, tipo in tipos.items():
    print(f"{coluna} | {tipo} | {listings[coluna].dtype}")

# --- Verificação da leitura das datas das reviews ---

first_review_date_conversion = pd.to_datetime(listings["first_review"])
print(f"First Review - Conversão para formato: {first_review_date_conversion.dtype}")
print(f"First Review - Entradas sem data: Antes: {listings["first_review"].isna().sum()}. Depois:{first_review_date_conversion.isna().sum()}")

print(f"First Review - Data mais antiga: {first_review_date_conversion.min()}")
print(f"First Review - Data mais recente: {first_review_date_conversion.max()}")

last_review_date_conversion = pd.to_datetime(listings["last_review"])
print(f"Last Review - Conversão para formato: {last_review_date_conversion.dtype}")
print(f"Last Review - Entradas sem data: Antes: {listings["last_review"].isna().sum()}. Depois:{last_review_date_conversion.isna().sum()}")

print(f"Last Review - Data mais antiga: {last_review_date_conversion.min()}")
print(f"Last Review - Data mais recente: {last_review_date_conversion.max()}")

loaded = listings[cols_to_keep]
print(f"Tabela a gravar: {loaded.shape}")
loaded.to_csv(DATA / "1_loaded.csv", index=False)



