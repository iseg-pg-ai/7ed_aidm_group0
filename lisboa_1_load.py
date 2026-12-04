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

print(f"Total linhas vazias: price: {(listings["price"].isna().sum())}, price_num: {(listings["price_num"].isna().sum())}")
print(f"Preços mínimo e máximo encontrados: {listings["price_num"].min()}, {listings["price_num"].max()}")


# --- Colunas a guardar ---
# Proposta, ainda por combinar com o grupo.

cols_to_keep = ["id", "license", "host_id", "calculated_host_listings_count",
                 "neighbourhood_group_cleansed", "neighbourhood_cleansed", "room_type", "price_num"]

print(f"Primeiras 10 linhas das colunas selecionadas:")
print(listings[cols_to_keep].head(10))



