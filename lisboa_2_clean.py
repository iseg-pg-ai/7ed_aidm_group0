import pandas as pd
from pathlib import Path

pd.set_option("display.max_columns", None)   # mostrar todas as colunas, sem "..."
pd.set_option("display.width", 250)          # deixar a linha ir até 250 caracteres

DATA = Path(__file__).parent / "data"

def titulo(texto):
    """Imprime uma linha em branco e o título de secção"""
    print()
    print(f"=== {texto} ===")
    print()

df = pd.read_csv(DATA / "1_loaded.csv", parse_dates=["first_review", "last_review"])

# df.info()
# --- Marcar hotéis ---

titulo("Marcar hotéis")

hotel_room =  df["room_type"].str.contains("Hotel", case=False)
hotel_property = df["property_type"].str.contains("Hotel", case=False)

# O mesmo anúncio pode ter a label "hotel" em mais do que uma coluna
# Um anúncio é hotel se qualquer das duas colunas disser "hotel". 
# A união junta os dois grupos e conta cada anúncio uma só vez.

e_hotel = hotel_room | hotel_property
print(f"Anúncios marcados como 'hotel': {e_hotel.sum()}")

df["flag_hotel"] = e_hotel
print(df["flag_hotel"].value_counts())

titulo("Ocorrências dentro da coluna property_type:")
print(df[df["flag_hotel"]]["property_type"].value_counts())

print(f"Total: {df[df["flag_hotel"]]["property_type"].value_counts().sum()}")

titulo("Ocorrências dentro da coluna room_type:")
print(df[df["flag_hotel"]]["room_type"].value_counts())

print(f"Total: {df[df['flag_hotel']]["room_type"].value_counts().sum()}")


# --- Marcar duplicados ---

titulo("Marcar duplicados")

# Verificar se existem linhas ou id's repetidos
print(f"Total ids duplicados: {df["id"].duplicated().sum()}")
print(f"Total de linhas duplicadas: {df.duplicated().sum()}")

# # Encontrar suspeitos
colunas_gemeos = ["host_id", "latitude", "longitude", "name", "room_type"]
pistas= ["license", "accommodates", "property_type", "first_review", "last_review", "id", "price_num"]
gemeos = df.duplicated(subset=colunas_gemeos, keep=False)
print("20 possíveis suspeitos, com respectivas colunas de interesse lado a lado:")
print(df[gemeos].sort_values(colunas_gemeos)[colunas_gemeos + pistas].head(20))

# nota para depois: comparar disparidade de preços entre gémeos














