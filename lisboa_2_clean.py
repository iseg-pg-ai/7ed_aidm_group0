import pandas as pd
from pathlib import Path

DATA = Path(__file__).parent / "data"

def titulo(texto):
    """Imprime uma linha em branco e o título de secção"""
    print()
    print(f"=== {texto} ===")
    print()

df = pd.read_csv(DATA / "1_loaded.csv", parse_dates=["first_review", "last_review"])


# --- Marcar hotéis ---

titulo("Filtrar hotéis")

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



