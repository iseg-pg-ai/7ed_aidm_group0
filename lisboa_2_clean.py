import pandas as pd
from pathlib import Path

DATA = Path(__file__).parent / "data"

def titulo(texto):
    """Imprime uma linha em branco e o título de secção"""
    print()
    print(f"=== {texto} ===")
    print()

df = pd.read_csv(DATA / "1_loaded.csv", parse_dates=["first_review", "last_review"])


hotel_room =  df["room_type"].str.contains("Hotel", case=False)
hotel_property = df["property_type"].str.contains("Hotel", case=False)

e_hotel = hotel_room | hotel_property
print(e_hotel.sum())

df["flag_hotel"] = e_hotel
print(df["flag_hotel"].value_counts())
print()
print(df[df["flag_hotel"]]["property_type"].value_counts())
print(df[df["flag_hotel"]]["property_type"].value_counts().sum())


