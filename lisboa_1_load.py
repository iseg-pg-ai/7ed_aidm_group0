from pathlib import Path
import pandas as pd

DATA = Path(__file__).parent / "data"

listings = pd.read_csv(DATA / "listings.csv.gz", low_memory=False)
rnal = pd.read_csv(DATA / "Alojamento_Local.csv", low_memory=False)

empty = listings.columns[listings.isna().all()]

# print(listings.shape)
# print(rnal.shape)
# listings.info()
# print (len(empty), list(empty))

host_columns = [i for i in listings.columns if "host" in i]
print (len(host_columns), host_columns)

