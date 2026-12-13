# Corre os scripts 1 a 4 por ordem e reconstrói o 4_ready.csv a partir dos dois ficheiros originais.
# Precisa de listings.csv.gz e Alojamento_Local.csv na pasta data.

import subprocess
import sys
from pathlib import Path

DATA = Path(__file__).parent

for script in ["lisboa_1_load.py",
                "lisboa_2_clean.py",
                "lisboa_3_join.py",
                "lisboa_4_transform.py"]:
    print(f"--- a correr {script} ---", flush=True)
    subprocess.run([sys.executable, DATA / script], check=True)

print("Tudo corrido.")
