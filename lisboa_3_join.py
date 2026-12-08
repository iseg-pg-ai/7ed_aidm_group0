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


# --- Load dos datasets ---

df = pd.read_csv(DATA / "2_clean.csv", parse_dates=["first_review", "last_review"])
rn = pd.read_csv(DATA / "Alojamento_Local.csv", usecols=["NrRNAL", "Concelho", "Freguesia", "DataRegisto", "NrUtentes", "Modalidade"], low_memory=False)

print(df.shape)
print(rn.shape)

# print(df["license"].value_counts(dropna=False).head(30))
# print(df["license"].sample(50, random_state=1 ))


# --- Formas da licença aceites ---

# Forma                        | Exemplos                          | Estado                         | status_detail
# Número com AL, forma oficial | 82149/AL                          | procura-se no RNAL: no registo | (nenhum)
#                              |                                   |   ou não encontrado            |
# Número com AL, outra escrita | 26117AL, AL74436, 1098 / AL       | igual: conta como forma clara  | (nenhum)
# Só o número, sem AL          | 9805, 11036, 14829                | procura-se no RNAL: no registo | "sem AL"
#                              |                                   |   ou não encontrado            |
# Vários números               | 42822/AL;42828/AL, 29826/2018,    | não encontrado                 | "vários números"
#                              |   215/UT/2010, RNET 5901          |                                |
# Número impossível            | 0/AL, 910808247 (telefone),       | não encontrado                 | "enchimento"
#                              |   maior que 183 220 (último RNAL) |                                |
# Texto sem número             | PENDING, AL                       | não encontrado                 | "sem número"
# Exempt                       | Exempt                            | isento                         | (nenhum)
# Vazio                        | NaN                               | vazio                          | (nenhum)
#
# 14829 (76 anúncios) = 1 só anfitrião, número que não existe no RNAL.
# 0/AL (61 anúncios) = 4 anfitriões, número de enchimento.

titulo("Limpar a coluna das licenças")

df["license_limpa"] = df["license"].fillna("").str.strip().str.upper()
print(f"Nº de valores diferentes na coluna license_limpa: {df["license_limpa"].nunique()}")
print("Primeiros 6 tipos de valores encontrados na coluna license_limpa:")
print(df["license_limpa"].value_counts().head(6))
print(f"Total de valores encontrados na coluna license_limpa: {df["license_limpa"].value_counts().sum()}")


