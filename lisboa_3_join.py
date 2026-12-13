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


# --- Load dos datasets ---

df = pd.read_csv(DATA / "2_clean.csv", parse_dates=["first_review", "last_review"])
rn = pd.read_csv(DATA / "Alojamento_Local.csv", usecols=["NrRNAL", "Concelho", "Freguesia", "DataRegisto", "NrUtentes", "Modalidade"], low_memory=False)

print(df.shape)
print(rn.shape)

# print(df["license"].value_counts(dropna=False).head(30))
# print(df["license"].sample(50, random_state=1 ))


# --- Formas da licença aceites ---

# Forma          | Exemplos                              | Estado                        | Motivo
# com AL         | 82149/AL, 26117AL, AL74436, 1098 / AL | no registo ou não encontrado  | "o número não existe" se não encontrado
# sem AL         | 9805, 11036, 14829                    | no registo ou não encontrado  | "sem AL"
# lista AL       | 42822/AL;42828/AL                     | no registo (1.º nº de Lisboa) | "vários números"
#                |                                       |   ou não encontrado           |
# vários números | 215/UT/2010                           | não encontrado                | "vários números"
# número/ano     | 29826/2018, 19710/2015                | não encontrado                | "número/ano"
# enchimento     | 0/AL, 910808247 (telefone),           | não encontrado                | "enchimento"
#                |   maior que 183 220 (último RNAL)     |                               |
# sem número     | PENDING, AL                           | não encontrado                | "sem número"
# isento         | Exempt                                | isento                        | "nenhum"
# vazio          | NaN                                   | vazio                         | "nenhum"
# outra forma    | RNET 5901, CML-19513                  | não encontrado                | "outra forma"

# 14829 (76 anúncios) = 1 só anfitrião, número que não existe no RNAL.
# 0/AL (61 anúncios) = 4 anfitriões, número de enchimento.



titulo("Limpar a coluna das licenças")

df["license_limpa"] = df["license"].fillna("").str.strip().str.upper()
df["license_limpa"] = df["license_limpa"].str.replace(r"^AL\W*(\d+)\s*/\s*(?:19|20)\d{2}$", r"\1/AL", regex=True)   # AL 1506/2016 → 1506/AL
df["license_limpa"] = df["license_limpa"].str.replace(r"^(\d+)\s*/\s*(?:19|20)\d{2}\W*AL$", r"\1/AL", regex=True)   # 38303/2016 AL → 38303/AL
df["license_limpa"] = df["license_limpa"].str.replace(r"(\d)\s*_\s*AL\b", r"\1/AL", regex=True)      # 95377_AL → 95377/AL
df["license_limpa"] = df["license_limpa"].str.replace(r"(\d)\s*/?\s*A/L\b", r"\1/AL", regex=True)    # 67946 A/L → 67946/AL
df["license_limpa"] = df["license_limpa"].str.replace(r"(\d)/!L\b", r"\1/AL", regex=True)            # 61825/!L → 61825/AL
df["license_limpa"] = df["license_limpa"].str.replace(r"(\d{1,3})\.(\d{3})", r"\1\2", regex=True)
print(f"Nº de valores diferentes na coluna license_limpa: {df["license_limpa"].nunique()}")
print("Primeiros 6 tipos de valores encontrados na coluna license_limpa:")
print(df["license_limpa"].value_counts().head(6))
print(f"Total de valores encontrados na coluna license_limpa: {df["license_limpa"].value_counts().sum()}")


# --- Ler o número da licença ---
# criar uma coluna "numero" com o número da licença limpo

titulo("Ler o número da licença")

lic = df["license_limpa"]
n_numeros = lic.str.count(r"\d+")                    # quantos números tem a licença
tem_al    = lic.str.contains(r"\d\W*AL|AL\W*\d")     # há "AL" junto de algum número?
so_numero = lic.str.fullmatch(r"\d+\W?")             # é só um número, talvez com um sinal no fim?
num_ano   = lic.str.fullmatch(r"\d+/(?:19|20)\d{2}")                          # é número/ano, sem AL? (19710/2015)
lista_al  = (n_numeros >= 2) & tem_al & ~lic.str.contains(r"/(?:19|20)\d{2}\b")   # vários números AL, sem nenhum ano?
df["numero"] = lic.str.extract(r"(\d+)")[0].astype("Int64")   # o 1.º número

print(n_numeros.value_counts().sort_index())
print(f"Com AL junto: {tem_al.sum()}, só número: {so_numero.sum()}")
print(f"Tipo da coluna numero: {df['numero'].dtype}, vazios: {df['numero'].isna().sum()}")


# --- Forma da licença ---
# criar uma coluna "forma" com o tipo de classificação que cada licença sofreu

titulo("Forma da licença")

maior = rn["NrRNAL"].max()     # o último número do RNAL: 183220
condicoes = [
    lic == "",
    lic == "EXEMPT",
    n_numeros == 0,
    num_ano,
    lista_al,
    n_numeros >= 2,
    ((df["numero"] == 0) | (df["numero"] > maior) | df["numero"].isin([123, 1234, 12345, 123456, 88888, 99999])).fillna(False),
    tem_al,
    so_numero,
]
formas = ["vazio", "isento", "sem número", "número/ano", "lista AL", "vários números", "enchimento", "com AL", "sem AL"]
df["forma"] = np.select(condicoes, formas, default="outra forma")
print(df["forma"].value_counts())

# --- Listas AL: escolher o número certo ---
# Uma lista AL tem vários números de licença (ex.: "42822/AL;42828/AL").
# Para o Join só podemos usar um. Ficamos com o 1.º que for de uma casa em Lisboa.

# conjunto com todos os números do RNAL cujo concelho é Lisboa
lisboa = set(rn.loc[rn["Concelho"] == "Lisboa", "NrRNAL"])

def primeiro_de_lisboa(lista):
    """Devolve o 1.º número da lista que existe no RNAL de Lisboa, ou None"""
    for n in lista:                 # percorre os números pela ordem em que aparecem na licença
        if int(n) in lisboa:        # o findall devolve texto ("42822"): passa a inteiro e vê se é de Lisboa
            return int(n)           # encontrou: devolve este e pára aqui
    return None                     # nenhum número é de Lisboa: fica vazio (NaN)

# só nas linhas lista AL: tira todos os números da licença (findall),
# escolhe o de Lisboa (apply) e põe-no na coluna "numero" (é esta coluna que o Join usa)
df.loc[lista_al, "numero"] = lic[lista_al].str.findall(r"\d+").apply(primeiro_de_lisboa)


titulo("Join com o RNAL")

dj = df.merge(rn, left_on="numero", right_on="NrRNAL", how="left", validate="many_to_one", indicator=True)
print(dj.shape)

print(pd.crosstab(dj["forma"], dj["_merge"]))


# --- Estado das licenças ---
# Criar uma coluna nova com a classificação do estado das licenças

titulo("Estado das licenças")

encontrado = dj["_merge"] == "both"     # licenças do BnB encontradas no RNAL

condicoes_estado = [
                    dj["forma"] == "isento",
                    dj["forma"] == "vazio",
                    dj["forma"].isin(["com AL", "sem AL", "lista AL"]) & encontrado,
                    ]

estados = ["isento", "vazio", "no registo"]

dj["estado"] = np.select(condicoes_estado, estados, default="não encontrado")

print(dj["estado"].value_counts())


# --- Motivo do estado das licenças---

titulo("Motivo do estado das licenças")

condicoes_motivo = [(dj["forma"] == "com AL") & ~encontrado,
                    dj["forma"] == "sem AL",
                    dj["forma"].isin(["lista AL","vários números"]),
                    dj["forma"] == "número/ano",
                    dj["forma"] == "enchimento",
                    dj["forma"] == "outra forma",
                    dj["forma"] == "sem número",
                    ]

motivos = ["o número não existe", "sem AL", "vários números", "número/ano", "enchimento",
           "outra forma", "sem número"]

dj["motivo"] = np.select(condicoes_motivo, motivos, default="nenhum")

print(dj["motivo"].value_counts())


# --- Esvaziar os dados do RNAL que são de outra casa ---
# Nas linhas cujo estado não é "no registo", as 6 colunas que vieram do RNAL (número no RNAL, concelho,
# freguesia, data do registo, número de hóspedes registado, tipo de alojamento) ficam vazias.

titulo("Esvaziar os dados do RNAL que são de outra casa")

no_registo = dj["estado"] == "no registo"
print(f"Total linhas que não estão 'no registo': {(dj["estado"] != "no registo").sum()}")
print(f"Total linhas 'notna' na coluna 'Concelho' do RNAL: {dj["Concelho"].notna().sum()}")

# Esvaziar os dados do RNAL que são de outra casa
sample = ~no_registo & encontrado
print(f"Sample antes de esvaziar os dados:")
print(dj.loc[sample][["license", "host_id", "estado", "Concelho", "Freguesia", "NrRNAL"]].head())
print()

dj.loc[~no_registo, ["NrRNAL", "Concelho", "Freguesia", "DataRegisto", "NrUtentes", "Modalidade"]] = np.nan

print(f"Total linhas 'notna' na coluna 'Concelho' do RNAL após limpeza: {dj["Concelho"].notna().sum()}")
print()
print(f"Sample depois de esvaziar os dados:")
print(dj.loc[sample][["license", "host_id", "estado", "Concelho", "Freguesia", "NrRNAL"]].head())


# --- A coluna "a casa está registada em Lisboa?" ---
# Cria uma coluna nova, em_lisboa, que diz Verdadeiro quando o concelho que vem do RNAL é Lisboa,
# e Falso em todos os outros casos
       
titulo("A coluna 'a casa está registada em Lisboa?'")

dj["em_lisboa"] = dj["Concelho"] == "Lisboa"
mask = no_registo & (dj["Concelho"] != "Lisboa")
colunas = ["license", "host_id", "estado", "neighbourhood_group_cleansed", "Concelho", "NrRNAL", "em_lisboa"]

print()
print(pd.crosstab(dj["estado"], dj["em_lisboa"]))

print()
print("Um sample de licenças que estão no RNAL, mas registadas noutro concelho:")
print(dj.loc[mask, colunas].sample(min(10, len(dj[mask])), random_state=42))

# --- Gravar nova tabela em ficheiro csv ---

titulo("Gravar nova tabela em ficheiro csv")

print(f"Tabela a gravar: {dj.shape}")
dj.to_csv(DATA / "3_joined.csv", index=False)

print(dj.shape)
