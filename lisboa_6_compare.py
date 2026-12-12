import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import chi2_contingency

# pd.set_option("display.max_columns", None)   # mostrar todas as colunas, sem "..."
# pd.set_option("display.width", 500)          # deixar a linha ir até 250 caracteres

DATA = Path(__file__).parent / "data"

dj = pd.read_csv(DATA / "4_ready.csv", parse_dates=["first_review", "last_review"], dtype={"numero": "Int64", "NrRNAL": "Int64", "NrUtentes": "Int64"})
print(dj.shape)

def titulo(texto):
    """Imprime uma linha em branco e o título de secção"""
    print()
    print(f"=== {texto} ===")
    print()

titulo("Os anfitriões, por faixas (nº anúncios por host)")
# Cortar host_n em 4 faixas. right=False: cada faixa inclui o número da esquerda, não o da direita
# [1, 2) → "1" | [2, 6) → "2 a 5" | [6, 21) → "6 a 20" | [21, ∞) → "mais de 20"
corte = pd.cut(dj["host_n"],
                         bins = [1, 2, 6, 21, np.inf],
                         labels = ["1", "2 a 5", "6 a 20", "mais de 20"],
                         right=False)

# Cada anúncio recebe a faixa do seu anfitrião
dj["host_band"] = corte

# Nº de anúncios em cada faixa (sort=False mantém a ordem das faixas, em vez de ordenar pela contagem)
print(dj["host_band"].value_counts(sort=False))

# Contar os verdadeiros e falsos da coluna 'em_lisboa'
titulo("Contar os verdadeiros e falsos da coluna 'em_lisboa'")
print(dj["em_lisboa"].value_counts(dropna=False))

# --- Tabela cruzada: host x em_lisboa ---
titulo("Tabela cruzada: host_band x em_lisboa")

contagens = pd.crosstab(dj["host_band"], dj["em_lisboa"], rownames=["banda de host"], colnames=["está em lisboa?"])
print(contagens)
print()
percentagens = (pd.crosstab(dj["host_band"], dj["em_lisboa"], rownames=["banda de host"], colnames=["está em lisboa?"],
                  normalize="index") * 100).round(2)
print("Tabela normalizada (%):")
print(percentagens)

# --- Gráfico principal: % de encontrados por faixa ---

# % de encontrados (a coluna True) e nº de anúncios de cada faixa
encontrados = percentagens[True]
n_faixa = contagens.sum(axis=1)

# Uma só janela para os gráficos todos, dividida em painéis com nome (como no lisboa_5).
# Cada nome repetido ocupa mais espaço: "faixas" fica com 2 partes da largura e "zonas" com 4
fig, eixos = plt.subplot_mosaic([["faixas"] * 2 + ["zonas"] * 4], figsize=(16, 6))

ax = eixos["faixas"]
barras = ax.bar(encontrados.index, encontrados.values)
ax.bar_label(barras, labels=[f"{p:.1f} %\nn = {n}" for p, n in zip(encontrados.values, n_faixa.values)])
ax.set_title("Anúncios com licença encontrada no registo de Lisboa,\npor nº de anúncios do anfitrião")
ax.set_xlabel("Nº de anúncios do anfitrião")
ax.set_ylabel("% de anúncios encontrados")
ax.set_ylim(0, 100)     # o eixo vai de 0 a 100, para as diferenças não parecerem maiores do que são

# --- A força da ligação (V de Cramér) ---

titulo("A força da ligação (V de Cramér)")

qui2, p, graus, esperadas = chi2_contingency(contagens, correction=False)

n = contagens.values.sum()
menor = min(contagens.shape) - 1
print(menor)
v = np.sqrt(qui2 / (n * menor))

print(f"v: {v:.2f}")
print(f"esperadas: {esperadas.min():.2f}")
print(f"qui: {qui2:.2f}")


large_host = dj["host_band"] == "mais de 20" 
anuncios_mais_de_20 = dj[large_host]

tabela = anuncios_mais_de_20.groupby("host_id").agg(
    n_anuncios = ("id", "count"),
    n_encontrados = ("em_lisboa", "sum"))

print()
print(f"Anúncios de hosts na faixa dos 20+, e respectivos anúncios encontrados no registo:")
print(tabela.sort_values("n_anuncios", ascending=False).head(6))
print()

# Os dois anfitriões com mais de 100 anúncios e nenhum encontrado no registo ("baleias")
baleias = anuncios_mais_de_20["host_id"].isin([419162816, 683922126])

# A faixa "mais de 20" sem os anúncios desses dois (~ quer dizer "não")
sem_baleias = anuncios_mais_de_20[~baleias]

print("Faixa 'mais de 20' sem as duas baleias:")
print(f"Anúncios que sobram: {len(sem_baleias)}")
print(f"Encontrados no registo: {sem_baleias['em_lisboa'].sum()}")
print(f"Percentagem de encontrados: {sem_baleias['em_lisboa'].mean() * 100:.1f} %")

# --- A coluna "zona" ---

titulo("A coluna 'zona'")

contagem = dj["neighbourhood_cleansed_ok"].value_counts()
maiores = contagem.index[:6]
print(f"As 6 freguesias com mais anúncios: {list(maiores)}")
print()
print("Contagem do nº anúncios pelas 6 maiores freguesias e 'outras':")
dj["zona"] = dj["neighbourhood_cleansed_ok"].where(dj["neighbourhood_cleansed_ok"].isin(maiores), "outras")
print(dj["zona"].value_counts())

# --- Quantos anúncios há em cada grupo? ---

titulo("Quantos anúncios no registo há em cada grupo?")

zona_por_faixa = pd.crosstab(dj["zona"], dj["host_band"])
print(zona_por_faixa)
print()
print(f"Zona com menos anúncios: {zona_por_faixa.values.min()} ({zona_por_faixa.min(axis=1).idxmin()})")
print()
print("Em percentagens:")
pct_zona = (pd.crosstab(dj["zona"], dj["host_band"], values=dj["em_lisboa"], aggfunc="mean")) * 100
print(pct_zona.round(2))


# --- Gráfico: % de encontrados por faixa, dentro de cada zona ---

# As zonas pela ordem do nº de anúncios (a maior primeiro), com "outras" no fim
ordem_zonas = list(maiores) + ["outras"]

ax = eixos["zonas"]      # o painel da direita, na mesma janela do gráfico principal
pct_zona.loc[ordem_zonas].plot.bar(ax=ax, width=0.8)     # um grupo de 4 barras por zona
ax.set_title("Anúncios com licença encontrada no registo de Lisboa,\npor zona e por nº de anúncios do anfitrião")
ax.set_xlabel("")
ax.set_ylabel("% de anúncios encontrados")
ax.set_ylim(0, 100)
ax.tick_params(axis="x", rotation=0)                     # os nomes das zonas na horizontal
ax.legend(title="Nº de anúncios do anfitrião", ncols=4, loc="upper center")

# Arrumar os painéis para os títulos e os nomes não ficarem uns em cima dos outros
fig.tight_layout()

# --- Um voto por anftitrião ---

titulo("Um voto por anfitrião")


tabela_por_anfitriao = dj.groupby("host_id").agg(
    faixa = ("host_band", "first"),
    parte_encontrada = ("em_lisboa", "mean"))

print(tabela_por_anfitriao)
print(f"Total anfitriões encontrados: {len(tabela_por_anfitriao)}")

media_por_faixa = tabela_por_anfitriao.groupby("faixa")["parte_encontrada"].agg(["count", "mean"])
print(media_por_faixa * 100)

# plt.show()



