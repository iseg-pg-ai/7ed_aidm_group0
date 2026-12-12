import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import trim_mean 

pd.set_option("display.max_columns", None)   # mostrar todas as colunas, sem "..."
pd.set_option("display.width", 500)          # deixar a linha ir até 250 caracteres

DATA = Path(__file__).parent / "data"

dj = pd.read_csv(DATA / "4_ready.csv", parse_dates=["first_review", "last_review"], dtype={"numero": "Int64", "NrRNAL": "Int64", "NrUtentes": "Int64"})


def titulo(texto):
    """Imprime uma linha em branco e o título de secção"""
    print()
    print(f"=== {texto} ===")
    print()

titulo("As 4 faixas da host_band")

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


# --- Estatísticas dos preços elegíveis ---

titulo("Quantos preços temos para trabalhar?")
# Os preços que entram nas contas: os que existem e não são bloqueios.
# precos_elegiveis é uma máscara (True/False em cada linha). Dá 14 975 True,
# os mesmos preços que estão no price_estat
precos_nao_vazios = dj["price_num"].notna()
bloqueios = dj["bloqueio"]
precos_elegiveis = precos_nao_vazios & ~bloqueios

# Confirmar a contagem: 15 046 preços não vazios − 71 bloqueios = 14 975
print(f"Contagem: {precos_nao_vazios.sum()} preços não vazios - {bloqueios.sum()} bloqueios = {precos_nao_vazios.sum() - bloqueios.sum()}")

# O preço típico, de três maneiras. A média (171,90) fica 30 € acima da mediana (141,50):
# os anúncios mais caros puxam-na para cima. A média aparada tira os 10 % mais baratos
# e os 10 % mais caros antes de fazer a média, por isso fica no meio (151,71)
titulo("Média, mediana, média aparada, variância e desvio padrão:")
print(f"Média: {dj[precos_elegiveis]["price_num"].mean():.2f}")
print(f"Mediana: {dj[precos_elegiveis]["price_num"].median():.2f}")
print(f"Media aparada: {trim_mean(dj.loc[precos_elegiveis, "price_num"], 0.1):.2f}")

# Quanto os preços variam à volta da média. A variância está em euros ao quadrado;
# o desvio-padrão (a raiz da variância) volta a estar em euros.
# O pandas divide por n − 1, como se faz numa amostra
print(f"Variância: {dj.loc[precos_elegiveis, "price_num"].var():.2f}")
print(f"Desvio Padrão: {dj.loc[precos_elegiveis, "price_num"].std():.2f}")
print()

# O resumo numa tabela: contagem, média, desvio-padrão, mínimo,
# quartis (25 %, 50 % = a mediana, 75 %) e máximo
print(dj.loc[precos_elegiveis, "price_num"].describe().round(2))


# --- Quartis e Outliers ---

titulo("Calcular quartis:")

# Q1 e Q3: o preço abaixo do qual ficam 25 % e 75 % dos anúncios.
# Entre os dois está a metade do meio dos preços (de 100 € a 203,50 €)
q1 = dj.loc[precos_elegiveis, "price_num"].quantile(0.25)
q3 = dj.loc[precos_elegiveis, "price_num"].quantile(0.75)

# IQR: a largura da caixa do box plot (Q3 − Q1 = 103,50 €)
iqr = q3 - q1

# A regra do box plot: um preço é fora do normal se ficar mais de 1,5 × IQR
# abaixo do Q1 ou acima do Q3. Aqui os limites são −55,25 € e 358,75 €.
# Não são os da fase 2 (362,5), porque lá se usou o price_num com os bloqueios
limite_baixo = q1 - 1.5 * iqr
limite_alto = q3 + 1.5 * iqr 

# Máscara dos outliers: True nos preços fora dos limites.
# Atenção: tem só as 14 975 linhas elegíveis, não as 17 153 do dj,
# por isso não se pode usar diretamente em dj.loc[...]
outliers = (dj.loc[precos_elegiveis, "price_num"] < limite_baixo) | (dj.loc[precos_elegiveis, "price_num"] > limite_alto)

print(f"q1: {q1}, q3: {q3}, iqr: {iqr}, baixo: {limite_baixo}, alto: {limite_alto}")

# Os índices das linhas que são outliers. Com eles já se pode ir buscar essas linhas ao dj
indices_outliers = outliers[outliers].index

titulo("Um sample de alguns outliers")

# As colunas a mostrar. O preco_por_pessoa ajuda a ver se um preço alto vem de uma casa grande
cols = ["price_num", "preco_por_pessoa", "room_type", "accommodates", "property_type", "host_band",  "neighbourhood_cleansed_ok"]

# 10 outliers ao acaso. random_state=42 faz sair sempre os mesmos 10.
# O que se vê: quase todos são casas inteiras para muitos hóspedes, não erros de preço
print(dj.loc[indices_outliers, cols].sample(10, random_state=42))
print()

# Quantos outliers há de cada lado: 893 acima de 358,75 € e nenhum abaixo
# (o limite de baixo é negativo, e não há preços negativos)
print(f"Total outliers encontrados acima do limite alto: {((dj.loc[precos_elegiveis, "price_num"] > limite_alto).sum())}")
print(f"Total outliers encontrados abaixo do limite baixo: {((dj.loc[precos_elegiveis, "price_num"] < limite_baixo).sum())}")


# --- Mediana do preço em cada freguesia ---

titulo("Mediana do preço em cada freguesia")

# Mediana do preço em cada uma das 24 freguesias, da mais cara para a mais barata,
# com o n (count) ao lado. Usa-se a mediana porque os preços têm uma cauda à direita.
# Cuidado com as freguesias com poucos preços (Carnide 28, Santa Clara 35, Marvila 76):
# um ou dois anúncios mudam muito a mediana
print(dj[precos_elegiveis].groupby("neighbourhood_cleansed_ok")["price_num"].agg(["count", "median"]).sort_values("median", ascending=False))

# --- Box plot do preço, uma caixa por freguesia ---

# Gráfico 1: uma caixa por freguesia (por ordem alfabética). A linha dentro da caixa
# é a mediana; os círculos são os preços fora dos limites da regra do box plot
ax = dj[precos_elegiveis].boxplot(column="price_num", by="neighbourhood_cleansed_ok", rot=90, figsize=(12, 6))
plt.suptitle("")                                     # tirar o título automático do pandas
ax.set_title("Preço por noite, por freguesia (eixo cortado nos 1 000 €)")
ax.set_xlabel("")
ax.set_ylabel("Preço por noite (€)")
plt.ylim(0, 1000)                                     # cortar o eixo: sem isto, o 3 191 € espreme as caixas
plt.tight_layout()                                    # não cortar os nomes das freguesias
plt.show()

