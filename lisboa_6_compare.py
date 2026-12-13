import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import chi2_contingency

# pd.set_option("display.max_columns", None)   # mostrar todas as colunas, sem "..."
# pd.set_option("display.width", 500)          # deixar a linha ir até 250 caracteres

DATA = Path(__file__).parent / "data"

# Fase 6, Compare: pôr duas colunas uma contra a outra.
# A pergunta principal: a faixa do anfitrião (quantos anúncios tem) contra "o número de licença
# do anúncio corresponde a uma casa registada em Lisboa?" (a coluna em_lisboa, True/False).
# Este script só lê a tabela final: não grava nenhum CSV, só imprime números e grava imagens.

# Ler a tabela final com os mesmos tipos do Transform (17 153 linhas × 47 colunas)
dj = pd.read_csv(DATA / "4_ready.csv", parse_dates=["first_review", "last_review"], dtype={"numero": "Int64", "NrRNAL": "Int64", "NrUtentes": "Int64"})
print(dj.shape)

def titulo(texto):
    """Imprime uma linha em branco e o título de secção"""
    print()
    print(f"=== {texto} ===")
    print()

titulo("Os anfitriões, por faixas (nº anúncios por host)")
# O CSV não guarda a ordem das faixas, por isso voltam a criar-se aqui.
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

# Contar os verdadeiros e falsos da coluna 'em_lisboa': 9 969 True (encontrados) e 7 184 False.
# São os totais com que a tabela cruzada tem de bater. dropna=False mostraria os vazios, se houvesse
titulo("Contar os verdadeiros e falsos da coluna 'em_lisboa'")
print(dj["em_lisboa"].value_counts(dropna=False))

# --- Tabela cruzada: host x em_lisboa ---
titulo("Tabela cruzada: host_band x em_lisboa")

# Tabela cruzada: as faixas nas linhas, encontrado (True) ou não (False) nas colunas.
# Cada célula conta os anúncios que têm as duas coisas ao mesmo tempo.
# Sem margins=True: os totais estragariam a soma por faixa e a conta do V de Cramér

contagens = pd.crosstab(dj["host_band"], dj["em_lisboa"], rownames=["banda de host"], colnames=["está em lisboa?"])
print(contagens)
print()

# A mesma tabela em percentagens por linha (normalize="index"): cada faixa soma 100 %.
# Responde a: de cada 100 anúncios desta faixa, quantos foram encontrados?
# Com os nossos dados: 49,86 / 59,41 / 63,64 / 56,96 % de encontrados
percentagens = (pd.crosstab(dj["host_band"], dj["em_lisboa"], rownames=["banda de host"], colnames=["está em lisboa?"],
                  normalize="index") * 100).round(2)
print("Tabela normalizada (%):")
print(percentagens)

# --- Gráfico principal: % de encontrados por faixa ---

# % de encontrados (a coluna True) e nº de anúncios de cada faixa
encontrados = percentagens[True]
n_faixa = contagens.sum(axis=1)

# Uma só janela para os gráficos todos, dividida em painéis com nome (como no lisboa_5).
# Cada nome repetido ocupa mais espaço: "faixas" fica com 2 partes da largura e "zonas" com 4.
# Em baixo, dois painéis com metade da largura cada: "votos" e "estados"
fig, eixos = plt.subplot_mosaic([["faixas"] * 2 + ["zonas"] * 4,
                                 ["votos"] * 3 + ["estados"] * 3],
                                figsize=(16, 10))

# Painel "faixas": uma barra por faixa, com a % de encontrados e o nº de anúncios (n) por cima
ax = eixos["faixas"]
barras = ax.bar(encontrados.index, encontrados.values)
ax.bar_label(barras, labels=[f"{p:.1f} %\nn = {n}" for p, n in zip(encontrados.values, n_faixa.values)])
ax.set_title("Anúncios com licença encontrada no registo de Lisboa,\npor nº de anúncios do anfitrião")
ax.set_xlabel("Nº de anúncios do anfitrião")
ax.set_ylabel("% de anúncios encontrados")
ax.set_ylim(0, 100)     # o eixo vai de 0 a 100, para as diferenças não parecerem maiores do que são

# --- A força da ligação (V de Cramér) ---

titulo("A força da ligação (V de Cramér)")

# O gráfico mostra que as faixas são diferentes; o V diz se a ligação é forte ou fraca (de 0 a 1).
# A função devolve 4 coisas, por esta ordem:
#   qui2      = o qui-quadrado: quanto a tabela real se afasta da esperada (0 se fossem iguais)
#   p         = o valor-p do teste (vai para o anexo)
#   graus     = os graus de liberdade (3)
#   esperadas = a tabela que haveria se a faixa não tivesse ligação nenhuma com "encontrado":
#               todas as faixas com os 58,1 % do total
# correction=False: sem correção, para o V sair como na fórmula da aula 6
qui2, p, graus, esperadas = chi2_contingency(contagens, correction=False)

# V = raiz de (qui2 ÷ (n × (o menor entre nº de linhas e nº de colunas, menos 1)))
# n = 17 153 anúncios | a tabela é 4 × 2, por isso o menor é 2, e 2 − 1 = 1
n = contagens.values.sum()
menor = min(contagens.shape) - 1
print(menor)
v = np.sqrt(qui2 / (n * menor))

# Com os nossos dados: V = 0,10 (ligação fraca), qui-quadrado = 173,57.
# A contagem esperada mais pequena é 1 536,23: o qui-quadrado só serve se todas forem 5 ou mais

print(f"v: {v:.2f}")
print(f"esperadas: {esperadas.min():.2f}")
print(f"qui: {qui2:.2f}")


# --- Porque é que a última barra desce (a nota por baixo do gráfico principal) ---

# A máscara escolhe as linhas da faixa "mais de 20": 3 815 anúncios, de 74 anfitriões
large_host = dj["host_band"] == "mais de 20" 
anuncios_mais_de_20 = dj[large_host]

# Uma linha por anfitrião dessa faixa: quantos anúncios tem e quantos foram encontrados
# (somar uma coluna de True/False conta os True)
tabela = anuncios_mais_de_20.groupby("host_id").agg(
    n_anuncios = ("id", "count"),
    n_encontrados = ("em_lisboa", "sum"))

print()
# Os 6 anfitriões com mais anúncios. O 4.º e o 5.º (201 e 171 anúncios) têm 0 encontrados
print(f"Anúncios de hosts na faixa dos 20+, e respectivos anúncios encontrados no registo:")
print(tabela.sort_values("n_anuncios", ascending=False).head(6))
print()

# Os dois anfitriões com mais de 100 anúncios e nenhum encontrado no registo ("baleias")
baleias = anuncios_mais_de_20["host_id"].isin([419162816, 683922126])

# A faixa "mais de 20" sem os anúncios desses dois (~ quer dizer "não")
sem_baleias = anuncios_mais_de_20[~baleias]

# Sem eles sobram 3 443 anúncios, com 2 173 encontrados: 63,1 %, ao nível da faixa "6 a 20".
# A descida da última barra (57,0 %) vem destes dois anfitriões, não dos grandes operadores em geral
print("Faixa 'mais de 20' sem as duas baleias:")
print(f"Anúncios que sobram: {len(sem_baleias)}")
print(f"Encontrados no registo: {sem_baleias['em_lisboa'].sum()}")
print(f"Percentagem de encontrados: {sem_baleias['em_lisboa'].mean() * 100:.1f} %")

# --- A coluna "zona" ---

titulo("A coluna 'zona'")

# Há 24 freguesias e muitas têm poucos anúncios. Para comparar zonas ficam as 6 maiores
# com o seu nome, e as outras 18 juntam-se em "outras".
# value_counts() ordena da maior para a menor; .index[:6] dá os nomes das 6 primeiras
contagem = dj["neighbourhood_cleansed_ok"].value_counts()
maiores = contagem.index[:6]
print(f"As 6 freguesias com mais anúncios: {list(maiores)}")
print()
print("Contagem do nº anúncios pelas 6 maiores freguesias e 'outras':")
# .where(condição, valor): mantém o nome da freguesia onde ela é uma das 6 maiores, põe "outras" no resto.
# A coluna zona fica só em memória: a tabela no disco não muda
dj["zona"] = dj["neighbourhood_cleansed_ok"].where(dj["neighbourhood_cleansed_ok"].isin(maiores), "outras")
print(dj["zona"].value_counts())

# --- Quantos anúncios há em cada grupo? ---

titulo("Quantos anúncios no registo há em cada grupo?")

# Antes das percentagens: quantos anúncios tem cada grupo (zona + faixa)?
# Um grupo com poucos anúncios daria uma percentagem em que não se pode confiar
zona_por_faixa = pd.crosstab(dj["zona"], dj["host_band"])
print(zona_por_faixa)
print()

# O grupo mais pequeno: .values.min() dá o número (192); .min(axis=1) dá o mínimo de cada linha
# e .idxmin() o nome da linha onde ele está (Estrela, na faixa "mais de 20")
print(f"Zona com menos anúncios: {zona_por_faixa.values.min()} ({zona_por_faixa.min(axis=1).idxmin()})")
print()
print("Em percentagens:")
# values + aggfunc: em vez de contar linhas, cada célula faz a média da coluna em_lisboa,
# que é a parte dos anúncios encontrados nesse grupo. Vezes 100 para ficar em percentagem.
# Em todas as 7 zonas a percentagem sobe da faixa "1" para a "2 a 5"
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
ax.tick_params(axis="x", rotation=0, labelsize=9)        # os nomes das zonas na horizontal, um pouco mais pequenos
ax.legend(title="Nº de anúncios do anfitrião", ncols=4, loc="upper center")

# --- Um voto por anftitrião ---

titulo("Um voto por anfitrião")

# No gráfico principal cada anúncio conta uma vez: um anfitrião com 300 anúncios pesa 300 vezes.
# Aqui cada anfitrião pesa 1. Se o resultado for parecido, a conclusão não depende da maneira de contar.

# Uma linha por anfitrião (5 827): a sua faixa (igual em todos os anúncios dele, basta a primeira)
# e a parte dos seus anúncios que foi encontrada, de 0 a 1 (a média de True/False)

tabela_por_anfitriao = dj.groupby("host_id").agg(
    faixa = ("host_band", "first"),
    parte_encontrada = ("em_lisboa", "mean"))

print(tabela_por_anfitriao)
print(f"Total anfitriões encontrados: {len(tabela_por_anfitriao)}")

# Agrupar outra vez, agora a tabela dos anfitriões: por faixa, quantos anfitriões e a média da parte.
# Com os nossos dados: 49,9 / 58,7 / 63,2 / 61,8 %. A faixa "1" dá o mesmo que no gráfico principal
# (um anfitrião = um anúncio); a "mais de 20" sobe de 57,0 para 61,8, porque as duas baleias
# passam a valer 2 votos em 74, em vez de 372 anúncios em 3 815
media_por_faixa = tabela_por_anfitriao.groupby("faixa")["parte_encontrada"].agg(["count", "mean"])
print(media_por_faixa * 100)


# --- Gráfico: um voto por anúncio contra um voto por anfitrião ---

# As duas maneiras de contar, lado a lado: a % do gráfico principal e a média por anfitrião
duas_contas = pd.DataFrame({
    "um voto por anúncio": encontrados.values,
    "um voto por anfitrião": media_por_faixa["mean"].values * 100,
}, index=encontrados.index)

ax = eixos["votos"]
duas_contas.plot.bar(ax=ax, width=0.8, color=["tab:blue", "tab:gray"])
for barras in ax.containers:                             # o número por cima de cada barra
    ax.bar_label(barras, fmt="%.1f")
ax.set_title("A mesma pergunta, contada de duas maneiras")
ax.set_xlabel("Nº de anúncios do anfitrião")
ax.set_ylabel("% de anúncios encontrados")
ax.set_ylim(0, 100)
ax.tick_params(axis="x", rotation=0)
ax.legend(loc="upper center", ncols=2)

# --- Gráfico: os quatro estados da licença em cada faixa (anexo) ---

# % de cada estado dentro de cada faixa (cada linha soma 100), com "no registo" em baixo
estados_por_faixa = pd.crosstab(dj["host_band"], dj["estado"], normalize="index") * 100
estados_por_faixa = estados_por_faixa[["no registo", "isento", "não encontrado", "vazio"]]

ax = eixos["estados"]
estados_por_faixa.plot.bar(ax=ax, stacked=True, width=0.8,
                           color=["tab:green", "tab:olive", "tab:red", "lightgray"])
for barras in ax.containers:                             # a % dentro de cada pedaço da barra
    ax.bar_label(barras, fmt="%.1f", label_type="center", fontsize=8)
ax.set_title("Os quatro estados da licença, por nº de anúncios do anfitrião")
ax.set_xlabel("Nº de anúncios do anfitrião")
ax.set_ylabel("% dos anúncios da faixa")
ax.set_ylim(0, 100)
ax.tick_params(axis="x", rotation=0)
ax.legend(title="Estado da licença", bbox_to_anchor=(1.01, 1), loc="upper left")

# Arrumar os painéis para os títulos e os nomes não ficarem uns em cima dos outros.
# w_pad e h_pad afastam os painéis, para cada imagem gravada não apanhar um bocado da vizinha
fig.tight_layout(w_pad=4, h_pad=3)


# --- Os anúncios que dizem estar isentos de registo pedem estadias longas

titulo("Os anúncios que dizem estar isentos de registo pedem estadias longas")

# Definir um número mínimo de noites para a máscara
estadia_longa = dj["minimum_nights"] >= 28
dj["estadia_longa"] = estadia_longa
# Sample com a máscara (estadia 28 dias no mínimo) aplicada:
print(f"Uma amostra de anúncios que exigem estadias longas (mais de 28 dias):")
print(dj[estadia_longa][["minimum_nights"]].sample(10, random_state=42))
# Contagem de verdadeiros e falsos (anúncios vazios dão sempre False)
print(f"Contagem de vazios na coluna minimum_nights: {dj["minimum_nights"].isna().sum()}")
print()
print(estadia_longa.value_counts())
# Agrupar resultados por estad da licença
estadia_longa_estados = dj.groupby("estado").agg(
    num_anuncios = ("id", "count"),
    mediana = ("minimum_nights", "median"),
    longos = ("estadia_longa", "sum"),
    percentagem = ("estadia_longa", "mean")
)
print()
print(estadia_longa_estados)



# --- Gravar os gráficos em imagens, para os slides ---

from matplotlib.transforms import Bbox

# A pasta das imagens fica dentro de data/, por isso não vai para o GitHub.
# A numeração continua a do Describe (imagens 1 a 4)
FIGURAS = DATA / "figuras"
FIGURAS.mkdir(exist_ok=True)       # cria a pasta se ainda não existir

def gravar_parte(nome, *paineis):
    """Grava só os painéis pedidos da janela, num ficheiro à parte"""
    caixa = Bbox.union([p.get_tightbbox() for p in paineis])     # o retângulo que os contém
    polegadas = caixa.transformed(fig.dpi_scale_trans.inverted())  # de píxeis para polegadas
    fig.savefig(FIGURAS / nome, bbox_inches=polegadas.padded(0.1), dpi=150)

gravar_parte("5_encontrados_por_faixa.png", eixos["faixas"])
gravar_parte("6_encontrados_por_zona.png", eixos["zonas"])
gravar_parte("7_duas_maneiras_de_contar.png", eixos["votos"])
gravar_parte("8_estados_por_faixa.png", eixos["estados"])

# Mostrar a janela com os quatro painéis. Um só plt.show(), no fim do ficheiro
# plt.show()



