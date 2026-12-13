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

# O valor-p: a probabilidade de ver uma tabela tão afastada da esperada se a faixa não tivesse
# ligação nenhuma com "encontrado". Sai minúsculo (2,16 × 10⁻³⁷), por isso imprime-se em
# formato científico (:.2e); com :.2f apareceria 0.00.
# Com 17 153 anúncios, quase qualquer diferença dá um p minúsculo: o p diz que a ligação existe,
# o V (0,10) diz que é fraca. Vai para o anexo, só como indicação, porque os anúncios do mesmo
# anfitrião não são independentes uns dos outros (o teste supõe que são).
print(f"p: {p:.2e}")
# Graus de liberdade = (linhas − 1) × (colunas − 1) = (4 − 1) × (2 − 1) = 3
print(f"graus: {graus}")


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

# Estadia longa = o anúncio pede 30 noites ou mais. Porquê 30: a lei do Alojamento Local
# (DL 128/2014) fala de estadias de menos de 30 dias; a partir daí pode ser um arrendamento
# normal, que não precisa de registo de AL (ainda por confirmar no texto da lei).
# A coluna nova guarda True/False em cada anúncio, para depois a usar no groupby
estadia_longa = dj["minimum_nights"] >= 30
dj["estadia_longa"] = estadia_longa
# 10 anúncios ao acaso com estadia longa, para ver que a máscara escolheu bem
# (random_state=42: sai sempre a mesma amostra)
print(f"Uma amostra de anúncios que exigem estadias longas (30 noites ou mais):")
print(dj[estadia_longa][["minimum_nights"]].sample(10, random_state=42))
# Contagem de verdadeiros e falsos (anúncios vazios dão sempre False)
# Com os nossos dados: 607 True e 16 546 False; os 47 vazios contam como False
print(f"Contagem de vazios na coluna minimum_nights: {dj["minimum_nights"].isna().sum()}")
print()
print(estadia_longa.value_counts())
# Por estado da licença: nº de anúncios, a mediana das noites mínimas, quantos pedem estadia longa
# (somar True/False conta os True) e que parte (a média de True/False, de 0 a 1).
# Com os nossos dados: isento 508 de 3 405 (14,9 %), no registo 32 de 10 442 (0,3 %),
# não encontrado 1,5 %, vazio 2,9 %. Dos 607 anúncios com estadia longa, 508 são isentos
estadia_longa_estados = dj.groupby("estado").agg(
    num_anuncios = ("id", "count"),
    mediana = ("minimum_nights", "median"),
    longos = ("estadia_longa", "sum"),
    percentagem = ("estadia_longa", "mean")
)
print()
print(estadia_longa_estados)

# --- Que colunas de números andam juntas (correlação) ---

titulo("Que colunas de números andam juntas (correlação)")

# As 8 colunas de números que vamos comparar duas a duas. A correlação vai de −1 a 1:
# perto de 1 = quando uma sobe, a outra também sobe; perto de −1 = quando uma sobe, a outra desce;
# perto de 0 = não andam juntas
cols = ["price_estat", "accommodates", "availability_365",
         "number_of_reviews_ltm", "host_n", "review_scores_rating",
           "minimum_nights", "superhost_sim"]

# Pearson usa os próprios valores e mede se os pontos ficam perto de uma linha reta,
# por isso os preços muito altos puxam-no. Spearman troca cada valor pela sua posição
# (1.º, 2.º, 3.º...) e mede só "sobem juntas?": um preço extremo é apenas o último da fila.
# Com os nossos dados: preço × hóspedes 0,56 (Pearson) e 0,61 (Spearman)
print("Pearson:")
print(dj[cols].corr().round(2))
print()
print("Spearman:")
print(dj[cols].corr(method="spearman").round(2))

# Dividir o nº de hóspedes em 5 classes (ideia da Sónia), para ver o preço subir de classe em classe.
# right=False: cada classe inclui o número da esquerda, não o da direita
# [1, 3) → "1-2" | [3, 5) → "3-4" | [5, 7) → "5-6" | [7, 9) → "7-8" | [9, ∞) → "9 ou mais"
dj["classe_hospedes"] = pd.cut(dj["accommodates"],
                        bins = [1, 3, 5, 7, 9, np.inf],
                        labels =["1-2", "3-4", "5-6", "7-8", "9 ou mais"],
                        right=False)

# Por classe: quantos anúncios têm preço, a média e a mediana do preço.
# Com os nossos dados, as medianas sobem sempre: 101 / 153 / 204 / 258 / 377 €
preco_por_classe = dj.groupby("classe_hospedes").agg(
    num_anuncios = ("price_estat", "count"),
    media = ("price_estat", "mean"),
    mediana = ("price_estat", "median")
)
print()
print("O preço visto por classe:")
print(preco_por_classe.round(2))

# Correlação entre a classe de hóspedes e o preço, um anúncio de cada vez.
# A correlação só funciona com números: .cat.codes troca cada classe pela sua posição
# ("1-2" → 0, "3-4" → 1, ... "9 ou mais" → 4). Com os nossos dados: 0,57
print("Correlação Spearman entre bandas de hóspedes e preço:")
bandas_hospedes = dj["classe_hospedes"].cat.codes
print(dj["price_estat"].corr(bandas_hospedes, method="spearman").round(2))

# A mesma pergunta, mas só com as 5 medianas da tabela. Dá 1,00 porque 5 medianas que sobem
# sempre estão perfeitamente por ordem; não quer dizer que a ligação seja perfeita.
# Para o slide conta o 0,57 (um anúncio de cada vez), nunca o 1,00.
# A posição de cada classe (0 a 4), com o mesmo índice da tabela, para o pandas emparelhar as linhas
index_ajustado = pd.Series(range(len(preco_por_classe)), index=preco_por_classe.index)
print("Correlação Spearman entre bandas de hóspedes e medianas da tabela preço-por-classe:")
print(preco_por_classe["mediana"].corr(index_ajustado, method="spearman"))
print()

# --- os quatro estados lado a lado ---

titulo("os quatro estados lado a lado")

# Uma linha por estado da licença, para comparar os quatro grupos de anúncios:
# quantos são, que parte tem anfitrião superhost (a média de 0/1), a nota do meio
# e quantos têm nota ("count" não conta as notas vazias).
# Com os nossos dados: os "no registo" têm mais superhosts (36,47 %, contra 20,85 a 27,67 % nos outros);
# as notas medianas quase não mudam (4,68 a 4,77)
estados_por_anuncio = dj.groupby("estado").agg(
    num_anuncios = ("id", "count"),
    pct_superhost = ("superhost_sim", "mean"),
    nota_mediana = ("review_scores_rating", "median"),
    com_nota = ("review_scores_rating", "count")
)
# Só a coluna do superhost passa a percentagem (vezes 100); as outras ficam como estão
estados_por_anuncio["pct_superhost"] = (estados_por_anuncio["pct_superhost"] * 100).round(2)

print("Estados por anúncio:")
print(estados_por_anuncio)

# --- A força de cada fator (V de Cramér para vários fatores, anexo) ---

titulo("Que fator está mais ligado a 'encontrado no registo' (V de Cramér)")

# A mesma conta do V lá de cima, agora dentro de uma função, para a repetir com vários fatores.
# Recebe duas colunas, faz a tabela cruzada e devolve o V (0 = nenhuma ligação, 1 = ligação total)
# e o nº de anúncios que entraram na tabela (a crosstab deixa de fora as linhas com vazios).
def v_de_cramer(coluna_a, coluna_b):
    tabela = pd.crosstab(coluna_a, coluna_b)
    qui2, p, graus, esperadas = chi2_contingency(tabela, correction=False)
    n = tabela.values.sum()
    menor = min(tabela.shape) - 1
    return np.sqrt(qui2 / (n * menor)), n

# O preço em 4 grupos com o mesmo nº de anúncios cada (quartis): qcut corta pelos quartis.
# Os 2 178 anúncios sem preço ficam de fora, por isso aqui n = 14 975
quartis_preco = pd.qcut(dj["price_estat"], 4)

fatores = {
    "faixa do anfitrião": dj["host_band"],
    "quartis de preço": quartis_preco,
    "zona (6 freguesias + outras)": dj["zona"],
    "tipo de alojamento": dj["room_type"],
}

# Um V por fator, sempre contra a mesma coluna em_lisboa
resultados = {}
for nome, coluna in fatores.items():
    v_fator, n_fator = v_de_cramer(coluna, dj["em_lisboa"])
    resultados[nome] = {"V": round(v_fator, 2), "n": n_fator}

# Do mais forte para o mais fraco. Esperado: preço 0,17 | zona 0,17 | tipo 0,15 | faixa 0,10
ranking = pd.DataFrame(resultados).T.sort_values("V", ascending=False)
ranking["n"] = ranking["n"].astype(int)       # o .T deixa o n com casas decimais (14975.0); assim fica inteiro
print(ranking)
print()

# A faixa do anfitrião separada por tipo de alojamento: a ligação é fraca nas casas inteiras
# (0,10) e quase três vezes mais forte nos quartos privados (0,29)
for tipo in ["Entire home/apt", "Private room"]:
    so_este_tipo = dj["room_type"] == tipo
    v_tipo, n_tipo = v_de_cramer(dj.loc[so_este_tipo, "host_band"], dj.loc[so_este_tipo, "em_lisboa"])
    print(f"Faixa do anfitrião, só {tipo}: V = {v_tipo:.2f} (n = {n_tipo})")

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

# --- Gráficos das correlações (numa segunda janela) ---

# Nomes curtos em português para os eixos, pela mesma ordem de cols
nomes = ["preço", "hóspedes", "dias livres no ano", "comentários 12 meses",
         "anúncios do anfitrião", "nota", "noites mínimas", "superhost"]

fig_corr, (ax_pontos, ax_calor) = plt.subplots(1, 2, figsize=(17, 7))

# Gráfico de pontos: preço contra hóspedes. Um ponto por anúncio.
# alpha=0.15: pontos transparentes; onde há muitos uns em cima dos outros fica mais escuro
ax_pontos.scatter(dj["accommodates"], dj["price_estat"], s=8, alpha=0.15)
# A mediana do preço para cada nº de hóspedes, como uma linha por cima dos pontos
mediana_por_hospedes = dj.groupby("accommodates")["price_estat"].median()
ax_pontos.plot(mediana_por_hospedes.index, mediana_por_hospedes.values,
               color="tab:red", marker="o", label="mediana do preço")
ax_pontos.set_ylim(0, 1000)   # só até 1 000 €, para se ver a maioria (os 36 acima ficam fora do desenho)
ax_pontos.set_title("Preço contra nº de hóspedes (Spearman 0,61)")
ax_pontos.set_xlabel("Nº de hóspedes")
ax_pontos.set_ylabel("Preço por noite (€)")
ax_pontos.legend(loc="upper left")

# Heat map: a tabela de Spearman pintada. Vermelho = sobem juntas, azul = uma sobe e a outra desce
spearman = dj[cols].corr(method="spearman")
imagem = ax_calor.imshow(spearman, cmap="coolwarm", vmin=-1, vmax=1)
ax_calor.set_xticks(range(len(nomes)), nomes, rotation=45, ha="right")
ax_calor.set_yticks(range(len(nomes)), nomes)
# Escrever o número dentro de cada quadrado
for linha in range(len(nomes)):
    for coluna in range(len(nomes)):
        ax_calor.text(coluna, linha, f"{spearman.iloc[linha, coluna]:.2f}", ha="center", va="center")
ax_calor.set_title("Correlação de Spearman entre as colunas de números")
fig_corr.colorbar(imagem, ax=ax_calor)      # a barra ao lado que diz que cor é que número

fig_corr.tight_layout(w_pad=4)

# Gravar cada painel numa imagem à parte (a mesma ideia do gravar_parte, mas para esta janela)
for nome, painel in [("9_preco_contra_hospedes.png", ax_pontos),
                     ("10_mapa_de_correlacoes.png", ax_calor)]:
    caixa = painel.get_tightbbox().transformed(fig_corr.dpi_scale_trans.inverted())
    fig_corr.savefig(FIGURAS / nome, bbox_inches=caixa.padded(0.1), dpi=150)

# --- Gráfico: o preço por classe de hóspedes (numa terceira janela) ---

fig_classes, ax_classes = plt.subplots(figsize=(9, 6))

# Uma caixa por classe, com os preços dos anúncios dessa classe (só os que têm preço)
classes = preco_por_classe.index
precos_por_classe = [dj.loc[dj["classe_hospedes"] == c, "price_estat"].dropna() for c in classes]

# showfliers=False: não desenhar os pontos dos preços extremos, para as caixas não ficarem espalmadas
ax_classes.boxplot(precos_por_classe, tick_labels=classes, showfliers=False)

# A mediana de cada classe escrita por cima da sua caixa
for posicao, mediana in enumerate(preco_por_classe["mediana"], start=1):
    ax_classes.text(posicao, mediana, f"{mediana:.0f} €", ha="center", va="bottom",
                    color="tab:orange", fontweight="bold")

# O nº de anúncios de cada classe, por baixo do nome
ax_classes.set_xticks(range(1, len(classes) + 1),
                      [f"{c}\n(n = {n})" for c, n in zip(classes, preco_por_classe["num_anuncios"])])
ax_classes.set_title("Preço por noite, por nº de hóspedes")
ax_classes.set_xlabel("Nº de hóspedes")
ax_classes.set_ylabel("Preço por noite (€)")

fig_classes.tight_layout()
fig_classes.savefig(FIGURAS / "11_preco_por_classe_de_hospedes.png", dpi=150)

# --- As classes de hóspedes contadas de duas maneiras (numa quarta janela) ---

# As duas correlações, para escrever nos títulos 
rho_anuncios = dj["price_estat"].corr(bandas_hospedes, method="spearman")
rho_medianas = preco_por_classe["mediana"].corr(index_ajustado, method="spearman")
texto_anuncios = f"{rho_anuncios:.2f}".replace(".", ",")
texto_medianas = f"{rho_medianas:.2f}".replace(".", ",")

fig_sonia, (ax_medianas, ax_anuncios) = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
posicoes = np.arange(len(preco_por_classe))       # 0, 1, 2, 3, 4: uma posição por classe

# Esquerda: só as 5 medianas, com o valor escrito por cima de cada ponto
ax_medianas.plot(posicoes, preco_por_classe["mediana"], color="tab:red", marker="o", markersize=10, linewidth=2.5)
for x, mediana in zip(posicoes, preco_por_classe["mediana"]):
    ax_medianas.text(x, mediana + 25, f"{mediana:.0f} €", ha="center", color="tab:red", fontweight="bold")
ax_medianas.set_title(f"Só as 5 medianas\nSpearman = {texto_medianas}", fontsize=13)

# Direita: um ponto por anúncio. Cada ponto é empurrado um pouco para o lado, ao acaso,
# para os pontos da mesma classe não ficarem todos numa só linha vertical
sorteio = np.random.default_rng(0)                # sempre o mesmo sorteio, para o desenho não mudar
for x, classe in zip(posicoes, preco_por_classe.index):
    precos = dj.loc[dj["classe_hospedes"] == classe, "price_estat"].dropna()
    ax_anuncios.scatter(x + sorteio.uniform(-0.3, 0.3, len(precos)), precos, s=5, alpha=0.08, color="tab:blue")
ax_anuncios.plot(posicoes, preco_por_classe["mediana"], color="tab:red", marker="o", markersize=10,
                 linewidth=2.5, label="mediana")
total = preco_por_classe["num_anuncios"].sum()
ax_anuncios.set_title(f"Os {total} anúncios, um ponto cada\nSpearman = {texto_anuncios}", fontsize=13)
ax_anuncios.legend(loc="upper left")

# O que é igual nos dois painéis: nomes das classes com o n, eixo do preço até 1 000 €
for ax in (ax_medianas, ax_anuncios):
    ax.set_xticks(posicoes, [f"{c}\n(n = {n})" for c, n in zip(preco_por_classe.index, preco_por_classe["num_anuncios"])])
    ax.set_xlabel("Nº de hóspedes")
    ax.set_ylim(0, 1000)
    ax.grid(axis="y", alpha=0.3)
ax_medianas.set_ylabel("Preço por noite (€)")

acima_de_1000 = (dj["price_estat"] > 1000).sum()
fig_sonia.suptitle("Preço e classes de hóspedes: a mesma subida, contada de duas maneiras", fontsize=15)
fig_sonia.text(0.5, 0.005, f"Preços acima de 1 000 € ({acima_de_1000} anúncios) ficam fora do desenho.",
               ha="center", fontsize=9, color="gray")
fig_sonia.tight_layout(rect=(0, 0.03, 1, 1))
fig_sonia.savefig(FIGURAS / "12_classes_de_hospedes_duas_maneiras.png", dpi=150)

# --- Gráfico: encontrados no registo por faixa, casas inteiras contra quartos privados (quinta janela) ---

# O V do passo 11 diz que a faixa conta pouco nas casas inteiras (0,10) e muito mais nos quartos
# privados (0,29). Este gráfico mostra porquê: as mesmas barras do gráfico 5, mas separadas por tipo.
tipos = {"Entire home/apt": "Casas inteiras", "Private room": "Quartos privados"}
cores = {"Entire home/apt": "tab:blue", "Private room": "tab:orange"}

fig_tipos, ax_tipos = plt.subplots(figsize=(10, 6))
faixas = dj["host_band"].cat.categories           # "1", "2 a 5", "6 a 20", "mais de 20", por esta ordem
posicoes_faixas = np.arange(len(faixas))           # 0, 1, 2, 3: uma posição por faixa
largura = 0.38                                     # cada barra ocupa pouco menos de metade do espaço da faixa

for i, (tipo, nome) in enumerate(tipos.items()):
    so_este_tipo = dj[dj["room_type"] == tipo]
    # Por faixa: a % de encontrados (média de True/False × 100) e o nº de anúncios
    # observed=False: mostra as 4 faixas mesmo que alguma não tivesse anúncios deste tipo
    por_faixa = so_este_tipo.groupby("host_band", observed=False)["em_lisboa"].agg(["mean", "count"])
    percentagens = por_faixa["mean"] * 100

    # A V deste tipo, escrita na legenda (com vírgula, à portuguesa)
    v_tipo, n_tipo = v_de_cramer(so_este_tipo["host_band"], so_este_tipo["em_lisboa"])
    rotulo = f"{nome} (n = {n_tipo}, V = {v_tipo:.2f})".replace(".", ",")

    # A barra das casas fica à esquerda do centro da faixa, a dos quartos à direita
    x = posicoes_faixas + (i - 0.5) * largura
    ax_tipos.bar(x, percentagens, width=largura, color=cores[tipo], label=rotulo)

    # A % por cima de cada barra e o nº de anúncios dentro dela, junto à base
    for xi, pct, n_barra in zip(x, percentagens, por_faixa["count"]):
        ax_tipos.text(xi, pct + 1, f"{pct:.0f} %", ha="center", va="bottom", fontweight="bold")
        ax_tipos.text(xi, 2, f"n = {n_barra}", ha="center", va="bottom", fontsize=8, color="white")

ax_tipos.set_xticks(posicoes_faixas, faixas)
ax_tipos.set_xlabel("Nº de anúncios do anfitrião (faixa)")
ax_tipos.set_ylabel("% de anúncios que correspondem a uma casa registada em Lisboa")
ax_tipos.set_ylim(0, 100)
ax_tipos.set_title("Nas casas inteiras a faixa quase não conta; nos quartos privados conta muito")
ax_tipos.legend(loc="upper left")
ax_tipos.grid(axis="y", alpha=0.3)

fig_tipos.tight_layout()
fig_tipos.savefig(FIGURAS / "33_encontrados_por_faixa_e_tipo.png", dpi=150)
# Mostrar a janela com os quatro painéis. Um só plt.show(), no fim do ficheiro

plt.show()



