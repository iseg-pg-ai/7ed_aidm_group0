import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import trim_mean, skew, kurtosis 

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
titulo("Média, mediana, média aparada, variância, desvio padrão, assimetria:")
print(f"Média: {dj[precos_elegiveis]["price_num"].mean():.2f}")
print(f"Mediana: {dj[precos_elegiveis]["price_num"].median():.2f}")
print(f"Media aparada: {trim_mean(dj.loc[precos_elegiveis, "price_num"], 0.1):.2f}")

# Quanto os preços variam à volta da média. A variância está em euros ao quadrado;
# o desvio-padrão (a raiz da variância) volta a estar em euros.
# O pandas divide por n − 1, como se faz numa amostra
print(f"Variância: {dj.loc[precos_elegiveis, "price_num"].var():.2f}")
print(f"Desvio Padrão: {dj.loc[precos_elegiveis, "price_num"].std():.2f}")
print(f"Assimetria: {skew(dj.loc[precos_elegiveis, "price_num"]):.2f}")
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

# --- Os gráficos, todos numa só janela ---

# Uma figura dividida em 6 colunas e 2 linhas. Cada nome ocupa as colunas onde aparece:
# em cima, os dois histogramas do preço (3 colunas cada);
# em baixo, o box plot por freguesia (4 colunas) e o histograma do logaritmo (2 colunas)
fig, eixos = plt.subplot_mosaic([["todos"] * 3 + ["ate_1000"] * 3,
                                 ["freguesias"] * 4 + ["log"] * 2],
                                figsize=(16, 9))

# --- Box plot do preço, uma caixa por freguesia ---

# Gráfico 1: uma caixa por freguesia (por ordem alfabética). A linha dentro da caixa
# é a mediana; os círculos são os preços fora dos limites da regra do box plot
ax = dj[precos_elegiveis].boxplot(column="price_num", by="neighbourhood_cleansed_ok", rot=90, ax=eixos["freguesias"])
plt.suptitle("")                                     # tirar o título automático do pandas
ax.set_title("Preço por noite, por freguesia (eixo cortado nos 1 000 €)")
ax.set_xlabel("")
ax.set_ylabel("Preço por noite (€)")
ax.set_ylim(0, 1000)                                  # cortar o eixo: sem isto, o 3 191 € espreme as caixas


# --- Histograma do preço ---

titulo("Histograma e assimetria do preço")

# Os 14 975 preços elegíveis, numa variável à parte para não repetir o .loc
precos = dj.loc[precos_elegiveis, "price_num"]

# Gráfico 2: dois histogramas lado a lado. À esquerda, todos os preços;
# à direita, só até 1 000 €, para se ver a forma (o 3 191 € encosta tudo à esquerda)
ax1 = eixos["todos"]
ax2 = eixos["ate_1000"]
ax1.hist(precos, bins=50)
ax1.set_title("Todos os preços")
ax1.set_xlabel("Preço por noite (€)")
ax1.set_ylabel("Nº de anúncios")
ax2.hist(precos[precos <= 1000], bins=50)
ax2.set_title("Só os preços até 1 000 € (eixo cortado)")
ax2.set_xlabel("Preço por noite (€)")
# As três medidas dos preços, desenhadas nos dois histogramas.
# São sempre as dos 14 975 preços, também no painel da direita (que só mostra até 1 000 €)
media = precos.mean()
mediana = precos.median()
dp = precos.std()

# Em cada painel: uma linha vertical na média, outra na mediana, uma faixa
# de 1 desvio-padrão à volta da média e linhas no 2.º e no 3.º desvio-padrão
for ax in [ax1, ax2]:
    ax.axvline(media, color="red", label=f"Média: {media:.2f} €")
    ax.axvline(mediana, color="yellow", label=f"Mediana: {mediana:.2f} €")
    ax.axvspan(media - dp, media + dp, color="green", alpha=0.1,
               label=f"Média ± 1 desvio-padrão ({dp:.2f} €)")
    # Linhas no 2.º e no 3.º desvio-padrão, só do lado direito:
    # do lado esquerdo cairiam abaixo de 0 € (−88,92 € e −219,33 €), onde não há preços
    ax.axvline(media + 2 * dp, color="green", linestyle="--",
               label=f"Média + 2 desvios-padrão ({media + 2 * dp:.2f} €)")
    ax.axvline(media + 3 * dp, color="green", linestyle=":",
               label=f"Média + 3 desvios-padrão ({media + 3 * dp:.2f} €)")
    ax.legend()


# --- O logaritmo e a assimetria ---

# O logaritmo de cada preço, numa variável à parte (a coluna price_num não muda).
# Todos os preços são maiores que 0 (o mais baixo é 14 €), por isso o logaritmo existe em todos.
# A assimetria desce de 4,52 para 0,09: com o logaritmo, a forma fica quase a de um sino
log_precos = np.log(precos)
print(f"Assimetria do logaritmo dos preços: {skew(log_precos).round(2)}")


# Gráfico 3: o histograma do logaritmo do preço. O logaritmo encolhe os preços
# grandes muito mais do que os pequenos, por isso a cauda da direita aproxima-se do resto
ax = eixos["log"]
ax.hist(log_precos, bins=50)
ax.set_title("Logaritmo do preço por noite")
ax.set_xlabel("log(preço)")
ax.set_ylabel("Nº de anúncios")
ax.axvline(log_precos.mean(), color="red", label=f"Média: {log_precos.mean():.2f}")
ax.axvline(log_precos.median(), color="yellow", label=f"Mediana: {log_precos.median():.2f}")
ax.legend()
plt.tight_layout()                                    # arrumar a janela dos preços: não cortar títulos nem nomes


# --- Média das médias e média ponderada ---

titulo("Média das médias e média ponderada")

# Por freguesia: quantos preços (count) e a média, da freguesia mais cara para a mais barata.
# As contas usam as médias sem arredondar; o .round(2) é só para imprimir
por_freguesia = dj[precos_elegiveis].groupby("neighbourhood_cleansed_ok")["price_num"].agg(["count", "mean"]).sort_values("mean", ascending=False)
print(por_freguesia.round(2))
print(f"Total preços encontrados: {por_freguesia["count"].sum()}")
print()

# Média das médias (148,32 €): cada freguesia conta o mesmo, seja Santa Clara (35 preços)
# ou Santa Maria Maior (3 399). As freguesias pequenas, quase todas mais baratas, puxam-na para baixo
print(f"Média das médias: {por_freguesia["mean"].mean().round(2)}")

# Média ponderada (171,90 €): cada média pesa tanto quanto o nº de preços da freguesia.
# Dá exatamente a média geral dos 14 975 preços (linha "Média" no início)
media_ponderada = (por_freguesia["mean"] * por_freguesia["count"]).sum() / por_freguesia["count"].sum()
print(f"Média ponderada: {media_ponderada:.2f}")

# Outra forma de calcular, com o numpy:
# print(np.average(por_freguesia["mean"], weights=por_freguesia["count"]).round(2))

# --- Coeficiente de Variação por freguesia ---

titulo("Coeficiente de Variação por freguesia")

# Por freguesia: quantos preços, a média e o desvio-padrão
print("Tabela com contagem, média e desvio padrão:")
variacao = dj[precos_elegiveis].groupby("neighbourhood_cleansed_ok")["price_num"].agg(["count", "mean", "std"])
print(variacao.round(2))

print()
print("Tabela com coeficiente de variação calculado:")
# Coluna nova cv: o desvio-padrão a dividir pela média, vezes 100, linha a linha.
# Dividir pela média permite comparar freguesias caras com baratas.
# No topo Marvila (138 %, só 76 preços: um ou dois anúncios caros chegam), no fundo Carnide (49 %).
# Arroios (98 %) varia muito com 1 832 preços: isso já é real, não é acaso
variacao["cv"] = (variacao["std"] / variacao["mean"]) * 100
print(variacao.sort_values("cv", ascending=False).round(2))

# --- Curtose do preço ---

titulo("Curtose do preço")

# A curtose diz se há muitos preços muito longe do centro, comparado com um sino.
# Há duas versões, que diferem exatamente em 3; diz sempre qual usas:
# fisher (a do scipy por defeito) compara com 0, o sino dá 0 → 47,17
# pearson (fisher=False) compara com 3, o sino dá 3 → 50,17
# Muito acima do sino: há muitos preços extremos (a cauda comprida à direita)

print(f" Curtose (fisher): {kurtosis(precos):.2f}")
print(f" Curtose (pearson): {kurtosis(precos, fisher=False):.2f}")


# --- Preencher os preços vazios com a mediana, só para mostrar ---

titulo("Preencher os preços vazios com a mediana (só para mostrar)")

# Uma técnica da aula 3: trocar os preços vazios pela mediana. Não a usamos no projeto,
# porque os vazios não estão espalhados ao acaso (fase 2, passo 9); aqui só se mostra o que ela faz.
# O price_imput é uma variável à parte: o price_estat e o dj não mudam

print(f"Nº de vazios encontrados na coluna de preço: {dj["price_estat"].isna().sum()}")

price_imput = dj["price_estat"].fillna(dj["price_estat"].median())
print(f"Nº de vazios encontrados na coluna de preço, imputada com a mediana: {price_imput.isna().sum()}")

print()
print(f"Sample da tabela original e imputada, lado a lado:")
print(pd.DataFrame({"original": dj["price_estat"], "imputado": price_imput}).sample(10, random_state=4).round(2))
print()

# As duas colunas lado a lado. A mediana fica igual (141,50), a média desce (171,90 → 168,04)
# e o desvio-padrão encolhe (130,41 → 122,27): 2 178 preços iguais no centro
# fazem parecer que os preços variam menos do que variam
print(pd.DataFrame({"original": dj["price_estat"].agg(["count", "mean", "median", "std"]).round(2),
                    "imputado": price_imput.agg(["count", "mean", "median", "std"]).round(2)}))


# --- As colunas de categorias ---

titulo("As categorias: contagens e percentagens")

# Para cada coluna de categorias: quantos anúncios de cada valor e a percentagem,
# e depois o valor mais comum (a moda). Cada coluna soma 17 153 anúncios.
# dropna=False conta também os vazios (nenhuma destas colunas tem).
# O "vazio" do estado não é uma célula vazia: é um valor, o anúncio sem licença
cols = ["estado", "room_type", "host_band"]

for c in cols:
    print(f"Coluna: {c}")
    # A host_band sai pela ordem das faixas (sort=False); as outras, da maior para a menor.
    # normalize=True dá a fração de cada valor; vezes 100 fica em percentagem
    if c == "host_band":
        print(pd.DataFrame({"anúncios": dj[c].value_counts(dropna=False, sort=False),
                          "percentagem": (dj[c].value_counts(dropna=False, sort=False, normalize=True) * 100).round(1)}))
       
    else:
        print(pd.DataFrame({"anúncios": dj[c].value_counts(dropna=False),
                        "percentagem": (dj[c].value_counts(dropna=False, normalize=True) * 100).round(1)}))
    # A moda: o valor mais comum ([0] tira o primeiro, caso haja empate)
    print(f"Valor mais comum (moda): {dj[c].mode()[0]}")
    print()

# --- Gráfico das categorias: o estado da licença ---

# Gráfico 4, numa segunda janela: uma barra por estado, da maior para a menor.
# Por cima de cada barra, o nº de anúncios e a percentagem
estados = dj["estado"].value_counts(dropna=False)
percentagens = (estados / estados.sum() * 100).round(1)

fig_estados, ax = plt.subplots(figsize=(8, 5))
barras = ax.bar(estados.index, estados.values)
ax.bar_label(barras, labels=[f"{n} ({p} %)" for n, p in zip(estados.values, percentagens.values)])
ax.set_title(f"Estado da licença de cada anúncio ({estados.sum()} anúncios)")
ax.set_ylabel("Nº de anúncios")
ax.set_ylim(0, estados.max() * 1.1)     # espaço por cima da barra mais alta, para o texto caber
fig_estados.tight_layout()


# --- Gravar os gráficos em imagens, para os slides ---

from matplotlib.transforms import Bbox

# A pasta das imagens fica dentro de data/, por isso não vai para o GitHub
FIGURAS = DATA / "figuras"
FIGURAS.mkdir(exist_ok=True)       # cria a pasta se ainda não existir

def gravar_parte(nome, *paineis):
    """Grava só os painéis pedidos da janela dos preços, num ficheiro à parte"""
    caixa = Bbox.union([p.get_tightbbox() for p in paineis])     # o retângulo que os contém
    polegadas = caixa.transformed(fig.dpi_scale_trans.inverted())  # de píxeis para polegadas
    fig.savefig(FIGURAS / nome, bbox_inches=polegadas.padded(0.1), dpi=150)

gravar_parte("1_preco_por_freguesia.png", eixos["freguesias"])
gravar_parte("2_histograma_preco.png", eixos["todos"], eixos["ate_1000"])
gravar_parte("3_histograma_log_preco.png", eixos["log"])
fig_estados.savefig(FIGURAS / "4_estados_licenca.png", dpi=150)

# Mostrar todos os gráficos ao mesmo tempo, em duas janelas: a dos preços e a dos estados.
# Um só plt.show(), no fim do ficheiro: com dois, o Mac voltava a mostrar o primeiro gráfico.
# Tem de vir depois de gravar as imagens: quando fechas as janelas, os gráficos deixam de existir
plt.show()



