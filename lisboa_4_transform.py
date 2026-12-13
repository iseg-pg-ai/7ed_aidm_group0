import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler, MinMaxScaler

pd.set_option("display.max_columns", None)   # mostrar todas as colunas, sem "..."
pd.set_option("display.width", 500)          # deixar a linha ir até 250 caracteres

DATA = Path(__file__).parent / "data"

def titulo(texto):
    """Imprime uma linha em branco e o título de secção"""
    print()
    print(f"=== {texto} ===")
    print()

# Ler a tabela do join: um anúncio por linha, já com os dados do RNAL
# parse_dates: as colunas das avaliações passam a ser datas (datetime64)
# dtype "Int64": inteiros que aceitam vazios. Sem isto, uma coluna de
# inteiros com vazios passava a ter decimais (1234 ficava 1234.0)

dj = pd.read_csv(DATA / "3_joined.csv", parse_dates=["first_review", "last_review"], dtype={"numero": "Int64", "NrRNAL": "Int64", "NrUtentes": "Int64"})

# Confirmar o tamanho da tabela e se as colunas ficaram com o tipo certo
print(dj.shape)
cols = ["numero", "NrRNAL", "NrUtentes", "first_review", "last_review"]
print(dj[cols].dtypes)


# --- Quantos anúncios tem cada host? ---

titulo("Quantos anúncios tem cada host?")

dj["host_n"] = dj.groupby("host_id")["id"].transform("count")   # retorna uma coluna com os mesmos indexes do original
print(dj.shape)
print(f"Nº anúncios: Mínimo ({dj["host_n"].min()}); Máximo ({dj["host_n"].max()})")


# --- Comparar a nossa contagem com a do AirBnB ---

titulo("Comparar a nossa contagem com a do AirBnB")
# True quando a nossa contagem (host_n) é igual à do Airbnb (calculated_host_listings_count)
comparar_colunas = dj["host_n"] == dj["calculated_host_listings_count"]

# Quantas linhas batem (True) e quantas não batem (False)
print(comparar_colunas.value_counts())

# Das que não batem, em quantas a nossa contagem é maior do que a do Airbnb
print(f"Linhas em que a nossa contagem é maior: {(dj["host_n"] > dj['calculated_host_listings_count']).sum()}")
print("Sample:")

# Ver 10 exemplos das linhas que não batem (random_state=42 escolhe sempre as mesmas)
print(dj[~comparar_colunas][["host_id", "host_n", "calculated_host_listings_count"]].sample(10, random_state=42))


# --- Como os anfitriões se distribuem? ---

titulo("Como os anfitriões se distribuem?")

anfitrioes = dj.drop_duplicates("host_id")
print("Distribuição de anfitriões por quantidade de anúncios por anfitrião (Top 3):")
print(anfitrioes.value_counts("host_n").sort_index().head(3))


print()
print(f"Estatísticas:")
print(anfitrioes["host_n"].describe().round(2))

# --- Dividir os anúncios e  hosts por bandas ---

titulo(" Nº anúncios por faixa")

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

titulo("Nº anfitriões por faixa ")

# O pandas liga as linhas pelo índice: cada anfitrião recebe a faixa da linha de dj com o mesmo índice
anfitrioes["host_band"] = corte

# Nº de anfitriões em cada faixa
print(anfitrioes["host_band"].value_counts(sort=False))


# --- A diferença de capacidade ---

titulo("A diferença de capacidade")

# True nos anúncios cujo registo foi encontrado no RNAL de Lisboa: só esses entram na comparação
em_lisboa = dj["em_lisboa"]

# Hóspedes anunciados menos utentes do registo. Fora de Lisboa fica vazio (.where)
# Positivo = anuncia mais do que o registo permite | zero = igual | negativo = anuncia menos
dj["dif_capacidade"] = (dj["accommodates"] - dj["NrUtentes"]).where(em_lisboa)

# Ver 10 exemplos para confirmar a conta
print(dj["dif_capacidade"].sample(10, random_state=42))

# Contar os anúncios acima, igual e abaixo do registo (os vazios não entram em nenhum dos três)
print(f"Nº anúncios que aceitam mais do que o registo: {(dj['dif_capacidade'] > 0).sum()}")
print(f"Nº anúncios que aceitam igual ao registo: {(dj['dif_capacidade'] == 0).sum()}")
print(f"Nº anúncios que aceitam menos do que o registo: {(dj['dif_capacidade'] < 0).sum()}")
print()

# Diferença mais baixa, mais alta e quantas linhas têm valor (devem ser as 9969 de Lisboa)
print(f"min: {dj["dif_capacidade"].min()}")
print(f"max: {dj["dif_capacidade"].max()}")
print(f"não vazios: {dj["dif_capacidade"].notna().sum()}")

titulo("Calcular os quartis")

# Quartis da diferença (os vazios ficam de fora): 25% dos anúncios estão abaixo de q1, 75% abaixo de q3
q1 = dj["dif_capacidade"].quantile(0.25)
q3 = dj["dif_capacidade"].quantile(0.75)

# Regra do box plot: um valor fora de [q1 − 1,5×IQR, q3 + 1,5×IQR] está fora do normal
iqr = q3 - q1
baixo = q1 - 1.5 * iqr
alto = q3 + 1.5 * iqr

# Colunas para ver os casos extremos lado a lado
comparar = ["room_type", "property_type", "accommodates", "NrUtentes", "Modalidade"]

# Quantos anúncios ficam abaixo e acima dos limites
print(f"Abaixo do limite de baixo: {(dj["dif_capacidade"] < baixo).sum()}")
print(f"Acima do limite de cima: {(dj["dif_capacidade"] > alto).sum()}")

# Mostrar os valores usados nos limites (com os nossos dados: q1 = -4, q3 = 0, limites -10 e 6)
print("Calcular quartis:")
print(f"q1: {q1}, q3: {q3}, iqr: {iqr}, baixo: {baixo}, alto: {alto}")
print()

# Ver os anúncios com a diferença mais baixa: quartos num hostel registado para 200 utentes (valor real, não é erro)
minimo = dj["dif_capacidade"] == dj["dif_capacidade"].min()
print(dj[minimo][comparar])

titulo("A capacidade por registo")

# Ficar só com os anúncios de Lisboa, os que têm registo para comparar
tabela_apenas_lisboa = dj[em_lisboa]
# print(len(tabela_apenas_lisboa))

# Uma linha por registo (NrRNAL), juntando todos os anúncios da mesma casa:
# soma = hóspedes anunciados, somados | utentes = capacidade do registo (igual em todas as linhas, basta a primeira)
# n_anuncios = quantos anúncios usam o registo | n_hosts = quantos anfitriões diferentes o usam
# n_tipos = quantos tipos de anúncio diferentes (room_type) usam o registo

registos_lisboa = tabela_apenas_lisboa.groupby("NrRNAL").agg(
    soma = ("accommodates", "sum"),
    utentes = ("NrUtentes", "first"),
    n_anuncios = ("id", "count"),
    n_hosts = ("host_id", "nunique"),
    n_tipos = ("room_type", "nunique")
)

# print(len(registos_lisboa))

# % de anúncios acima do registo: o .mean() ignora os vazios de fora de Lisboa, por isso conta só os 9969
print(f"Nº anúncios que aceitam mais do que o registo: {((dj['dif_capacidade'] > 0).mean() * 100).round(2)}%")

# Por registo: hóspedes somados menos a capacidade do registo
registos_lisboa["dif_capacidade"] = registos_lisboa["soma"] - registos_lisboa["utentes"]

# % de registos (casas) em que a soma dos anúncios passa a capacidade registada
excede = registos_lisboa['dif_capacidade'] > 0
print(f"Percentagem casas que aceitam mais do que o registo: {((excede.mean()) * 100).round(2)}%")

# Registos usados por mais de um anfitrião
multi_host = registos_lisboa["n_hosts"] > 1


print(f"Número de registos com mais de um anfitrião: {len(registos_lisboa[multi_host])}")

titulo("Registos que excedem capacidade e têm vários 'room_type'")

# Registos que excedem E misturam tipos (ex.: a casa inteira mais um quarto da mesma casa).
# Estes talvez não excedam: a casa inteira e os quartos dela não estão ocupados ao mesmo tempo,
# por isso somar os anúncios conta as mesmas camas duas vezes. Com os nossos dados: 97 dos 1276.

multi_tipos = registos_lisboa["n_tipos"] > 1
excede_e_multi_tipo = excede & multi_tipos

# print(registos_lisboa[excede_e_multi_tipo])
print(f"Total registos que excedem capacidade e tem vários 'room_type': {len(registos_lisboa[excede_e_multi_tipo])}")
print(f"Percentagem de registos que excedem e são multi-tipo: {(excede_e_multi_tipo.mean() * 100).round(2)}%")

# Os registos que excedem com um só tipo de anúncio: aqui não há camas contadas duas vezes,
# por isso são os casos mais fortes. Conta: 17,68% (todos os que excedem) − 1,34% (os que misturam tipos)
# = 16,34% (com os nossos dados). Para o slide: entre 8,8% (por anúncio) e 16,3% (por casa)

um_tipo = registos_lisboa["n_tipos"] == 1
excede_e_um_tipo = excede & um_tipo

print(f"Percentagem de registos que excedem e só têm um tipo: {((excede.mean()) * 100).round(2)}% - {(excede_e_multi_tipo.mean() * 100).round(2)}% = {(excede_e_um_tipo.mean() * 100).round(2)}%")


# --- Quem é superhost? ---

titulo("Quem é superhost?")

# O superhost passa de texto a número: "t" (sim) fica 1, "f" (não) fica 0.
# A coluna original (host_is_superhost) fica igual; esta é uma coluna nova.
# Com 1/0, a média da coluna é logo a parte dos anúncios com superhost
# (com os nossos dados: 5405 com 1, 11748 com 0, média 0,315 = 31,5%)

dj["superhost_sim"] = dj["host_is_superhost"].map({"t":1, "f":0})
print(dj["superhost_sim"].value_counts())
print(f"Percentagem de superhosts: {dj["superhost_sim"].mean().round(3) * 100:.2f}%")
print(dj.shape)

# --- Tipo de alojamento em colunas 0/1 ---

titulo("Tipo de alojamento em colunas 0/1")

# Mostra uma vez como uma categoria vira números (técnica da aula 4, "one hot encoding").
# Faz-se numa tabela à parte: o dj não muda, porque os gráficos e as contas usam o room_type em texto.

# Criar mini dataframe apenas com id e tipo de quarto
id_room_type = pd.DataFrame({"id": dj["id"], "room_type": dj["room_type"]})

# Aplicar one hot encoding: uma coluna por tipo de alojamento, com 1 na coluna do tipo do anúncio e 0 nas outras.
# dtype=int: escreve 1/0 em vez de True/False.
# Deve dar (17153, 5): o id e uma coluna para cada um dos 4 tipos.
id_room_type_dummies = pd.get_dummies(id_room_type, columns=["room_type"], dtype=int)
print(id_room_type_dummies.sample(10, random_state=42))
print(id_room_type_dummies.shape)

# Calcular médias sem a coluna id.
# A média de uma coluna 1/0 é a parte dos anúncios que têm 1; vezes 100 dá a percentagem.
# Multiplica-se antes de arredondar: ao contrário, os tipos pequenos davam 0.
# Com os nossos dados: 75,08% casa inteira, 23,72% quarto privado, 0,72% quarto de hotel, 0,48% quarto partilhado.
print()
print("Médias calculadas por tipo de quarto:")
print(((id_room_type_dummies.drop(columns="id").mean()) * 100).round(2))


# --- Códigos por ordem às faixas ---

titulo("Códigos por ordem às faixas")

# Dá a cada faixa um número pela sua ordem, numa coluna nova (host_band_cod); o host_band fica igual.
# .cat.codes usa a ordem com que o pd.cut criou as faixas: 1 → 0, 2 a 5 → 1, 6 a 20 → 2, mais de 20 → 3.
# Serve para faixas porque têm ordem: 3 é mesmo "maior" do que 0. Para categorias sem ordem (como a freguesia) não serviria.
# Com os nossos dados: 3668 / 4412 / 5258 / 3815 anúncios, os mesmos números das faixas.
dj["host_band_cod"] = dj["host_band"].cat.codes
print(dj["host_band_cod"].value_counts(sort=False))

# --- Trocar cada freguesia pela média do preço (target encoding) ---

titulo("Trocar cada freguesia pela média do preço (target encoding)")

# A freguesia não tem ordem, por isso não leva códigos 0, 1, 2…; em vez disso, cada freguesia
# é trocada por um número que diz alguma coisa: o preço médio dos seus anúncios.

# Calcular a média do preço por freguesia: uma série com 24 linhas, uma por freguesia.
# Usa o price_estat, o preço sem os bloqueios (feito no Clean).
freguesia_preco_media = dj.groupby("neighbourhood_cleansed_ok")["price_estat"].mean()

# Aplicar target encoding: o .map() procura a freguesia de cada anúncio na série acima e escreve a média dela numa coluna nova.
# Todos os anúncios da mesma freguesia ficam com o mesmo número (Santa Maria Maior: 201,73; Beato: 104,68).
# Até os anúncios sem preço recebem a média da sua freguesia, por isso deve dar 0 vazios.
dj["freg_preco_medio"] = dj["neighbourhood_cleansed_ok"].map(freguesia_preco_media)
print(dj["freg_preco_medio"].isna().sum())

# Ver as primeiras linhas lado a lado: dois anúncios de Santa Maria Maior, a 120 € e a 440 €, têm os dois 201,73.
print(dj[["freg_preco_medio", "neighbourhood_cleansed_ok", "price_estat"]].head())


# --- Pôr o preço numa escala comum --- 

titulo("Pôr o preço numa escala comum")

# Duas maneiras de pôr o preço numa escala comum (técnica da aula 4), em duas colunas novas; o price_estat fica igual.
# dj[["price_estat"]] leva [[ ]]: o sklearn quer receber uma tabela, mesmo com uma só coluna.
# .ravel() "achata" a tabela de uma coluna que o sklearn devolve, para caber numa coluna do dj.
# Os preços vazios continuam vazios nas colunas novas.

# StandardScaler: a cada preço tira a média e divide pelo desvio-padrão. Fica com média 0 e desvio-padrão 1;
# price_z = 2 quer dizer "2 desvios-padrão acima da média". Com os nossos dados vai de -1,21 a 23,15.
dj["price_z"] = StandardScaler().fit_transform(dj[["price_estat"]]).ravel()

# MinMaxScaler: o preço mais baixo fica 0, o mais alto fica 1, os outros ficam no meio.
# Com os nossos dados a mediana fica em 0,04: o anúncio de 3191 € puxa quase todos os preços para perto de 0.
dj["price_01"] = MinMaxScaler().fit_transform(dj[["price_estat"]]).ravel()

# Qual escolhia: o price_z. Com preços tão desiguais, o price_01 deixa mais de 90% dos anúncios entre 0 e 0,1
# e quase não os distingue; o price_z não fica preso a um só preço extremo.
# Nos gráficos e nos slides usa-se sempre o preço em euros; estas colunas ficam prontas para as cadeiras seguintes.

# Resumo das três colunas lado a lado (contagem, média, desvio-padrão, mínimo, quartis, máximo).
print(dj[["price_estat", "price_z", "price_01"]].describe().round(2))
print()
print("Nº de vazios nas colunas:")
print((dj[["price_estat", "price_z", "price_01"]].isna().sum()))


# --- Gravar nova tabela em ficheiro csv ---

titulo("Gravar nova tabela em ficheiro csv")

# Gravar a tabela dos anúncios (dj), não a dos registos: é esta que o Describe e o Compare leem.
# index=False: não grava o índice (0, 1, 2...); sem isto, ao ler o ficheiro aparecia uma coluna a mais, "Unnamed: 0".
# Deve dar 17153 linhas (no Transform nenhuma linha sai) e 52 colunas: as 44 do Join e 8 novas
# (host_n, host_band, dif_capacidade, superhost_sim, host_band_cod, freg_preco_medio, price_z, price_01).
# A tabela das colunas 0/1 do tipo de alojamento (id_room_type_dummies) não entra: fica só neste script.

print(f"Tabela a gravar: {dj.shape}")
dj.to_csv(DATA / "4_ready.csv", index=False)











