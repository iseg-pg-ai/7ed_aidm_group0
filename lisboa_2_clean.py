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

df = pd.read_csv(DATA / "1_loaded.csv", parse_dates=["first_review", "last_review"])
print(df.shape)

# df.info()
# --- Marcar hotéis ---

titulo("Marcar hotéis")

hotel_room =  df["room_type"].str.contains("Hotel", case=False)
hotel_property = df["property_type"].str.contains("Hotel", case=False)

# O mesmo anúncio pode ter a label "hotel" em mais do que uma coluna
# Um anúncio é hotel se qualquer das duas colunas disser "hotel". 
# A união junta os dois grupos e conta cada anúncio uma só vez.

e_hotel = hotel_room | hotel_property
print(f"Anúncios marcados como 'hotel': {e_hotel.sum()}")

df["flag_hotel"] = e_hotel
print(df["flag_hotel"].value_counts())

titulo("Ocorrências dentro da coluna property_type:")
print(df[df["flag_hotel"]]["property_type"].value_counts())

print(f"Total: {df[df["flag_hotel"]]["property_type"].value_counts().sum()}")

titulo("Ocorrências dentro da coluna room_type:")
print(df[df["flag_hotel"]]["room_type"].value_counts())

print(f"Total: {df[df['flag_hotel']]["room_type"].value_counts().sum()}")


# --- Marcar duplicados ---

titulo("Marcar duplicados")

# Verificar se existem linhas ou id's repetidos
print(f"Total ids duplicados: {df["id"].duplicated().sum()}")
print(f"Total de linhas duplicadas: {df.duplicated().sum()}")

# # Encontrar suspeitos
colunas_gemeos = ["host_id", "latitude", "longitude", "name", "room_type"]
pistas= ["license", "accommodates", "property_type", "first_review", "last_review", "id", "price_num"]
gemeos = df.duplicated(subset=colunas_gemeos, keep=False)
print("20 possíveis suspeitos, com respectivas colunas de interesse lado a lado:")
print(df[gemeos].sort_values(colunas_gemeos)[colunas_gemeos + pistas].head(20))

# nota para depois: comparar disparidade de preços entre gémeos

# --- Tratar licenças "Exempt" ---
# Converter para NaN

titulo('Tratar licenças "Exempt"')

print(f"Vazios antes: {df["license"].isna().sum()}")
df["license_num"] = df["license"].where(df["license"] != "Exempt")
print(f"Vazios depois: {df["license_num"].isna().sum()}")

resumo = df[gemeos].groupby(colunas_gemeos).agg(
    licencas = ("license_num", "nunique"),
    lotacoes = ("accommodates", "nunique"),
    com_datas = ("first_review", "count"),
    anuncios = ("first_review", "size"),
    inicio_mais_tarde = ("first_review", "max"),
    fim_mais_cedo = ("last_review", "min"),
    preco_min = ("price_num", "min"),
    preco_max = ("price_num", "max"),
    )

print(resumo["anuncios"].value_counts().sort_index())


# --- Função para classificar anúncios: diferente, em dúvida ou provavelmente o mesmo ---

def classificar(grupo):
    if grupo["licencas"] > 1:
        return "diferente"
    elif grupo["lotacoes"] > 1:
        return "diferente"
    elif grupo["com_datas"] < grupo["anuncios"]:
        return "em dúvida"
    elif grupo["inicio_mais_tarde"] <= grupo["fim_mais_cedo"]:
        return "provavelmente diferente"
    else:
        return "provavelmente o mesmo"

resumo["leitura"] = resumo.apply(classificar, axis=1)

titulo("Classificação dos candidatos a duplicados")
print(resumo["leitura"].value_counts())

titulo("Listar anúncios em dúvida")

em_duvida = resumo["leitura"] == "em dúvida"
print(resumo[em_duvida].head(10))

# O host 681370930 tem 4 anúncios que parecem ser quartos diferentes na mesma casa.
# Os quatro grupos partilham a licença 46273/AL
# Licenças diferentes querem dizer casas diferentes. A mesma licença nao significa o mesmo quarto,
# porque uma licença pode cobrir um prédio ou um B&B inteiro em que vários quartos são alugados de forma independente.

# 71 grupos de suspeitos (202 anúncios)
# 31 diferentes, 32 provavelmente diferentes, 8 em dúvida, 0 provavelmente o mesmo
# 8 ficam em dúvida devido à ausência de datas (ex: host_id: 681370930 license: 46273/AL)

# Conclusão:
# nenhum grupo saiu 'provavelmente o mesmo', 
# por isso não marcamos nenhum anúncio como duplicado; os 8 'em dúvida' ficam, por falta de datas


# --- Que hotéis têm licença AL? ---
# Encontramos alojamentos locais que se fazem rotular de hotel

titulo('Que "hotéis" têm licença AL?' )

tem_al = df["license"].str.contains("/AL", na=False)

# O rótulo é o anfitrião que escolhe, mas a licença é que manda (RNAL).
# Portanto: o anfitrião pode escolher "boutique hotel", mas a licença diz que é AL (iremos confirmar na fase de join)

hotel_sem_al = e_hotel & ~tem_al    # não tem licença AL e é marcado como hotel
hotel_com_al = e_hotel & tem_al     # tem licença AL, mas tem rótulo hotel

print(df[hotel_com_al]["property_type"].value_counts())
print()
print(f"Hotel com AL: {hotel_com_al.sum()} | Hotel sem AL: {hotel_sem_al.sum()}")

# de 424 anúncios marcados como hotel, 190 parecem ser AL (424 - 234 = 190)
# Portanto, actualizamos a coluna "flag_hotel"

df["flag_hotel"] = hotel_sem_al
print(df["flag_hotel"].value_counts())


# --- Marcar anúncios inactivos ---

titulo("Marcar anúncios inactivos")

flag_sem_reviews_12m = df["number_of_reviews_ltm"] == 0
flag_fechado = df["availability_365"] == 0
inactivo = flag_sem_reviews_12m & flag_fechado

print(f"Nº anúncios sem reviews nos últimos 12 meses: {flag_sem_reviews_12m.sum()}")
print(f"Nº anúncios sem disponibilidade nos próximos 365 dias: {flag_fechado.sum()}")
print(f"Nº anúncios sem reviews no último ano, nem disponibilidade no próximo: {inactivo.sum()}")

# Adicionar colunas novas ao dataframe

df["flag_sem_reviews_12m"] = flag_sem_reviews_12m
df["flag_fechado"] = flag_fechado
df["flag_inactivo"] = inactivo


# --- Resumo das marcas ---

# Daqui temos que decidir que marcas retiram anúncios que não contam como Alojamento Local
# Sugestão: flag_hotel e flag_inactivo
# Motivo 1: um hotel tem licença noutro registo, por isso pareceria incumpridor sem o ser
# Motivo 2: um anúncio provavelmente parado, e sem hóspedes, não está realmente no mercado
# flag_fechado pode acidentalmente incluir anúncios muito activos, cheios o ano todo

titulo("Resumo das marcas")

marcas = ["flag_hotel", "flag_sem_reviews_12m", "flag_fechado", "flag_inactivo"]
print(df[marcas].sum())


# --- Vazios por coluna ---

titulo("Vazios por coluna")

vazios = df.isna().sum()
print(vazios[vazios > 0])                    # mostra apenas as colunas com vazios
print("Em percentagens:")
print((df.isna().mean() * 100).round(2))     # mostra a percentagem de vazios

titulo("Verificações")

sem_primeira_review = df["first_review"].isna()
comparar_primeira_ultima_reviews = (sem_primeira_review == df["last_review"].isna()).all()
print(f"Os anúncios sem nenhuma primeira review também não têm nenhuma última review?: {comparar_primeira_ultima_reviews} (Total: {df["first_review"].isna().sum()})")

comparar_numeros_reviews = (df[sem_primeira_review]["number_of_reviews_ltm"] == 0).all()
print(f"Os anúncios sem primeira review também têm 0 reviews nos últimos 12 meses?: {comparar_numeros_reviews}")

sem_rating_reviews = df["review_scores_rating"].isna()
print(f"Vazios na coluna 'review_scores_rating': {sem_rating_reviews.sum()} ou {(sem_rating_reviews.mean()) * 100:.2f}%")

vazios_coincidem = sem_primeira_review == sem_rating_reviews
print(f"Os vazios do review_scores_rating estão exatamente nas mesmas linhas que os vazios do first_review?: {vazios_coincidem.all()}")


# first_review / last_review / review_scores_rating: deixar vazio — 1730 anúncios (10.09%) provavelmente nunca tiveram reviews
# (vazios nas mesmas linhas nas três colunas, e 0 reviews nos últimos 12 meses em todos)
# review_scores_rating: preencher com a média inventava notas para casas que ninguém avaliou

print()
print('Que percentagem dos anúncios fechados não tem preço?')
print()
print(pd.crosstab(df["flag_fechado"], df["price_num"].isna(),
                   rownames=["fechado"], colnames=["sem preço"]))
print()
print("Em percentagem:")
print((pd.crosstab(df["flag_fechado"], df["price_num"].isna(),
                   rownames=["fechado"], colnames=["sem preço"], normalize="index") * 100).round(1))
# price_num: deixar vazio — 97% dos anúncios provavelmente fechados não têm preço na coluna price_num.
# preencher inventava preços para casas que provavelmente não estão a alugar
# limite: 583 anúncios sem preço têm dias livres; o fecho não os explica (ficam vazios na mesma)


# --- Preços estranhos  ---

titulo("Preços estranhos")

q1 = df["price_num"].quantile(0.25)
q3 = df["price_num"].quantile(0.75)

iqr = q3 - q1
baixo = q1 - 1.5 * iqr
alto = q3 + 1.5 * iqr

print("Calcular quartis:")
print(f"q1: {q1}, q3: {q3}, iqr: {iqr}, baixo: {baixo}, alto: {alto}")
print()

df["flag_preco"] = (df["price_num"] < baixo) | (df["price_num"] > alto)
caro = df["price_num"] > 1000

print(f"Total preços estranhos encontrados: {df["flag_preco"].sum()}")
print(f"Total preços estranhos encontrados acima de 1000: {df["flag_preco"][caro].sum()}")


comparar = ["name", "host_id", "id", "room_type", "accommodates", "availability_365",
             "number_of_reviews_ltm", "price_num"]
print(df[df["flag_preco"]].sort_values("price_num", ascending=False)[comparar].head(20))

# exemplo verificado no site (7 dez): id 7750915, 2396.80 em set. com mínimo de 15 noites e 0 noites ocupadas;
# em dez. aceita 5 noites por ~100€/noite -> o preço de setembro era provavelmente um bloqueio temporário

# 19 dos 20 anúncios mais caros pertencem ao mesmo host, a Easyshare (id: 681544290). Vamos removê-lo do próximo print.


remover_host = df["host_id"] != 681544290
mascara = caro & remover_host
df["preco_por_pessoa"] = (df["price_num"] / df["accommodates"]).round(2)
df["bloqueio"] = caro & (df["preco_por_pessoa"] > 200)
sem_bloqueio = ~df["bloqueio"]

print()
print("Resultados sem o host Easyshare (id: 681544290):")
print(f"Total preços estranhos encontrados acima de 1000: {mascara.sum()}")
print(df[mascara].sort_values("price_num", ascending=False)[comparar + ["preco_por_pessoa", "bloqueio"]].head(20))

print(f"Bloqueios prováveis da Easyshare: {(df["bloqueio"] & ~remover_host).sum()}")
print(f"Bloqueios prováveis no total: {df["bloqueio"].sum()}")

titulo("Média, Mediana com e sem bloqueios")

print(f"Média com todas as linhas do dataset: {df["price_num"].mean().round(2)}")
print(f"Mediana com todas as linhas do dataset: {df["price_num"].median().round(2)}")
print(f"Média sem bloqueios: {df["price_num"][sem_bloqueio].mean().round(2)}")
print(f"Mediana sem bloqueios: {df["price_num"][sem_bloqueio].median().round(2)}")

# criar uma nova coluna price_estat para conter apenas os preços sem contar com os bloqueios
df["price_estat"] = df["price_num"].mask(df["bloqueio"])

print(f"Número de preços com os bloqueios: {df["price_num"].count()}")
print(f"Número de preços sem os bloqueios: {df["price_estat"].count()}")
print(f"Média calculada na coluna price_estat (preço sem os bloqueios): {df["price_estat"].mean().round(2)}")


# O valor elevado dos bloqueios arrasta a média para ~+17 euros. 
# A mediana pouco é afectada porque ela é um lugar na ordem ascendente de preços. Remover os bloqueios praticamente não altera esse lugar.


# --- Análise provisória de resultados  ---

# Análise dos resultados sem o host Easyshare
# V = casa grande verdadeira; B = bloqueio provável
# A regra utilizada é: um preço elevado para um AL com poucas pessoas provavelmente trata-se um bloqueio
# B = preço acima de 1000 e preco_por_pessoa > 200 (o V mais alto é 199,44; nas 88 casas não há nenhuma entre 199,44 e 250,31)

# Nota: 
# A regra só olha para o preço por pessoa, não para as reviews. 
# Abaixo dos 200 há várias casas para 6 pessoas, com 0 reviews, a cerca de 1 000 € (por exemplo "Lisbon10 D2", 1 004 €), e a regra chama-lhes V

# 1279063956698450213 Sunny T1 In The Heart of Santos --> B
# 18621288 Amazing Mezzanine House with Garden - City Centre --> B
# 1267379499676043273 Pink Palace - 16 bedrooms for large groups --> V 
# 7750915 Beautiful studio in a neighborhood --> B
# 20168407 Lisbon Soul: Spacious 2Br Flat Baixa Chiado --> B
# 48219110 Quiet location charming outdoor space 8 people  --> em dúvida: B, mas V também é provável
# 17444250 Heart Lisbon-Walk to Everything! Baixa Chiado --> B
# 913020201051565960 local privilegiado --> B
# 2979011 Lisbon, Champions League Final --> B
# 13663995 Big unit for groups (21Rooms&21Bathrooms) --> V
# 19990800 Whole building S.XIX 26rooms&26bathrooms --> V mas é o mesmo host da linha anterior e pode ser um possível duplicado do anúncio anterior
# 1161415613483800877 Studio Apartment 1.4  --> B
# 1531046166068142141, 1531050035177948118 e 1531041350292459643 Quarto duplo standard no centro de Lisboa --> B e provavelmente duplicados 
# 13388392 Mouraria Apartments #3D --> B
# 4652586 LUXURIOUS ALFAMA RIVERVIEW --> em dúvida: a regra diz V
# 935295231497993973 Rare Find! 4 Fully-Furnished Units at Altis Prime --> V? (anúncio indisponível)
# 893341461644153485 Lisbon HOUSE - World Youth Day 2023 (28/7 - 6/8) --> B
# 13478600 Alfama Sunrise --> B

# Preço mais alto por pessoa num V: 1267379499676043273 Pink Palace  (199.44)
# Preço mais alto por pessoa num B: 1279063956698450213 Sunny T1 In The Heart of Santos  (3200.00)


# --- Preço e desvio padrão  ---

titulo("Desvio padrão")

price_num_media = df["price_num"].mean()
price_num_dp = df["price_num"].std()
limite_price_num = price_num_media + (3 * price_num_dp)

print(f"Média do price_num: {price_num_media.round(2)}")
print(f"Desvio Padrão do price_num: {price_num_dp.round(2)}")
print(f"Limite price_num: {limite_price_num.round(2)}")

df["flag_preco_limite"] = df["price_num"] > limite_price_num
flag_price = df["flag_preco_limite"]
print(df[flag_price].sort_values("price_num", ascending=True)[comparar + ["flag_preco_limite"]].head(40))

titulo("Comparar flags de preço e limite: boxplot vs desvio padrão" )

print(pd.crosstab(df["flag_preco"], df["flag_preco_limite"], rownames=["boxplot"], colnames=["desvio padrão"]))
print()
print((pd.crosstab(df["flag_preco"], df["flag_preco_limite"],rownames=["boxplot"], colnames=["desvio padrão"],
                    normalize="index") * 100).round(2))

# o desvio padrão é útil para curvas aproximadamente normais, mas os outliers empurram a média para cima, e o limite também
# o boxplot é preferível aqui, com um limite de 362,5 euros, enquanto o devio padrão define um limite maior (1292.88)

titulo("Comparar bloqueios e limite desvio padrão")

print(pd.crosstab(df["bloqueio"], df["flag_preco_limite"], rownames=["bloqueio"], colnames=["desvio padrão"]))
print()
print((pd.crosstab(df["bloqueio"], df["flag_preco_limite"], rownames=["bloqueio"], colnames=["desvio padrão"],
                    normalize="index") * 100).round(2))

# A regra do desvio-padrão só olha para o preço, e mistura as casas grandes verdadeiras com os bloqueios.
# Exemplos: Pink Palace (16 pessoas), 3 191 € → V ou Whole building, 26 quartos → V
# São casas verdadeiramente grandes, que excedem o limite de 1292,88 euros, mas não são consideradas bloqueios.


# --- Gravar nova tabela em ficheiro csv ---

titulo("Gravar nova tabela em ficheiro csv")

print(f"Tabela a gravar: {df.shape}")
df.to_csv(DATA / "2_clean.csv", index=False)

