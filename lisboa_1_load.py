# -*- coding: utf-8 -*-
"""
lisboa_1_load.py

ETAPA 1 — LOAD
Projeto: Airbnb Lisboa vs. Registo Nacional de Alojamento Local (RNAL)

O que este script faz:
1. Lê integralmente os dois ficheiros originais.
2. Inspeciona TODAS as colunas dos dois datasets antes de selecionar variáveis.
3. Filtra o Airbnb e o RNAL para o concelho de Lisboa.
4. Seleciona as variáveis Airbnb necessárias aos objetivos seguintes.
5. Cria marcas de qualidade e de apoio à identificação de anúncios reais.
6. Regista regras, justificações, contagens e inventários no relatório HTML.

Princípios:
- As colunas originais selecionadas nunca são sobrescritas.
- As marcas são indicadores para análise/validação, não filtros automáticos.
- Não são eliminadas linhas por serem hotéis, suspeitas, paradas ou duplicadas.
- Preços em falta não são preenchidos.
- As datas originais são preservadas como texto no CSV.
- O RNAL é inspecionado nesta etapa; o cruzamento efetivo é feito na etapa 3.

Dependências:
    pip install pandas
"""

from pathlib import Path
from itertools import combinations
from datetime import datetime
import html
import os
import sys

import pandas as pd


# =====================================================================
# 1. CONFIGURAÇÃO DOS CAMINHOS
# =====================================================================

# A variável de ambiente permite testar ou executar o script noutra pasta.
# No computador da utilizadora será usada a pasta indicada abaixo.
PASTA = Path(
    os.environ.get(
        "AIRBNB_PROJECT_DIR",
        r"C:\Users\tamar\OneDrive\Ambiente de Trabalho\Documentos\Pós Graduação AI e Machine Learning\2. AI Data Modeling\Airbnb_Lisboa_relatorio_e_apresentacao\scripts"
    )
)

FICHEIRO_AIRBNB = PASTA / "listings.csv"
FICHEIRO_RNAL = PASTA / "Alojamento_Local.csv"

FICHEIRO_SAIDA = PASTA / "1_loaded.csv"
FICHEIRO_RELATORIO = PASTA / "pipeline_report.html"


# =====================================================================
# 2. FUNÇÕES GERAIS
# =====================================================================

def titulo(texto):
    """Imprime uma linha em branco e o título de secção."""
    print()
    print(f"==={texto}===")
    print()


def ler_csv(caminho):
    """Lê um CSV, tentando encodings comuns."""
    if not caminho.exists():
        raise FileNotFoundError(
            f"Não foi encontrado o ficheiro:\n{caminho}\n\n"
            "Confirma o nome do ficheiro e a pasta definida em PASTA."
        )

    ultimo_erro = None

    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            dataframe = pd.read_csv(
                caminho,
                encoding=encoding,
                low_memory=False
            )
            return dataframe, encoding
        except UnicodeDecodeError as erro:
            ultimo_erro = erro

    raise ValueError(
        f"Não foi possível ler {caminho.name}. "
        f"Último erro de encoding: {ultimo_erro}"
    )


def criar_perfil(dataframe, nome_dataset):
    """
    Cria um perfil de TODAS as colunas existentes no dataset.
    Não seleciona nem elimina colunas.
    """
    linhas = []

    for coluna in dataframe.columns:
        serie = dataframe[coluna]
        exemplos = (
            serie.dropna()
            .astype(str)
            .drop_duplicates()
            .head(3)
            .tolist()
        )

        linhas.append({
            "dataset": nome_dataset,
            "coluna": coluna,
            "tipo": str(serie.dtype),
            "total_linhas": len(dataframe),
            "valores_preenchidos": int(serie.notna().sum()),
            "valores_em_falta": int(serie.isna().sum()),
            "percentagem_em_falta": round(
                serie.isna().mean() * 100, 2
            ),
            "valores_unicos": int(serie.nunique(dropna=True)),
            "exemplos": " | ".join(exemplos)
        })

    return pd.DataFrame(linhas)


def tabela_html(dataframe, max_linhas=None):
    """Converte um DataFrame numa tabela HTML."""
    if dataframe.empty:
        return "<p><em>Sem registos para apresentar.</em></p>"

    mostrar = dataframe if max_linhas is None else dataframe.head(max_linhas)

    resultado = mostrar.to_html(
        index=False,
        border=0,
        classes="dados",
        escape=True,
        na_rep="—"
    )

    if max_linhas is not None and len(dataframe) > max_linhas:
        resultado += (
            f"<p class='nota'>A mostrar {max_linhas:,} de "
            f"{len(dataframe):,} linhas.</p>"
        )

    return resultado


def iniciar_relatorio():
    """Cria o relatório HTML inicial da etapa 1."""
    inicio = f"""<!DOCTYPE html>
<html lang="pt">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pipeline Airbnb Lisboa — Relatório de auditoria</title>
<style>
    body {{
        font-family: Arial, sans-serif;
        line-height: 1.5;
        color: #202124;
        max-width: 1250px;
        margin: 35px auto;
        padding: 0 22px;
    }}
    h1 {{ color: #17365D; }}
    h2 {{
        color: #1F4E79;
        border-bottom: 1px solid #ccd6e0;
        padding-bottom: 7px;
        margin-top: 36px;
    }}
    h3 {{ color: #365F91; margin-top: 25px; }}
    table.dados {{
        border-collapse: collapse;
        width: 100%;
        margin: 12px 0 22px;
        font-size: 12px;
    }}
    table.dados th {{
        background: #eaf0f6;
        text-align: left;
    }}
    table.dados th, table.dados td {{
        border: 1px solid #d5dce3;
        padding: 6px 8px;
        vertical-align: top;
    }}
    table.dados tr:nth-child(even) {{ background: #f7f9fb; }}
    .nota {{ color: #5f6368; font-size: 12px; }}
    .aviso {{
        background: #fff4e5;
        border-left: 4px solid #e39b35;
        padding: 12px 15px;
        margin: 14px 0;
    }}
    .ok {{
        background: #edf7ed;
        border-left: 4px solid #4b9b50;
        padding: 12px 15px;
        margin: 14px 0;
    }}
    code {{ background: #f1f3f4; padding: 2px 4px; }}
    section {{ margin-bottom: 28px; }}
</style>
</head>
<body>
<h1>Relatório de auditoria do pipeline</h1>
<p><strong>Projeto:</strong> Airbnb Lisboa vs. Registo Nacional de Alojamento Local</p>
<p><strong>Etapa:</strong> 01 — Load</p>
<p><strong>Gerado em:</strong> {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
"""
    FICHEIRO_RELATORIO.write_text(inicio, encoding="utf-8")


def adicionar_secao_relatorio(titulo_secao, conteudo_html):
    """
    Acrescenta uma secção ao relatório existente.
    As etapas 2, 3 e 4 poderão reutilizar este mecanismo.
    """
    if not FICHEIRO_RELATORIO.exists():
        iniciar_relatorio()

    texto = FICHEIRO_RELATORIO.read_text(encoding="utf-8")
    marcador = "</body>"

    secao = (
        f"\n<section><h2>{html.escape(titulo_secao)}</h2>"
        f"{conteudo_html}</section>\n"
    )

    if marcador in texto:
        texto = texto.replace(marcador, secao + marcador)
    else:
        texto += secao + "\n</body>\n</html>"

    FICHEIRO_RELATORIO.write_text(texto, encoding="utf-8")


def finalizar_relatorio():
    """Fecha o documento HTML."""
    if not FICHEIRO_RELATORIO.exists():
        iniciar_relatorio()

    texto = FICHEIRO_RELATORIO.read_text(encoding="utf-8")

    if "</body>" not in texto:
        texto += "\n</body>\n</html>"
    elif "</html>" not in texto:
        texto = texto.replace("</body>", "</body>\n</html>")

    FICHEIRO_RELATORIO.write_text(texto, encoding="utf-8")


def converter_preco(serie):
    """
    Converte preços em texto para numérico sem alterar a coluna original.
    Exemplos aceites: '$1,250.00', '1250.00', '€ 125,00'.
    """
    texto = serie.astype("string").str.strip()

    # Remove símbolos monetários e espaços.
    texto = texto.str.replace(r"[^\d,.\-]", "", regex=True)

    # Neste ficheiro Airbnb, os valores seguem o formato decimal anglo-saxónico:
    # vírgulas como separadores de milhares e ponto como separador decimal.
    texto = texto.str.replace(",", "", regex=False)

    return pd.to_numeric(texto, errors="coerce")


# =====================================================================
# 3. IDENTIFICAÇÃO DE POSSÍVEIS DUPLICADOS
# =====================================================================

def classificar_grupo_duplicado(grupo):
    """
    Aplica, pela ordem definida no projeto, as quatro perguntas:

    1. Licenças diferentes -> casas diferentes.
    2. Capacidades diferentes -> casas diferentes.
    3. Datas first_review/last_review em falta -> incerto.
    4. Períodos de reviews:
       - todos os pares se sobrepõem -> provavelmente casas diferentes;
       - nenhum par se sobrepõe -> provavelmente a mesma casa republicada;
       - resultado misto -> incerto.
    """

    licencas = (
        grupo["license"]
        .dropna()
        .astype(str)
        .str.strip()
        .str.upper()
    )
    licencas = licencas[licencas.ne("")].unique()

    if len(licencas) > 1:
        return (
            "casas_diferentes_licencas",
            "Foram encontradas licenças diferentes."
        )

    capacidades = grupo["accommodates"].dropna().unique()

    if len(capacidades) > 1:
        return (
            "casas_diferentes_capacidade",
            "Os anúncios aceitam números diferentes de hóspedes."
        )

    if (
        grupo["_first_review_dt"].isna().any()
        or grupo["_last_review_dt"].isna().any()
    ):
        return (
            "incerto_datas_reviews",
            "Falta first_review ou last_review em pelo menos um anúncio."
        )

    resultados_pares = []

    for indice_a, indice_b in combinations(grupo.index, 2):
        anuncio_a = grupo.loc[indice_a]
        anuncio_b = grupo.loc[indice_b]

        inicio_a = anuncio_a["_first_review_dt"]
        fim_a = anuncio_a["_last_review_dt"]
        inicio_b = anuncio_b["_first_review_dt"]
        fim_b = anuncio_b["_last_review_dt"]

        sobreposicao = max(inicio_a, inicio_b) <= min(fim_a, fim_b)
        resultados_pares.append(sobreposicao)

    if resultados_pares and all(resultados_pares):
        return (
            "casas_diferentes_periodos_sobrepostos",
            "Os períodos de reviews de todos os pares se sobrepõem."
        )

    if resultados_pares and not any(resultados_pares):
        return (
            "provavel_mesma_casa_republicada",
            "Os períodos de reviews de nenhum par se sobrepõem."
        )

    return (
        "incerto_periodos_mistos",
        "Os pares apresentam resultados mistos de sobreposição."
    )


def marcar_grupos_duplicados(df):
    """
    Agrupa por:
    - mesmo host_id;
    - latitude e longitude exatamente iguais;
    - mesmo name;
    - mesmo room_type.

    Registos sem algum dos campos necessários à chave não são agrupados.
    Nenhuma linha é eliminada.
    """

    chaves = [
        "host_id",
        "latitude",
        "longitude",
        "name",
        "room_type"
    ]

    df["duplicate_group_id"] = pd.Series(
        pd.NA, index=df.index, dtype="string"
    )
    df["flag_grupo_duplicado"] = False
    df["estado_duplicado"] = "sem_grupo_duplicado"
    df["motivo_duplicado"] = ""

    # Datas auxiliares para comparação. As colunas originais mantêm-se intactas.
    df["_first_review_dt"] = pd.to_datetime(
        df["first_review"], errors="coerce"
    )
    df["_last_review_dt"] = pd.to_datetime(
        df["last_review"], errors="coerce"
    )

    # Exigir todas as chaves preenchidas evita agrupar anúncios
    # diferentes apenas porque partilham valores em falta.
    registos_com_chave = df.dropna(subset=chaves)

    grupos = registos_com_chave.groupby(
        chaves,
        sort=False,
        dropna=True
    )

    resumo = []
    numero_grupo = 0

    for chave, grupo in grupos:
        if len(grupo) <= 1:
            continue

        numero_grupo += 1
        grupo_id = f"DUP_{numero_grupo:03d}"

        estado, motivo = classificar_grupo_duplicado(grupo)

        indices = grupo.index
        df.loc[indices, "duplicate_group_id"] = grupo_id
        df.loc[indices, "flag_grupo_duplicado"] = True
        df.loc[indices, "estado_duplicado"] = estado
        df.loc[indices, "motivo_duplicado"] = motivo

        resumo.append({
            "duplicate_group_id": grupo_id,
            "n_anuncios": len(grupo),
            "host_id": grupo["host_id"].iloc[0],
            "name": grupo["name"].iloc[0],
            "latitude": grupo["latitude"].iloc[0],
            "longitude": grupo["longitude"].iloc[0],
            "room_type": grupo["room_type"].iloc[0],
            "estado_duplicado": estado,
            "motivo_duplicado": motivo
        })

    df["flag_duplicado_provavel"] = (
        df["estado_duplicado"] == "provavel_mesma_casa_republicada"
    )
    df["flag_duplicado_incerto"] = (
        df["estado_duplicado"].str.startswith("incerto")
    )

    df.drop(
        columns=["_first_review_dt", "_last_review_dt"],
        inplace=True
    )

    return pd.DataFrame(resumo)


# =====================================================================
# 4. EXECUÇÃO DO PIPELINE — ETAPA 1
# =====================================================================

def main():

    iniciar_relatorio()

    # -----------------------------------------------------------------
    # 4.1 Ler os dois datasets integralmente
    # -----------------------------------------------------------------

    titulo("1. Leitura dos ficheiros originais")

    airbnb, encoding_airbnb = ler_csv(FICHEIRO_AIRBNB)
    rnal, encoding_rnal = ler_csv(FICHEIRO_RNAL)

    print(
        f"Airbnb: {len(airbnb):,} linhas × "
        f"{len(airbnb.columns)} colunas"
    )
    print(
        f"RNAL:   {len(rnal):,} linhas × "
        f"{len(rnal.columns)} colunas"
    )
    print(f"Encoding Airbnb: {encoding_airbnb}")
    print(f"Encoding RNAL: {encoding_rnal}")

    adicionar_secao_relatorio(
        "1. Leitura dos ficheiros originais",
        f"""
        <p>Airbnb: <strong>{len(airbnb):,}</strong> linhas e
        <strong>{len(airbnb.columns)}</strong> colunas.</p>
        <p>RNAL: <strong>{len(rnal):,}</strong> linhas e
        <strong>{len(rnal.columns)}</strong> colunas.</p>
        <p>Encoding Airbnb: {html.escape(encoding_airbnb)}.
        Encoding RNAL: {html.escape(encoding_rnal)}.</p>
        <p>Os dois ficheiros foram lidos integralmente. Nenhuma coluna
        ou linha foi eliminada nesta operação.</p>
        """
    )

    # -----------------------------------------------------------------
    # 4.2 Inspecionar TODAS as colunas antes de selecionar
    # -----------------------------------------------------------------

    titulo("2. Inspeção integral das colunas")

    perfil_airbnb = criar_perfil(airbnb, "Airbnb")
    perfil_rnal = criar_perfil(rnal, "RNAL")

    perfil_completo = pd.concat(
        [perfil_airbnb, perfil_rnal],
        ignore_index=True
    )

    print("Perfil de colunas criado.")
    print(f"Colunas Airbnb inspecionadas: {len(perfil_airbnb)}")
    print(f"Colunas RNAL inspecionadas: {len(perfil_rnal)}")

    # Guardar também os inventários em CSV para consulta independente.
    perfil_airbnb.to_csv(
        PASTA / "airbnb_column_profile.csv",
        index=False,
        encoding="utf-8-sig"
    )
    perfil_rnal.to_csv(
        PASTA / "rnal_column_profile.csv",
        index=False,
        encoding="utf-8-sig"
    )

    adicionar_secao_relatorio(
        "2. Inspeção integral das colunas",
        f"""
        <p>Antes de qualquer seleção, foram inspecionadas todas as colunas
        dos dois ficheiros.</p>
        <p>Airbnb: {len(perfil_airbnb)} colunas.
        RNAL: {len(perfil_rnal)} colunas.</p>
        <p>Para cada coluna foram registados tipo, número de valores
        preenchidos, valores em falta, percentagem em falta, valores
        únicos e exemplos.</p>
        <h3>Inventário completo — Airbnb</h3>
        {tabela_html(perfil_airbnb)}
        <h3>Inventário completo — RNAL</h3>
        {tabela_html(perfil_rnal)}
        <p>Os inventários também foram exportados para
        <code>airbnb_column_profile.csv</code> e
        <code>rnal_column_profile.csv</code>.</p>
        """
    )

    # -----------------------------------------------------------------
    # 4.3 Verificar variáveis geográficas e filtrar Lisboa
    # -----------------------------------------------------------------

    titulo("3. Filtro geográfico — Airbnb")

    coluna_concelho_airbnb = "neighbourhood_group_cleansed"

    if coluna_concelho_airbnb not in airbnb.columns:
        raise KeyError(
            f"Não existe a coluna {coluna_concelho_airbnb!r} no Airbnb."
        )

    n_airbnb_antes = len(airbnb)

    mascara_lisboa = (
        airbnb[coluna_concelho_airbnb]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.casefold()
        .eq("lisboa")
    )

    airbnb_lisboa = airbnb.loc[mascara_lisboa].copy()
    n_airbnb_depois = len(airbnb_lisboa)

    print(f"Linhas antes do filtro: {n_airbnb_antes:,}")
    print(f"Linhas depois do filtro: {n_airbnb_depois:,}")
    print(f"Linhas fora de Lisboa: {n_airbnb_antes - n_airbnb_depois:,}")

    adicionar_secao_relatorio(
        "3. Filtro geográfico — Airbnb",
        f"""
        <p>Regra: <code>{coluna_concelho_airbnb} == 'Lisboa'</code>,
        ignorando diferenças entre maiúsculas/minúsculas e espaços
        exteriores.</p>
        <p>Antes: {n_airbnb_antes:,}. Depois: <strong>{n_airbnb_depois:,}</strong>.
        Fora do concelho: {n_airbnb_antes - n_airbnb_depois:,}.</p>
        <p>O filtro representa o concelho de Lisboa e não a Área
        Metropolitana de Lisboa.</p>
        """
    )

    # -----------------------------------------------------------------
    # 4.4 Filtrar RNAL para Lisboa apenas para inspeção e validação
    # -----------------------------------------------------------------

    titulo("4. Filtro geográfico — RNAL")

    coluna_concelho_rnal = "Concelho"

    if coluna_concelho_rnal not in rnal.columns:
        raise KeyError(f"Não existe a coluna {coluna_concelho_rnal!r} no RNAL.")

    n_rnal_antes = len(rnal)

    mascara_rnal_lisboa = (
        rnal[coluna_concelho_rnal]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.casefold()
        .eq("lisboa")
    )

    rnal_lisboa = rnal.loc[mascara_rnal_lisboa].copy()
    n_rnal_depois = len(rnal_lisboa)

    print(f"Linhas RNAL antes do filtro: {n_rnal_antes:,}")
    print(f"Linhas RNAL depois do filtro: {n_rnal_depois:,}")

    adicionar_secao_relatorio(
        "4. Filtro geográfico — RNAL",
        f"""
        <p>Regra: <code>{coluna_concelho_rnal} == 'Lisboa'</code>.</p>
        <p>Antes: {n_rnal_antes:,}. Depois:
        <strong>{n_rnal_depois:,}</strong>.</p>
        <p>O RNAL filtrado é usado nesta etapa para confirmar a dimensão
        geográfica do universo de registos. O cruzamento de licenças
        com os anúncios Airbnb fica reservado à etapa 3.</p>
        """
    )

    # -----------------------------------------------------------------
    # 4.5 Selecionar variáveis após a inspeção e os filtros
    # -----------------------------------------------------------------

    titulo("5. Seleção justificada das variáveis Airbnb")

    # Esta lista aparece DEPOIS da leitura, inspeção e filtro geográfico.
    # A seleção é orientada pelos objetivos do projeto, não pela ordem
    # ou conveniência das colunas no ficheiro original.
    colunas_projeto = [
        "id",                              # Identificador único do anúncio
        "name",                            # Nome; identificação de grupos semelhantes
        "host_id",                         # Identificador do anfitrião
        "host_name",                       # Nome do anfitrião
        "host_listings_count",             # Dimensão da carteira do anfitrião
        "calculated_host_listings_count",  # Indicador adicional de dimensão do operador
        "neighbourhood_cleansed",          # Bairro/zona
        "neighbourhood_group_cleansed",    # Concelho
        "latitude",                        # Coordenada para localização e duplicados
        "longitude",                       # Coordenada para localização e duplicados
        "property_type",                   # Tipo de propriedade; regra de hotéis
        "room_type",                       # Tipo de quarto; regra de hotéis e duplicados
        "accommodates",                    # Capacidade anunciada; comparação com RNAL
        "bedrooms",                        # Dimensão do alojamento
        "price",                           # Preço original
        "availability_365",                # Disponibilidade anual; marca de anúncio parado
        "number_of_reviews",               # Atividade/reviews
        "first_review",                    # Primeira review; análise temporal
        "last_review",                     # Última review; períodos de reviews
        "license"                          # Texto original da licença
    ]

    colunas_em_falta = [
        coluna for coluna in colunas_projeto
        if coluna not in airbnb_lisboa.columns
    ]

    if colunas_em_falta:
        raise KeyError(
            "Faltam colunas necessárias no Airbnb: "
            + ", ".join(colunas_em_falta)
        )

    # Não se seleciona nenhuma coluna do RNAL para o CSV Airbnb nesta etapa.
    df = airbnb_lisboa[colunas_projeto].copy()

    print(f"Linhas antes da seleção: {len(airbnb_lisboa):,}")
    print(f"Linhas depois da seleção: {len(df):,}")
    print(f"Colunas originais selecionadas: {len(colunas_projeto)}")

    justificacoes = {
        "id": "Identificação inequívoca do anúncio.",
        "name": "Comparação de anúncios com o mesmo nome.",
        "host_id": "Identificação do anfitrião e dimensão do operador.",
        "host_name": "Descrição dos grupos de anfitriões.",
        "host_listings_count": "Dimensão da carteira do anfitrião.",
        "calculated_host_listings_count": "Indicador complementar da dimensão do operador.",
        "neighbourhood_cleansed": "Análise por bairro/zona.",
        "neighbourhood_group_cleansed": "Filtro do concelho de Lisboa.",
        "latitude": "Análise espacial e identificação de anúncios no mesmo local.",
        "longitude": "Análise espacial e identificação de anúncios no mesmo local.",
        "property_type": "Tipo de alojamento e identificação operacional de hotéis.",
        "room_type": "Tipo de quarto e identificação operacional de hotéis/duplicados.",
        "accommodates": "Comparação da capacidade anunciada com a capacidade RNAL.",
        "bedrooms": "Caracterização da dimensão do alojamento.",
        "price": "Análise dos preços; valor original preservado.",
        "availability_365": "Marca operacional de anúncio parado.",
        "number_of_reviews": "Caracterização da atividade do anúncio.",
        "first_review": "Comparação temporal com a data de registo RNAL.",
        "last_review": "Análise dos períodos de reviews em grupos semelhantes.",
        "license": "Correspondência com o número de registo RNAL."
    }

    tabela_selecao = pd.DataFrame({
        "coluna": colunas_projeto,
        "justificacao": [justificacoes[c] for c in colunas_projeto]
    })

    adicionar_secao_relatorio(
        "5. Seleção justificada das variáveis Airbnb",
        f"""
        <p>Depois da inspeção integral, foram selecionadas
        <strong>{len(colunas_projeto)} colunas originais</strong>,
        de acordo com os objetivos 1, 2, 3, 4, 4a e 4b.</p>
        <p>Antes da seleção: {len(airbnb_lisboa):,} linhas.
        Depois: {len(df):,} linhas. A seleção de colunas não elimina linhas.</p>
        {tabela_html(tabela_selecao)}
        <p>As colunas originais são preservadas. As variáveis calculadas
        serão acrescentadas com nomes novos.</p>
        """
    )

    # -----------------------------------------------------------------
    # 4.6 Converter preço sem sobrescrever o original
    # -----------------------------------------------------------------

    titulo("6. Conversão auxiliar do preço")

    df["price_num"] = converter_preco(df["price"])

    n_preco_valido = int(df["price_num"].notna().sum())
    n_preco_falta = int(df["price_num"].isna().sum())

    print(f"Preços numéricos válidos: {n_preco_valido:,}")
    print(f"Preços em falta/não convertíveis: {n_preco_falta:,}")

    adicionar_secao_relatorio(
        "6. Conversão auxiliar do preço",
        f"""
        <p>Foi criada <code>price_num</code> a partir da coluna original
        <code>price</code>. A coluna <code>price</code> não foi alterada.</p>
        <p>Preços convertidos: {n_preco_valido:,}.
        Em falta/não convertíveis: {n_preco_falta:,}.</p>
        <p>Os preços em falta não são preenchidos.</p>
        """
    )

    # -----------------------------------------------------------------
    # 4.7 Preços estranhos — regra IQR
    # -----------------------------------------------------------------

    titulo("7. Identificação de preços estranhos")

    precos_validos = df["price_num"].dropna()

    if precos_validos.empty:
        q1 = q3 = iqr = limite_baixo = limite_alto = float("nan")
        df["flag_preco"] = False
    else:
        q1 = precos_validos.quantile(0.25)
        q3 = precos_validos.quantile(0.75)
        iqr = q3 - q1
        limite_baixo = q1 - 1.5 * iqr
        limite_alto = q3 + 1.5 * iqr

        df["flag_preco"] = (
            (df["price_num"] < limite_baixo)
            | (df["price_num"] > limite_alto)
        ).fillna(False)

    df["flag_caro"] = df["price_num"].gt(1000).fillna(False)

    print("Calcular quartis:")
    print(f"q1: {q1:.2f}")
    print(f"q3: {q3:.2f}")
    print(f"iqr: {iqr:.2f}")
    print(f"baixo: {limite_baixo:.2f}")
    print(f"alto: {limite_alto:.2f}")
    print(f"Preços sinalizados pelo IQR: {int(df['flag_preco'].sum()):,}")
    print(f"Preços superiores a 1 000: {int(df['flag_caro'].sum()):,}")

    adicionar_secao_relatorio(
        "7. Identificação de preços estranhos",
        f"""
        <p>Foi aplicado o critério de 1,5 × IQR aos preços numéricos.</p>
        <ul>
            <li>Q1: {q1:.2f}</li>
            <li>Q3: {q3:.2f}</li>
            <li>IQR: {iqr:.2f}</li>
            <li>Limite inferior: {limite_baixo:.2f}</li>
            <li>Limite superior: {limite_alto:.2f}</li>
            <li>Preços sinalizados pelo IQR: {int(df['flag_preco'].sum()):,}</li>
            <li>Preços superiores a 1 000: {int(df['flag_caro'].sum()):,}</li>
        </ul>
        <p>As marcas identificam valores para inspeção. Não são removidos
        nem corrigidos preços nesta etapa.</p>
        """
    )

    # -----------------------------------------------------------------
    # 4.8 Anúncios parados
    # -----------------------------------------------------------------

    titulo("8. Identificação de anúncios parados")

    # A data de referência corresponde ao fim do período de recolha do
    # Inside Airbnb utilizado no projeto (19–22 setembro 2026).
    DATA_REFERENCIA_ATIVIDADE = pd.Timestamp("2026-09-22")
    LIMITE_12_MESES = DATA_REFERENCIA_ATIVIDADE - pd.DateOffset(months=12)
    ultima_review = pd.to_datetime(df["last_review"], errors="coerce")
    sem_review_12_meses = ultima_review.isna() | ultima_review.lt(LIMITE_12_MESES)
    sem_preco = pd.to_numeric(df["price_num"], errors="coerce").isna()
    disponibilidade = pd.to_numeric(df["availability_365"], errors="coerce")

    df["flag_parado_forte"] = (
        sem_preco & sem_review_12_meses & disponibilidade.eq(0)
    ).fillna(False)
    df["flag_parado_moderado"] = (
        sem_preco & sem_review_12_meses & disponibilidade.gt(0)
    ).fillna(False)
    # Compatibilidade com scripts anteriores: flag_parado representa
    # exclusivamente o indício forte, que é o único critério de exclusão.
    df["flag_parado"] = df["flag_parado_forte"]

    n_forte = int(df["flag_parado_forte"].sum())
    n_moderado = int(df["flag_parado_moderado"].sum())

    print("Regra forte: preço em falta + sem review nos últimos 12 meses + availability_365 == 0")
    print(f"Indício forte: {n_forte:,}")
    print(f"Indício moderado (availability_365 > 0): {n_moderado:,}")

    adicionar_secao_relatorio(
        "8. Identificação de anúncios parados",
        f"""
        <p><strong>Data de referência:</strong> {DATA_REFERENCIA_ATIVIDADE:%d-%m-%Y}.
        A janela de 12 meses termina em {LIMITE_12_MESES:%d-%m-%Y}.</p>
        <p><strong>Indício forte:</strong> preço em falta, sem avaliação nos últimos 12 meses
        (incluindo ausência de qualquer avaliação) e <code>availability_365 = 0</code>.</p>
        <p><strong>Indício moderado:</strong> preço em falta, sem avaliação nos últimos 12 meses
        e <code>availability_365 &gt; 0</code>.</p>
        <ul><li>Indício forte: <strong>{n_forte:,}</strong>.</li>
        <li>Indício moderado: <strong>{n_moderado:,}</strong>.</li></ul>
        <p>Apenas o indício forte será excluído da base analítica. O moderado será preservado.
        Nesta etapa não são eliminadas linhas.</p>
        """
    )

    # -----------------------------------------------------------------
    # 4.9 Hotéis — reconstrução dos 424
    # -----------------------------------------------------------------

    titulo("9. Identificação de hotéis")

    hotel_property = (
        df["property_type"]
        .fillna("")
        .astype(str)
        .str.contains("hotel", case=False, regex=False)
    )

    hotel_room = (
        df["room_type"]
        .fillna("")
        .astype(str)
        .str.contains("hotel", case=False, regex=False)
    )

    df["flag_hotel_keyword"] = hotel_property | hotel_room

    licenca_termina_al = (
        df["license"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
        .str.endswith("/AL")
    )

    df["is_hotel"] = df["flag_hotel_keyword"] & ~licenca_termina_al

    n_property = int(hotel_property.sum())
    n_room = int(hotel_room.sum())
    n_intersecao = int((hotel_property & hotel_room).sum())
    n_candidatos_hotel = int(df["flag_hotel_keyword"].sum())
    n_com_al = int((df["flag_hotel_keyword"] & licenca_termina_al).sum())
    n_marcados_hotel = int(df["is_hotel"].sum())

    print(f"property_type contém hotel: {n_property}")
    print(f"room_type contém hotel: {n_room}")
    print(f"Presentes nos dois critérios: {n_intersecao}")
    print(f"União dos critérios: {n_candidatos_hotel}")
    print(f"Candidatos com licença terminada em /AL: {n_com_al}")
    print(f"Marcados como hotel: {n_marcados_hotel}")

    adicionar_secao_relatorio(
        "9. Identificação de hotéis — reconstrução dos 424",
        f"""
        <p>A procura é feita depois do filtro do concelho de Lisboa.</p>
        <ul>
            <li><code>property_type</code> contém 'hotel': {n_property}</li>
            <li><code>room_type</code> contém 'hotel': {n_room}</li>
            <li>Interseção dos critérios: {n_intersecao}</li>
            <li>União dos critérios (OR): <strong>{n_candidatos_hotel}</strong></li>
            <li>Candidatos com licença terminada em /AL: {n_com_al}</li>
            <li>Marcados como hotel: <strong>{n_marcados_hotel}</strong></li>
        </ul>
        <p>A operação reproduz 373 + 124 − 73 = 424 candidatos.</p>
        <p>Dos 424, os que têm licença terminada em <code>/AL</code>
        ficam sem a marca <code>is_hotel</code>. Os restantes recebem
        <code>is_hotel = True</code>.</p>
        <div class="aviso">
        Esta é a regra operacional definida para o projeto. Não constitui
        confirmação jurídica individual de que cada anúncio é um hotel.
        Os anúncios não são eliminados.
        </div>
        """
    )

    # -----------------------------------------------------------------
    # 4.10 Possíveis duplicados
    # -----------------------------------------------------------------

    titulo("10. Identificação de possíveis duplicados")

    resumo_duplicados = marcar_grupos_duplicados(df)

    n_grupos = len(resumo_duplicados)
    n_anuncios_grupos = int(df["flag_grupo_duplicado"].sum())
    n_provaveis_republicacoes = int(df["flag_duplicado_provavel"].sum())
    n_grupos_incerto = int(
        resumo_duplicados["estado_duplicado"].str.startswith("incerto").sum()
    ) if not resumo_duplicados.empty else 0

    print(f"Grupos encontrados: {n_grupos}")
    print(f"Anúncios pertencentes a grupos: {n_anuncios_grupos}")
    print(f"Anúncios em provável republicação: {n_provaveis_republicacoes}")
    print(f"Grupos com classificação incerta: {n_grupos_incerto}")

    if resumo_duplicados.empty:
        tabela_estados_html = "<p>Não foram encontrados grupos.</p>"
        tabela_grupos_html = "<p>Sem grupos para apresentar.</p>"
    else:
        contagem_estados = (
            resumo_duplicados["estado_duplicado"]
            .value_counts()
            .rename_axis("estado")
            .reset_index(name="n_grupos")
        )
        tabela_estados_html = tabela_html(contagem_estados)
        tabela_grupos_html = tabela_html(resumo_duplicados)

    adicionar_secao_relatorio(
        "10. Identificação de possíveis duplicados",
        f"""
        <p>Chaves de agrupamento: mesmo <code>host_id</code>, mesmas
        coordenadas exatas (<code>latitude</code> e <code>longitude</code>),
        mesmo <code>name</code> e mesmo <code>room_type</code>.</p>
        <p>Grupos encontrados: <strong>{n_grupos}</strong>.
        Anúncios pertencentes a grupos: {n_anuncios_grupos}.</p>
        <p>Aplicaram-se por ordem as quatro regras definidas no projeto:</p>
        <ol>
            <li>Licenças diferentes: casas diferentes.</li>
            <li>Capacidades diferentes: casas diferentes.</li>
            <li>Datas de reviews em falta: classificação incerta.</li>
            <li>Períodos de reviews sobrepostos: provavelmente casas diferentes;
            sem sobreposição: provavelmente a mesma casa republicada.</li>
        </ol>
        <p>Quando um grupo tem mais de dois anúncios e os pares apresentam
        resultados mistos, o grupo é classificado como incerto.</p>
        <h3>Contagem por classificação</h3>
        {tabela_estados_html}
        <h3>Inventário dos grupos</h3>
        {tabela_grupos_html}
        <div class="aviso">
        As marcas são indicadores para revisão. Não são eliminadas linhas
        nem declarados duplicados definitivos.
        </div>
        """
    )

    # -----------------------------------------------------------------
    # 4.11 Marca preliminar de anúncio real
    # -----------------------------------------------------------------

    titulo("11. Marca preliminar de anúncio real")

    df["flag_anuncio_real"] = ~(
        df["is_hotel"]
        | df["flag_parado_forte"]
        | df["flag_duplicado_provavel"]
        | df["flag_duplicado_incerto"]
    )

    df["motivo_anuncio_real"] = "sem marcas operacionais de exclusão"

    # Registar todas as razões aplicáveis, em vez de esconder razões
    # quando um anúncio tem mais do que uma marca.
    motivos = []

    for indice, linha in df.iterrows():
        lista_motivos = []

        if linha["is_hotel"]:
            lista_motivos.append("hotel")
        if linha["flag_parado"]:
            lista_motivos.append("parado")
        if linha["flag_duplicado_provavel"]:
            lista_motivos.append("provavel_republicacao")
        if linha["flag_duplicado_incerto"]:
            lista_motivos.append("duplicado_incerto")

        motivos.append(
            "; ".join(lista_motivos)
            if lista_motivos
            else "sem marcas operacionais de exclusão"
        )

    df["motivo_anuncio_real"] = motivos

    n_candidatos_reais = int(df["flag_anuncio_real"].sum())
    n_nao_candidatos = int((~df["flag_anuncio_real"]).sum())

    print(f"Marcados como candidatos a anúncio real: {n_candidatos_reais:,}")
    print(f"Com pelo menos uma marca de exclusão operacional: {n_nao_candidatos:,}")

    adicionar_secao_relatorio(
        "11. Marca preliminar de anúncio real",
        f"""
        <p>Foi criada a coluna booleana <code>flag_anuncio_real</code>.
        É True quando o anúncio não apresenta nenhuma das marcas
        operacionais seguintes: hotel, parado, provável republicação
        ou grupo de duplicados incerto.</p>
        <p>True: <strong>{n_candidatos_reais:,}</strong>.
        False: <strong>{n_nao_candidatos:,}</strong>.</p>
        <p>A coluna <code>motivo_anuncio_real</code> conserva todas as
        razões aplicáveis, separadas por ponto e vírgula.</p>
        <div class="aviso">
        Esta marca é preliminar e deve ser validada por amostragem.
        Não elimina automaticamente qualquer anúncio e não equivale
        a uma conclusão sobre a legalidade do alojamento.
        </div>
        """
    )

    # -----------------------------------------------------------------
    # 4.12 Verificação final e exportação
    # -----------------------------------------------------------------

    titulo("12. Verificação final e exportação")

    # Confirmar que todas as colunas originais selecionadas continuam presentes.
    colunas_originais_preservadas = all(
        coluna in df.columns for coluna in colunas_projeto
    )

    if not colunas_originais_preservadas:
        raise RuntimeError(
            "Uma ou mais colunas originais selecionadas foram alteradas/removidas."
        )

    n_ids_duplicados = int(df["id"].duplicated().sum())

    print(f"Linhas finais: {len(df):,}")
    print(f"Colunas originais: {len(colunas_projeto)}")
    print(f"Colunas finais: {len(df.columns)}")
    print(f"IDs duplicados: {n_ids_duplicados}")
    print("Colunas originais preservadas:", colunas_originais_preservadas)

    # Exportar datas como texto, sem alterar os valores originais.
    df.to_csv(
        FICHEIRO_SAIDA,
        index=False,
        encoding="utf-8-sig"
    )

    inventario_final = pd.DataFrame({
        "coluna": df.columns,
        "tipo_em_memoria": [str(df[c].dtype) for c in df.columns],
        "valores_preenchidos": [int(df[c].notna().sum()) for c in df.columns],
        "valores_em_falta": [int(df[c].isna().sum()) for c in df.columns],
        "origem": [
            "original Airbnb" if c in colunas_projeto else "variável criada"
            for c in df.columns
        ]
    })

    adicionar_secao_relatorio(
        "12. Verificação final e exportação",
        f"""
        <div class="ok">
        Ficheiro criado: <strong>{html.escape(FICHEIRO_SAIDA.name)}</strong>.
        Linhas: {len(df):,}. Colunas: {len(df.columns)}.
        </div>
        <p>IDs duplicados: {n_ids_duplicados}.</p>
        <p>Colunas originais selecionadas preservadas:
        {colunas_originais_preservadas}.</p>
        <p>Nenhuma linha foi eliminada pelas marcas de hotel, preço,
        anúncio parado ou duplicados.</p>
        <h3>Inventário completo das colunas exportadas</h3>
        {tabela_html(inventario_final)}
        <h3>Amostra do ficheiro final</h3>
        {tabela_html(df.head(10))}
        """
    )

    finalizar_relatorio()

    print()
    print("===PROCESSO CONCLUÍDO===")
    print(f"CSV: {FICHEIRO_SAIDA}")
    print(f"Relatório HTML: {FICHEIRO_RELATORIO}")
    print(f"Perfil Airbnb: {PASTA / 'airbnb_column_profile.csv'}")
    print(f"Perfil RNAL: {PASTA / 'rnal_column_profile.csv'}")


if __name__ == "__main__":
    try:
        main()
    except Exception as erro:
        print()
        print("===ERRO NO PIPELINE===")
        print(f"{type(erro).__name__}: {erro}")
        sys.exit(1)
