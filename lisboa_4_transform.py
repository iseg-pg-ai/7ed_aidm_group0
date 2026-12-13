# -*- coding: utf-8 -*-
"""
lisboa_4_transform.py

ETAPA 4 — TRANSFORMAÇÃO E PREPARAÇÃO ANALÍTICA
Projeto: Airbnb Lisboa vs. Registo Nacional de Alojamento Local (RNAL)

Entrada:
    3_join.csv

Saídas:
    4_ready.csv
    pipeline_report.html (secção da etapa 4 acrescentada/atualizada)

Princípios:
- Preserva todas as linhas e colunas recebidas de 3_join.csv.
- Não altera colunas originais nem variáveis criadas nas etapas anteriores.
- Não elimina nem imputa valores em falta.
- Não repete o join Airbnb–RNAL.
- Cria variáveis derivadas com nomes novos e regras documentadas.
- Mantém as variáveis categóricas em formato legível.
- Não aplica encoding ou scaling global: estes passos devem ser ajustados
  apenas nos dados de treino, dentro da validação cruzada, para evitar leakage.
"""

from pathlib import Path
from datetime import datetime
import html
import os
import sys

import pandas as pd


# =====================================================================
# 1. CONFIGURAÇÃO
# =====================================================================

PASTA = Path(
    os.environ.get(
        "AIRBNB_PROJECT_DIR",
        r"C:\Users\tamar\OneDrive\Ambiente de Trabalho\Documentos\Pós Graduação AI e Machine Learning\2. AI Data Modeling\Airbnb_Lisboa_relatorio_e_apresentacao\scripts"
    )
)

FICHEIRO_ENTRADA = PASTA / "3_join.csv"
FICHEIRO_SAIDA = PASTA / "4_ready.csv"  # universo analítico filtrado
FICHEIRO_BASE_COMPLETA = PASTA / "4_ready_full.csv"  # todos os anúncios
FICHEIRO_EXCLUIDOS = PASTA / "4_excluded_records.csv"
FICHEIRO_RELATORIO = PASTA / "pipeline_report.html"

MARCADOR_INICIO = "<!-- BEGIN ETAPA 4 TRANSFORM -->"
MARCADOR_FIM = "<!-- END ETAPA 4 TRANSFORM -->"


# =====================================================================
# 2. FUNÇÕES AUXILIARES
# =====================================================================

def titulo(texto):
    """Imprime uma linha em branco e o título de secção."""
    print()
    print(f"==={texto}===")
    print()


def ler_csv(caminho):
    if not caminho.exists():
        raise FileNotFoundError(
            f"Não foi encontrado o ficheiro:\n{caminho}\n\n"
            "Confirma o nome do ficheiro e a pasta AIRBNB_PROJECT_DIR."
        )

    # Preservar identificadores e códigos como texto.
    return pd.read_csv(
        caminho,
        encoding="utf-8-sig",
        low_memory=False,
        dtype={
            "id": "string",
            "license": "string",
            "license_key_normalized": "string",
            "rnal_NrRNAL": "string",
            "rnal_NrRNAL_key_normalized": "string",
        },
    )


def tabela_html(dataframe):
    if dataframe.empty:
        return "<p><em>Sem registos para apresentar.</em></p>"
    return dataframe.to_html(
        index=False, border=0, classes="dados", escape=True, na_rep="—"
    )


def adicionar_secao_relatorio(titulo_secao, conteudo_html):
    if not FICHEIRO_RELATORIO.exists():
        raise FileNotFoundError(
            f"Não foi encontrado {FICHEIRO_RELATORIO.name}. "
            "Coloca na pasta do projeto a versão mais recente do relatório "
            "das etapas anteriores."
        )

    texto = FICHEIRO_RELATORIO.read_text(encoding="utf-8")
    marcador_body = "</body>"
    if marcador_body not in texto:
        raise ValueError(
            "O relatório HTML não contém </body>. "
            "O relatório não foi alterado."
        )

    secao = (
        f"\n{MARCADOR_INICIO}\n"
        f"<section><h2>{html.escape(titulo_secao)}</h2>"
        f"{conteudo_html}</section>\n"
        f"{MARCADOR_FIM}\n"
    )

    tem_inicio = MARCADOR_INICIO in texto
    tem_fim = MARCADOR_FIM in texto
    if tem_inicio != tem_fim:
        raise ValueError(
            "O relatório contém apenas um dos marcadores da etapa 4. "
            "Não foi alterado para evitar danificar o histórico."
        )

    if tem_inicio:
        inicio = texto.index(MARCADOR_INICIO)
        fim = texto.index(MARCADOR_FIM) + len(MARCADOR_FIM)
        texto = texto[:inicio] + secao + texto[fim:]
    else:
        texto = texto.replace(marcador_body, secao + marcador_body, 1)

    FICHEIRO_RELATORIO.write_text(texto, encoding="utf-8")


def converter_numero(serie):
    """Converte uma série para numérico sem modificar a coluna original."""
    return pd.to_numeric(serie, errors="coerce")


def converter_data_utc(serie):
    """Converte datas para UTC; valores inválidos passam a NaT na variável derivada."""
    return pd.to_datetime(serie, errors="coerce", utc=True)


def classificar_dimensao_anfitriao(valor):
    """
    Bandas descritivas baseadas no número de anúncios do anfitrião
    no conjunto Airbnb analisado (calculated_host_listings_count).
    """
    if pd.isna(valor):
        return "sem informação"
    valor = int(valor)
    if valor == 1:
        return "1 anúncio"
    if 2 <= valor <= 5:
        return "2–5 anúncios"
    if 6 <= valor <= 20:
        return "6–20 anúncios"
    return ">20 anúncios"


def classificar_capacidade(diferenca):
    if pd.isna(diferenca):
        return "não comparável"
    if diferenca > 0:
        return "Airbnb superior ao RNAL"
    if diferenca < 0:
        return "Airbnb inferior ao RNAL"
    return "capacidades iguais"


def classificar_ordem_temporal(diferenca_dias):
    if pd.isna(diferenca_dias):
        return "não comparável"
    if diferenca_dias > 0:
        return "primeira_review_posterior_ao_registo"
    if diferenca_dias < 0:
        return "primeira_review_anterior_ao_registo"
    return "mesma_data"


# =====================================================================
# 3. EXECUÇÃO
# =====================================================================

def main():
    titulo("1. Leitura do resultado da etapa 3")

    dados = ler_csv(FICHEIRO_ENTRADA)
    n_entrada = len(dados)
    colunas_entrada = dados.columns.tolist()

    obrigatorias = [
        "id", "host_id", "host_listings_count",
        "calculated_host_listings_count",
        "neighbourhood_cleansed", "property_type", "room_type",
        "accommodates", "bedrooms", "price", "price_num",
        "first_review", "join_estado", "rnal_NrUtentes",
        "rnal_DataRegisto",
    ]
    em_falta = [c for c in obrigatorias if c not in dados.columns]
    if em_falta:
        raise KeyError(
            "O ficheiro 3_join.csv não contém as colunas obrigatórias: "
            + ", ".join(em_falta)
        )

    if dados["id"].isna().any():
        raise ValueError("Existem IDs Airbnb vazios em 3_join.csv.")
    if dados["id"].duplicated().any():
        raise ValueError("Existem IDs Airbnb duplicados em 3_join.csv.")

    ids_entrada = dados["id"].copy()
    print(f"Ficheiro de entrada: {FICHEIRO_ENTRADA.name}")
    print(f"Registos: {n_entrada:,}")
    print(f"Colunas: {len(colunas_entrada)}")

    # Não permitir que uma execução sobrescreva silenciosamente colunas.
    novas_colunas = [
        "tipo_unidade_analise",
        "host_listing_band",
        "host_multi_listing",
        "rnal_capacity_numeric",
        "capacity_difference_airbnb_minus_rnal",
        "capacity_difference_percent",
        "capacity_comparison",
        "capacity_comparable",
        "rnal_registration_date_parsed",
        "airbnb_first_review_date_parsed",
        "days_first_review_minus_rnal_registration",
        "temporal_comparison",
        "rnal_registration_year",
        "airbnb_first_review_year",
        "rnal_registration_date_parse_failed",
        "airbnb_first_review_date_parse_failed",
        "rnal_registration_date_pre_dl_39_2008",
        "temporal_comparable",
        "flag_sem_review_12_meses", "activity_status",
        "flag_hostel_keyword", "flag_hotel_hostel",
        "flag_incluido_universo_analitico", "motivo_exclusao_analitica",
    ]
    colisao = [c for c in novas_colunas if c in dados.columns]
    if colisao:
        raise ValueError(
            "O ficheiro de entrada já contém nomes reservados para variáveis "
            "da etapa 4: " + ", ".join(colisao)
        )

    # -----------------------------------------------------------------
    # 2. Tipologia e dimensão do anfitrião
    # -----------------------------------------------------------------
    titulo("2. Tipologia de alojamento e dimensão do anfitrião")

    # room_type é mantida; esta variável facilita a leitura nos quadros analíticos.
    mapa_room_type = {
        "Entire home/apt": "Alojamento inteiro",
        "Private room": "Quarto privado",
        "Shared room": "Quarto partilhado",
        "Hotel room": "Quarto de hotel",
    }
    dados["tipo_unidade_analise"] = (
        dados["room_type"].map(mapa_room_type).fillna("Outra tipologia")
    )

    # calculated_host_listings_count representa a carteira observada
    # no conjunto Airbnb analisado; host_listings_count permanece preservada.
    host_count = converter_numero(dados["calculated_host_listings_count"])
    dados["host_listing_band"] = host_count.map(
        classificar_dimensao_anfitriao
    )
    dados["host_multi_listing"] = host_count.gt(1).astype("boolean")

    resumo_tipologia = (
        dados["tipo_unidade_analise"].value_counts(dropna=False)
        .rename_axis("Tipologia").reset_index(name="Anúncios")
    )
    resumo_anfitriao = (
        dados["host_listing_band"].value_counts(dropna=False)
        .rename_axis("Dimensão da carteira").reset_index(name="Anúncios")
    )

    # -----------------------------------------------------------------
    # 3. Capacidade Airbnb vs RNAL
    # -----------------------------------------------------------------
    titulo("3. Comparação da capacidade Airbnb–RNAL")

    capacidade_airbnb = converter_numero(dados["accommodates"])
    capacidade_rnal = converter_numero(dados["rnal_NrUtentes"])

    # Comparação só é válida quando existe correspondência RNAL e ambas
    # as capacidades são observadas e positivas.
    mascara_join = dados["join_estado"].eq("no registo")
    mascara_capacidade = (
        mascara_join
        & capacidade_airbnb.notna()
        & capacidade_rnal.notna()
        & capacidade_rnal.gt(0)
    )

    dados["rnal_capacity_numeric"] = capacidade_rnal
    dados["capacity_difference_airbnb_minus_rnal"] = pd.Series(
        pd.NA, index=dados.index, dtype="Float64"
    )
    dados["capacity_difference_percent"] = pd.Series(
        pd.NA, index=dados.index, dtype="Float64"
    )

    diferenca = capacidade_airbnb.loc[mascara_capacidade] - capacidade_rnal.loc[mascara_capacidade]
    dados.loc[mascara_capacidade, "capacity_difference_airbnb_minus_rnal"] = diferenca
    dados.loc[mascara_capacidade, "capacity_difference_percent"] = (
        diferenca / capacidade_rnal.loc[mascara_capacidade] * 100
    )

    dados["capacity_comparison"] = dados[
        "capacity_difference_airbnb_minus_rnal"
    ].map(classificar_capacidade)
    dados["capacity_comparable"] = mascara_capacidade.astype("boolean")

    resumo_capacidade = (
        dados.loc[mascara_capacidade, "capacity_comparison"]
        .value_counts()
        .rename_axis("Comparação").reset_index(name="Anúncios")
    )

    # -----------------------------------------------------------------
    # 4. Comparação temporal RNAL vs primeira review Airbnb
    # -----------------------------------------------------------------
    titulo("4. Comparação temporal: registo RNAL e primeira review")

    data_registo = converter_data_utc(dados["rnal_DataRegisto"])
    data_primeira_review = converter_data_utc(dados["first_review"])

    # A comparação temporal é limitada aos anúncios com correspondência RNAL.
    mascara_temporal = (
        mascara_join
        & data_registo.notna()
        & data_primeira_review.notna()
    )

    dados["rnal_registration_date_parsed"] = data_registo.dt.strftime("%Y-%m-%d")
    dados["airbnb_first_review_date_parsed"] = data_primeira_review.dt.strftime("%Y-%m-%d")

    dados["days_first_review_minus_rnal_registration"] = pd.Series(
        pd.NA, index=dados.index, dtype="Int64"
    )
    dias = (
        data_primeira_review.loc[mascara_temporal].dt.normalize()
        - data_registo.loc[mascara_temporal].dt.normalize()
    ).dt.days
    dados.loc[mascara_temporal, "days_first_review_minus_rnal_registration"] = dias

    dados["temporal_comparison"] = dados[
        "days_first_review_minus_rnal_registration"
    ].map(classificar_ordem_temporal)
    dados["temporal_comparable"] = mascara_temporal.astype("boolean")

    # Falha de parsing distingue texto preenchido que não foi interpretado
    # de ausência original; os campos de origem não são alterados.
    dados["rnal_registration_date_parse_failed"] = (
        dados["rnal_DataRegisto"].notna() & data_registo.isna()
    ).astype("boolean")
    dados["airbnb_first_review_date_parse_failed"] = (
        dados["first_review"].notna() & data_primeira_review.isna()
    ).astype("boolean")

    dados["rnal_registration_year"] = data_registo.dt.year.astype("Int64")
    dados["airbnb_first_review_year"] = data_primeira_review.dt.year.astype("Int64")

    # Flag de revisão: o regime legal de alojamento local foi consagrado
    # no Decreto-Lei n.º 39/2008, publicado em 07-03-2008.
    # Datas anteriores são sinalizadas, nunca eliminadas nem corrigidas.
    limite_regime_al = pd.Timestamp("2008-03-07", tz="UTC")
    dados["rnal_registration_date_pre_dl_39_2008"] = (
        data_registo.notna() & data_registo.lt(limite_regime_al)
    ).astype("boolean")

    resumo_temporal = (
        dados.loc[mascara_temporal, "temporal_comparison"]
        .value_counts()
        .rename_axis("Ordem temporal").reset_index(name="Anúncios")
    )

    # -----------------------------------------------------------------
    # 5. Atividade e seleção do universo analítico
    # -----------------------------------------------------------------
    titulo("5. Atividade e seleção do universo analítico")

    # Data de referência fixa, correspondente ao fim da recolha do dataset.
    data_referencia = pd.Timestamp("2026-09-22")
    limite_12_meses = data_referencia - pd.DateOffset(months=12)
    ultima_review = pd.to_datetime(dados["last_review"], errors="coerce")
    sem_review_12_meses = ultima_review.isna() | ultima_review.lt(limite_12_meses)
    sem_preco = converter_numero(dados["price_num"]).isna()
    disponibilidade = converter_numero(dados["availability_365"])

    dados["flag_sem_review_12_meses"] = sem_review_12_meses.astype("boolean")
    dados["flag_parado_forte"] = (
        sem_preco & sem_review_12_meses & disponibilidade.eq(0)
    ).astype("boolean")
    dados["flag_parado_moderado"] = (
        sem_preco & sem_review_12_meses & disponibilidade.gt(0)
    ).astype("boolean")
    dados["activity_status"] = "ativo_sem_indicio_forte"
    dados.loc[dados["flag_parado_moderado"].fillna(False), "activity_status"] = "indicio_moderado"
    dados.loc[dados["flag_parado_forte"].fillna(False), "activity_status"] = "indicio_forte_parado"

    # Hotelaria/hostelaria: exclusão operacional por texto nas duas variáveis
    # de tipologia. Não se usa a licença para manter anúncios com tipologia hotel.
    property_txt = dados["property_type"].astype("string").fillna("")
    room_txt = dados["room_type"].astype("string").fillna("")
    dados["flag_hotel_keyword"] = (
        property_txt.str.contains("hotel", case=False, regex=False)
        | room_txt.str.contains("hotel", case=False, regex=False)
    ).astype("boolean")
    dados["flag_hostel_keyword"] = (
        property_txt.str.contains("hostel", case=False, regex=False)
        | room_txt.str.contains("hostel", case=False, regex=False)
    ).astype("boolean")
    dados["flag_hotel_hostel"] = (
        dados["flag_hotel_keyword"].fillna(False)
        | dados["flag_hostel_keyword"].fillna(False)
    ).astype("boolean")

    dados["motivo_exclusao_analitica"] = ""
    dados.loc[dados["flag_parado_forte"].fillna(False), "motivo_exclusao_analitica"] = "indicio_forte_inatividade"
    dados.loc[dados["flag_hotel_hostel"].fillna(False), "motivo_exclusao_analitica"] = (
        dados.loc[dados["flag_hotel_hostel"].fillna(False), "motivo_exclusao_analitica"]
        .map(lambda x: (x + "; " if x else "") + "hotel_ou_hostel")
    )
    dados["flag_incluido_universo_analitico"] = (
        ~dados["flag_parado_forte"].fillna(False)
        & ~dados["flag_hotel_hostel"].fillna(False)
    ).astype("boolean")

    base_analitica = dados.loc[dados["flag_incluido_universo_analitico"].fillna(False)].copy()
    excluidos = dados.loc[~dados["flag_incluido_universo_analitico"].fillna(False)].copy()
    n_forte = int(dados["flag_parado_forte"].sum())
    n_moderado = int(dados["flag_parado_moderado"].sum())
    n_hotel = int(dados["flag_hotel_keyword"].sum())
    n_hostel = int(dados["flag_hostel_keyword"].sum())
    n_hotel_hostel = int(dados["flag_hotel_hostel"].sum())
    n_overlap = int((dados["flag_parado_forte"].fillna(False) & dados["flag_hotel_hostel"].fillna(False)).sum())
    n_moderado_hotel = int((dados["flag_parado_moderado"].fillna(False) & dados["flag_hotel_hostel"].fillna(False)).sum())
    n_ativos = len(base_analitica)

    if n_forte != 822 or n_moderado != 178:
        raise AssertionError(
            f"Os critérios de atividade não reproduziram os valores validados: "
            f"forte={n_forte}, moderado={n_moderado}. Verificar data de referência e dados."
        )

    # Guardar sempre a versão completa, com flags, antes de aplicar exclusões.
    dados.to_csv(FICHEIRO_BASE_COMPLETA, index=False, encoding="utf-8-sig")
    base_analitica.to_csv(FICHEIRO_SAIDA, index=False, encoding="utf-8-sig")
    excluidos.to_csv(FICHEIRO_EXCLUIDOS, index=False, encoding="utf-8-sig")

    resumo_selecao = pd.DataFrame([
        {"Indicador": "Anúncios à entrada da etapa 4", "Anúncios": n_entrada},
        {"Indicador": "Indício forte de inatividade", "Anúncios": n_forte},
        {"Indicador": "Indício moderado de inatividade (mantido)", "Anúncios": n_moderado},
        {"Indicador": "Hotelaria (property_type ou room_type)", "Anúncios": n_hotel},
        {"Indicador": "Hostelaria (property_type ou room_type)", "Anúncios": n_hostel},
        {"Indicador": "Hotel ou hostel (união sem duplicação)", "Anúncios": n_hotel_hostel},
        {"Indicador": "Indício forte e hotel/hostel (sobreposição)", "Anúncios": n_overlap},
        {"Indicador": "Indício moderado e hotel/hostel (sobreposição)", "Anúncios": n_moderado_hotel},
        {"Indicador": "Total excluído (união dos critérios)", "Anúncios": len(excluidos)},
        {"Indicador": "Universo analítico final", "Anúncios": n_ativos},
    ])

    # -----------------------------------------------------------------
    # 5. Integridade e saída
    # -----------------------------------------------------------------
    titulo("5. Verificação da integridade")

    novas_colunas_criadas = [c for c in dados.columns if c not in colunas_entrada]
    if len(dados) != n_entrada:
        raise AssertionError("A etapa 4 alterou o número de linhas.")
    if not dados["id"].reset_index(drop=True).equals(ids_entrada.reset_index(drop=True)):
        raise AssertionError("A etapa 4 alterou a ordem ou os valores dos IDs.")
    if dados["id"].duplicated().any():
        raise AssertionError("A etapa 4 introduziu IDs duplicados.")
    if not all(c in dados.columns for c in colunas_entrada):
        raise AssertionError("Uma ou mais colunas de entrada foram removidas.")

    # Confirmar que as colunas originais não foram alteradas.
    # A comparação é feita sobre os valores lidos na entrada.
    entrada_original = ler_csv(FICHEIRO_ENTRADA)
    for coluna in colunas_entrada:
        a = entrada_original[coluna].astype("string").fillna("<NA>")
        b = dados[coluna].astype("string").fillna("<NA>")
        if not a.equals(b):
            raise AssertionError(
                f"A coluna original '{coluna}' foi alterada durante a etapa 4."
            )

    if len(base_analitica) + len(excluidos) != n_entrada:
        raise AssertionError("A seleção analítica não preservou a partição dos registos.")
    if base_analitica["id"].duplicated().any() or excluidos["id"].duplicated().any():
        raise AssertionError("Foram encontrados IDs duplicados nas saídas da etapa 4.")

    print(f"Linhas à entrada: {n_entrada:,}")
    print(f"Linhas na base completa: {len(dados):,}")
    print(f"Linhas na base analítica: {len(base_analitica):,}")
    print(f"Linhas excluídas: {len(excluidos):,}")
    print(f"Colunas à entrada: {len(colunas_entrada)}")
    print(f"Colunas à saída: {len(dados.columns)}")
    print(f"Novas colunas: {len(novas_colunas_criadas)}")
    print("IDs duplicados: 0")
    print("Colunas originais preservadas: sim")
    print(f"Capacidades comparáveis: {int(mascara_capacidade.sum()):,}")
    print(f"Comparações temporais válidas: {int(mascara_temporal.sum()):,}")
    print(f"Ficheiro criado: {FICHEIRO_SAIDA}")

    # -----------------------------------------------------------------
    # 6. Relatório auditável
    # -----------------------------------------------------------------
    titulo("6. Atualização do relatório do pipeline")

    resumo_integridade = pd.DataFrame([
        {"Indicador": "Registos à entrada", "Valor": f"{n_entrada:,}"},
        {"Indicador": "Registos na base completa", "Valor": f"{len(dados):,}"},
        {"Indicador": "Registos na base analítica", "Valor": f"{len(base_analitica):,}"},
        {"Indicador": "Registos excluídos", "Valor": f"{len(excluidos):,}"},
        {"Indicador": "Colunas à entrada", "Valor": len(colunas_entrada)},
        {"Indicador": "Colunas à saída", "Valor": len(dados.columns)},
        {"Indicador": "Novas variáveis", "Valor": len(novas_colunas_criadas)},
        {"Indicador": "Capacidades comparáveis", "Valor": f"{int(mascara_capacidade.sum()):,}"},
        {"Indicador": "Comparações temporais válidas", "Valor": f"{int(mascara_temporal.sum()):,}"},
        {"Indicador": "Linhas removidas da base completa", "Valor": 0},
        {"Indicador": "Valores imputados", "Valor": 0},
    ])

    tabela_novas_colunas = pd.DataFrame([
        ("tipo_unidade_analise", "Agrupamento legível de room_type."),
        ("host_listing_band", "Bandas de calculated_host_listings_count: 1; 2–5; 6–20; >20 anúncios."),
        ("host_multi_listing", "True quando calculated_host_listings_count > 1."),
        ("rnal_capacity_numeric", "Versão numérica auxiliar de rnal_NrUtentes."),
        ("capacity_difference_airbnb_minus_rnal", "accommodates menos rnal_NrUtentes; apenas em correspondências com ambas as capacidades válidas."),
        ("capacity_difference_percent", "Diferença relativa à capacidade RNAL, em percentagem."),
        ("capacity_comparison", "Classifica capacidade Airbnb superior, inferior ou igual à RNAL."),
        ("capacity_comparable", "Indica se as duas capacidades podem ser comparadas."),
        ("rnal_registration_date_parsed", "DataRegisto convertida para YYYY-MM-DD; original preservada."),
        ("airbnb_first_review_date_parsed", "first_review convertida para YYYY-MM-DD; original preservada."),
        ("days_first_review_minus_rnal_registration", "Dias entre DataRegisto e first_review; positivo significa review posterior."),
        ("temporal_comparison", "Classifica a ordem temporal entre registo RNAL e primeira review."),
        ("rnal_registration_year", "Ano extraído de DataRegisto."),
        ("airbnb_first_review_year", "Ano extraído de first_review."),
        ("rnal_registration_date_parse_failed", "Texto de DataRegisto preenchido mas não interpretável como data."),
        ("airbnb_first_review_date_parse_failed", "Texto de first_review preenchido mas não interpretável como data."),
        ("rnal_registration_date_pre_dl_39_2008", "Sinaliza datas RNAL anteriores a 07-03-2008 para revisão; não elimina nem invalida automaticamente o registo."),
        ("temporal_comparable", "Indica se existe correspondência RNAL e ambas as datas são válidas."),
        ("flag_sem_review_12_meses", "True quando last_review está em falta ou é anterior a 22-09-2025; referência 22-09-2026."),
        ("flag_parado_forte", "Preço em falta + sem review nos últimos 12 meses + availability_365 igual a zero; excluído do universo analítico."),
        ("flag_parado_moderado", "Preço em falta + sem review nos últimos 12 meses + availability_365 superior a zero; preservado."),
        ("activity_status", "Classificação operacional em indício forte, indício moderado ou sem indício forte."),
        ("flag_hostel_keyword", "property_type ou room_type contém hostel."),
        ("flag_hotel_hostel", "União das flags de hotel e hostel; critério de exclusão do universo analítico."),
        ("flag_incluido_universo_analitico", "True quando não apresenta indício forte de inatividade nem classificação textual de hotel/hostel."),
        ("motivo_exclusao_analitica", "Motivos explícitos de exclusão; registos excluídos também são guardados em 4_excluded_records.csv."),
    ], columns=["Nova variável", "Definição"])

    conteudo = f"""
    <p><strong>Data de execução:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

    <h3>Objetivo</h3>
    <p>Preparar o resultado de <code>3_join.csv</code> para análise descritiva e
    comparativa. A etapa acrescenta variáveis derivadas para tipologia,
    dimensão dos anfitriões, capacidade Airbnb–RNAL e comparação temporal.
    Não repete o cruzamento com o RNAL.</p>

    <h3>Regras de preservação e seleção do universo</h3>
    <ul>
      <li>As {n_entrada:,} linhas e todas as colunas de entrada são preservadas em <code>4_ready_full.csv</code>.</li>
      <li>A base analítica <code>4_ready.csv</code> contém apenas anúncios sem indício forte de inatividade e sem classificação textual de hotel/hostel.</li>
      <li>Os registos excluídos são guardados em <code>4_excluded_records.csv</code>, com motivo explícito.</li>
      <li>Os 178 casos de indício moderado não são excluídos por inatividade; 3 são excluídos separadamente pelo critério hotel/hostel e 175 permanecem na base analítica.</li>
      <li>Todas as {len(colunas_entrada)} colunas de entrada são preservadas e verificadas valor a valor na base completa.</li>
      <li>Não são imputados valores em falta.</li>
      <li>As colunas originais <code>price</code>, <code>first_review</code>,
      <code>rnal_DataRegisto</code>, <code>accommodates</code> e
      <code>rnal_NrUtentes</code> não são alteradas.</li>
    </ul>

    <h3>Atividade dos anúncios e critérios de exclusão</h3>
    <p>Data de referência: <strong>22-09-2026</strong>, correspondente ao fim do período de recolha do Inside Airbnb (19–22-09-2026). Considera-se sem avaliação recente quando <code>last_review</code> está em falta ou é anterior a 22-09-2025.</p>
    <p><strong>Indício forte de inatividade:</strong> <code>price_num</code> em falta, ausência de avaliações nos últimos 12 meses e <code>availability_365 = 0</code>. São excluídos {n_forte:,} anúncios.</p>
    <p><strong>Indício moderado:</strong> as mesmas duas primeiras condições, mas <code>availability_365 &gt; 0</code>. Os {n_moderado:,} anúncios não são excluídos por inatividade. Destes, {n_moderado_hotel:,} são excluídos separadamente por corresponderem a hotel/hostel; os restantes {n_moderado - n_moderado_hotel:,} permanecem no universo analítico.</p>
    <p><strong>Hotelaria/hostelaria:</strong> exclusão quando <code>property_type</code> ou <code>room_type</code> contém os termos <em>hotel</em> ou <em>hostel</em>, independentemente da licença. A classificação é operacional e baseada nos campos de tipologia.</p>
    {tabela_html(resumo_selecao)}
    <p>Os critérios podem sobrepor-se; a contagem final de exclusões usa a união dos critérios, sem contar duas vezes os anúncios que cumprem mais do que um.</p>

    <h3>Tipologia e anfitriões</h3>
    <p><code>tipo_unidade_analise</code> agrupa as quatro categorias de
    <code>room_type</code> sem substituir a variável original.
    <code>host_listing_band</code> usa
    <code>calculated_host_listings_count</code>, que representa a dimensão
    da carteira observada no conjunto Airbnb analisado. As bandas são:
    1; 2–5; 6–20; e mais de 20 anúncios. Os limiares permitem distinguir
    anfitriões com um único anúncio, pequenas carteiras, carteiras intermédias
    e carteiras de maior dimensão. A variável original
    <code>host_listings_count</code> permanece disponível como indicador complementar.</p>
    {tabela_html(resumo_tipologia)}
    {tabela_html(resumo_anfitriao)}

    <h3>Comparação de capacidade Airbnb–RNAL</h3>
    <p>A diferença é calculada como <code>accommodates - rnal_NrUtentes</code>.
    Valores positivos significam capacidade anunciada superior à capacidade
    registada; valores negativos significam capacidade anunciada inferior.
    A comparação só é efetuada para anúncios classificados como
    <code>no registo</code>, com ambas as capacidades preenchidas e capacidade
    RNAL superior a zero. Os restantes casos ficam não comparáveis, sem imputação.</p>
    <p><strong>Registos comparáveis:</strong> {int(mascara_capacidade.sum()):,}.</p>
    {tabela_html(resumo_capacidade)}

    <h3>Comparação temporal</h3>
    <p>A diferença é calculada como
    <code>first_review - DataRegisto</code>, em dias. Valores positivos indicam
    que a primeira review disponível é posterior à data de registo; valores
    negativos indicam que a review é anterior à data de registo.
    A comparação é limitada a anúncios com correspondência RNAL e ambas as
    datas interpretáveis. A ausência de <code>first_review</code> não é
    imputada nem interpretada como ausência de atividade.</p>
    <div class="aviso">
      <strong>Limitação interpretativa:</strong> <code>first_review</code>
      representa a primeira avaliação disponível no dataset Airbnb, não a data
      de publicação do anúncio nem a data da primeira estadia. Esta comparação
      é evidência temporal indicativa; não demonstra, isoladamente, quando o
      alojamento começou a operar ou a existência de irregularidade.
    </div>
    <p><strong>Comparações temporais válidas:</strong> {int(mascara_temporal.sum()):,}.</p>
    {tabela_html(resumo_temporal)}
    <p>Foi criada a variável <code>rnal_registration_date_pre_dl_39_2008</code>
    para sinalizar datas anteriores a 07-03-2008, data de publicação do
    Decreto-Lei n.º 39/2008. A flag é apenas um alerta para revisão da qualidade
    e do enquadramento histórico do registo; não elimina registos nem conclui
    que a data está errada.</p>

    <h3>Preço, valores em falta e unidades</h3>
    <p>A coluna original <code>price</code> e a variável auxiliar
    <code>price_num</code> provenientes das etapas anteriores são preservadas.
    Não é feita imputação, remoção de outliers ou conversão de moeda nesta etapa.
    A unidade monetária não é assumida: a representação original contém o símbolo
    <code>$</code>, cuja moeda não foi confirmada.</p>

    <h3>Encoding e scaling</h3>
    <p>As variáveis categóricas permanecem em formato legível e as variáveis
    numéricas mantêm as escalas originais. Não se aplica one-hot encoding,
    label encoding ou scaling global neste ficheiro. Para modelos preditivos,
    a codificação e a escala devem ser ajustadas apenas nos dados de treino,
    dentro de cada fold da validação cruzada, evitando data leakage. Esta decisão
    mantém <code>4_ready.csv</code> adequado à análise descritiva e comparativa.</p>

    <h3>Novas variáveis</h3>
    {tabela_html(tabela_novas_colunas)}

    <h3>Verificação da integridade</h3>
    {tabela_html(resumo_integridade)}
    <h3>Ficheiros produzidos</h3>
    <ul><li><code>{html.escape(FICHEIRO_BASE_COMPLETA.name)}</code>: 17 153 registos, com todas as flags e variáveis derivadas.</li>
    <li><code>{html.escape(FICHEIRO_SAIDA.name)}</code>: universo analítico filtrado ({len(base_analitica):,} anúncios).</li>
    <li><code>{html.escape(FICHEIRO_EXCLUIDOS.name)}</code>: registos excluídos e respetivos motivos ({len(excluidos):,}).</li></ul>
    """

    adicionar_secao_relatorio("04 — Transformação e preparação analítica", conteudo)

    titulo("7. Etapa 4 concluída")
    print("4_ready.csv contém o universo analítico filtrado; 4_ready_full.csv preserva a base completa.")


if __name__ == "__main__":
    try:
        main()
    except Exception as erro:
        print("\nERRO NA ETAPA 4 — TRANSFORM")
        print(str(erro))
        sys.exit(1)
