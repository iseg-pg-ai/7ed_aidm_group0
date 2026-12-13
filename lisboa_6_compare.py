# -*- coding: utf-8 -*-
"""
lisboa_6_compare.py

ETAPA 6 — ANÁLISE COMPARATIVA
Projeto: Airbnb Lisboa vs. Registo Nacional de Alojamento Local (RNAL)

Entrada:
    4_ready.csv

Saídas:
    resultados_lisboa_6/*.csv
    resultados_lisboa_6/*.png
    pipeline_report.html (secção da etapa 6 acrescentada/atualizada)

Princípios metodológicos:
- Esta etapa é exclusivamente analítica e não altera 4_ready.csv.
- Não elimina, imputa ou corrige registos.
- Não repete o cruzamento Airbnb–RNAL.
- A diferença de capacidade é accommodates - rnal_NrUtentes.
- A diferença temporal é first_review - DataRegisto, em dias.
- first_review não representa necessariamente a data de publicação do anúncio
  nem a primeira estadia; diferenças temporais são sinais para investigação,
  não provas de irregularidade.
- As comparações são descritivas; não são aplicados testes de hipótese nem
  testes de associação inferencial.
- A análise por registo RNAL distinto complementa, sem substituir, a unidade
  principal de análise por anúncio.
- Não são removidos outliers. Eventuais limites usados nos gráficos servem
  apenas para melhorar a legibilidade e são identificados nas legendas.
"""

from pathlib import Path
from datetime import datetime
import hashlib
import html
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =====================================================================
# 1. CONFIGURAÇÃO
# =====================================================================

PASTA = Path(
    os.environ.get(
        "AIRBNB_PROJECT_DIR",
        r"C:\Users\tamar\OneDrive\Ambiente de Trabalho\Documentos\Pós Graduação AI e Machine Learning\2. AI Data Modeling\Airbnb_Lisboa_relatorio_e_apresentacao\scripts"
    )
)
FICHEIRO_ENTRADA = PASTA / "4_ready.csv"
FICHEIRO_RELATORIO = PASTA / "pipeline_report.html"
PASTA_RESULTADOS = PASTA / "resultados_lisboa_6"

MARCADOR_INICIO = "<!-- BEGIN ETAPA 6 COMPARE -->"
MARCADOR_FIM = "<!-- END ETAPA 6 COMPARE -->"

ESTADOS_JOIN = ["no registo", "não encontrado", "isento", "vazio"]


# =====================================================================
# 2. FUNÇÕES AUXILIARES
# =====================================================================

def titulo(texto):
    """Imprime uma linha em branco e o título de secção."""
    print()
    print(f"==={texto}===")
    print()


def ler_dados(caminho):
    if not caminho.exists():
        raise FileNotFoundError(
            f"Não foi encontrado o ficheiro:\n{caminho}\n\n"
            "Confirma que a etapa 4 foi executada e que 4_ready.csv "
            "está na pasta do projeto."
        )
    return pd.read_csv(
        caminho,
        encoding="utf-8-sig",
        low_memory=False,
        dtype={"id": "string", "host_id": "string"}
    )


def hash_ficheiro(caminho):
    """Calcula SHA-256 para confirmar que o ficheiro de entrada não mudou."""
    sha = hashlib.sha256()
    with caminho.open("rb") as ficheiro:
        for bloco in iter(lambda: ficheiro.read(1024 * 1024), b""):
            sha.update(bloco)
    return sha.hexdigest()


def guardar_csv(df, nome):
    caminho = PASTA_RESULTADOS / nome
    df.to_csv(caminho, index=False, encoding="utf-8-sig")
    return caminho


def tabela_html(df):
    if df.empty:
        return "<p><em>Sem registos para apresentar.</em></p>"
    return df.to_html(
        index=False, border=0, classes="dados", escape=True, na_rep="—"
    )


def adicionar_secao_relatorio(titulo_secao, conteudo_html):
    if not FICHEIRO_RELATORIO.exists():
        raise FileNotFoundError(
            f"Não foi encontrado {FICHEIRO_RELATORIO.name}. "
            "É necessário usar o relatório consolidado das etapas anteriores."
        )

    texto = FICHEIRO_RELATORIO.read_text(encoding="utf-8")
    if "</body>" not in texto:
        raise ValueError("O relatório não contém </body>; não foi alterado.")

    inicio_existe = MARCADOR_INICIO in texto
    fim_existe = MARCADOR_FIM in texto
    if inicio_existe != fim_existe:
        raise ValueError(
            "O relatório contém apenas um marcador da etapa 6. "
            "Não foi alterado para proteger o histórico."
        )

    secao = (
        f"\n{MARCADOR_INICIO}\n"
        f"<section><h2>{html.escape(titulo_secao)}</h2>"
        f"{conteudo_html}</section>\n"
        f"{MARCADOR_FIM}\n"
    )

    if inicio_existe:
        i = texto.index(MARCADOR_INICIO)
        f = texto.index(MARCADOR_FIM) + len(MARCADOR_FIM)
        texto = texto[:i] + secao + texto[f:]
    else:
        texto = texto.replace("</body>", secao + "</body>", 1)

    FICHEIRO_RELATORIO.write_text(texto, encoding="utf-8")


def estatisticas_numericas(serie):
    x = pd.to_numeric(serie, errors="coerce").dropna()
    if x.empty:
        return {
            "n": 0, "média": np.nan, "desvio_padrão": np.nan,
            "mínimo": np.nan, "p05": np.nan, "p25": np.nan,
            "mediana": np.nan, "p75": np.nan, "p90": np.nan,
            "p95": np.nan, "p99": np.nan, "máximo": np.nan,
        }
    return {
        "n": int(x.count()),
        "média": x.mean(),
        "desvio_padrão": x.std(),
        "mínimo": x.min(),
        "p05": x.quantile(.05),
        "p25": x.quantile(.25),
        "mediana": x.median(),
        "p75": x.quantile(.75),
        "p90": x.quantile(.90),
        "p95": x.quantile(.95),
        "p99": x.quantile(.99),
        "máximo": x.max(),
    }


def resumo_por_grupo(dados, grupo, variavel, nome_grupo=None):
    """Resumo numérico por grupo, sem excluir valores extremos."""
    temp = dados[[grupo, variavel]].copy()
    temp[variavel] = pd.to_numeric(temp[variavel], errors="coerce")
    temp = temp.dropna(subset=[grupo, variavel])
    if temp.empty:
        return pd.DataFrame()

    resultado = (
        temp.groupby(grupo, dropna=False)[variavel]
        .agg(
            n="count", média="mean", desvio_padrão="std",
            mediana="median", mínimo="min", máximo="max"
        )
        .reset_index()
    )
    quantis = temp.groupby(grupo)[variavel].quantile([.25, .75]).unstack()
    quantis = quantis.rename(columns={.25: "p25", .75: "p75"}).reset_index()
    resultado = resultado.merge(quantis, on=grupo, how="left")
    resultado = resultado[
        [grupo, "n", "média", "desvio_padrão", "p25", "mediana", "p75", "mínimo", "máximo"]
    ]
    resultado = resultado.sort_values("n", ascending=False)
    if nome_grupo:
        resultado = resultado.rename(columns={grupo: nome_grupo})
    return resultado


def tabela_join_por_grupo(dados, grupo, nome_grupo):
    """Contagens e percentagens por linha para os estados do cruzamento."""
    temp = dados[[grupo, "join_estado"]].copy()
    temp[grupo] = temp[grupo].astype("string").fillna("sem informação")
    temp["join_estado"] = temp["join_estado"].astype("string").fillna("sem classificação")

    contagens = pd.crosstab(temp[grupo], temp["join_estado"], dropna=False)
    for estado in ESTADOS_JOIN:
        if estado not in contagens.columns:
            contagens[estado] = 0
    if "sem classificação" not in contagens.columns:
        contagens["sem classificação"] = 0

    contagens["Total"] = contagens.sum(axis=1)
    percentagens = contagens[ESTADOS_JOIN + ["sem classificação"]].div(
        contagens["Total"].replace(0, np.nan), axis=0
    ) * 100

    linhas = []
    for categoria in contagens.index:
        linha = {
            nome_grupo: categoria,
            "Anúncios": int(contagens.loc[categoria, "Total"]),
        }
        for estado in ESTADOS_JOIN + ["sem classificação"]:
            linha[f"{estado} (n)"] = int(contagens.loc[categoria, estado])
            linha[f"{estado} (%)"] = round(float(percentagens.loc[categoria, estado]), 2)
        linhas.append(linha)

    return pd.DataFrame(linhas).sort_values("Anúncios", ascending=False)


def guardar_grafico(fig, nome):
    caminho = PASTA_RESULTADOS / nome
    fig.tight_layout()
    fig.savefig(caminho, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return caminho.name


def formato_numero(valor, casas=2):
    if pd.isna(valor):
        return "—"
    return f"{valor:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


# =====================================================================
# 3. EXECUÇÃO
# =====================================================================

def main():
    titulo("1. Leitura e validação do dataset")

    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    hash_antes = hash_ficheiro(FICHEIRO_ENTRADA)
    dados = ler_dados(FICHEIRO_ENTRADA)
    n = len(dados)
    ids_entrada = dados["id"].copy() if "id" in dados else None

    obrigatorias = [
        "id", "join_estado", "neighbourhood_cleansed", "room_type",
        "tipo_unidade_analise", "host_listing_band", "is_hotel",
        "capacity_difference_airbnb_minus_rnal", "capacity_difference_percent",
        "capacity_comparison", "capacity_comparable",
        "days_first_review_minus_rnal_registration", "temporal_comparison",
        "temporal_comparable", "rnal_registration_year",
    ]
    ausentes = [c for c in obrigatorias if c not in dados.columns]
    if ausentes:
        raise KeyError("Colunas obrigatórias ausentes: " + ", ".join(ausentes))
    if dados["id"].isna().any() or dados["id"].duplicated().any():
        raise ValueError("O dataset contém IDs Airbnb vazios ou duplicados.")

    print(f"Dataset: {FICHEIRO_ENTRADA.name}")
    print(f"Registos: {n:,}")
    print(f"Colunas: {len(dados.columns)}")

    # -----------------------------------------------------------------
    # 2. Comparação de capacidade Airbnb–RNAL
    # -----------------------------------------------------------------
    titulo("2. Comparação de capacidade Airbnb–RNAL")

    capacidade = pd.to_numeric(
        dados["capacity_difference_airbnb_minus_rnal"], errors="coerce"
    )
    capacidade_pct = pd.to_numeric(
        dados["capacity_difference_percent"], errors="coerce"
    )
    mask_cap = capacidade.notna()

    resumo_capacidade = pd.DataFrame([
        {"Indicador": "Anúncios no dataset", "Valor": n},
        {"Indicador": "Anúncios comparáveis", "Valor": int(mask_cap.sum())},
        {"Indicador": "Anúncios não comparáveis", "Valor": int((~mask_cap).sum())},
        {"Indicador": "Airbnb com capacidade inferior ao RNAL", "Valor": int(dados["capacity_comparison"].eq("Airbnb inferior ao RNAL").sum())},
        {"Indicador": "Capacidades iguais", "Valor": int(dados["capacity_comparison"].eq("capacidades iguais").sum())},
        {"Indicador": "Airbnb com capacidade superior ao RNAL", "Valor": int(dados["capacity_comparison"].eq("Airbnb superior ao RNAL").sum())},
    ])
    stats_cap = estatisticas_numericas(capacidade)
    resumo_capacidade = pd.concat([
        resumo_capacidade,
        pd.DataFrame([{"Indicador": f"Diferença de capacidade — {k}", "Valor": v} for k, v in stats_cap.items()])
    ], ignore_index=True)
    guardar_csv(resumo_capacidade, "01_resumo_capacidade.csv")

    distribuicao_capacidade = (
        dados["capacity_comparison"].astype("string").fillna("sem classificação")
        .value_counts(dropna=False).rename_axis("Comparação de capacidade")
        .reset_index(name="Anúncios")
    )
    distribuicao_capacidade["Percentagem do total (%)"] = (
        distribuicao_capacidade["Anúncios"] / n * 100
    ).round(2)
    guardar_csv(distribuicao_capacidade, "02_distribuicao_comparacao_capacidade.csv")

    cap_por_bairro = resumo_por_grupo(
        dados.loc[mask_cap], "neighbourhood_cleansed",
        "capacity_difference_airbnb_minus_rnal", "Bairro"
    )
    cap_por_tipo = resumo_por_grupo(
        dados.loc[mask_cap], "room_type",
        "capacity_difference_airbnb_minus_rnal", "Tipologia Airbnb"
    )
    cap_por_anfitriao = resumo_por_grupo(
        dados.loc[mask_cap], "host_listing_band",
        "capacity_difference_airbnb_minus_rnal", "Dimensão do anfitrião"
    )
    guardar_csv(cap_por_bairro, "03_diferenca_capacidade_por_bairro.csv")
    guardar_csv(cap_por_tipo, "04_diferenca_capacidade_por_tipologia.csv")
    guardar_csv(cap_por_anfitriao, "05_diferenca_capacidade_por_anfitriao.csv")

    cap_pct_stats = pd.DataFrame([estatisticas_numericas(capacidade_pct)])
    guardar_csv(cap_pct_stats, "06_resumo_diferenca_capacidade_percentual.csv")

    # Gráfico categórico: todas as observações, sem exclusões.
    ordem_cap = [
        "Airbnb inferior ao RNAL", "capacidades iguais",
        "Airbnb superior ao RNAL", "não comparável"
    ]
    cont_cap = dados["capacity_comparison"].value_counts().reindex(ordem_cap, fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(cont_cap.index, cont_cap.values)
    ax.set_title("Comparação da capacidade indicada no Airbnb e no RNAL")
    ax.set_xlabel("Número de anúncios")
    ax.set_ylabel("")
    for i, v in enumerate(cont_cap.values):
        ax.text(v, i, f" {v:,}".replace(",", "."), va="center")
    grafico_cap = guardar_grafico(fig, "01_comparacao_capacidade.png")

    # Histograma: limita-se apenas a janela visual p1–p99; os dados não são alterados.
    x_cap = capacidade.dropna()
    fig, ax = plt.subplots(figsize=(9, 5))
    if not x_cap.empty:
        lo, hi = x_cap.quantile(.01), x_cap.quantile(.99)
        ax.hist(x_cap.clip(lower=lo, upper=hi), bins=35, edgecolor="black")
        ax.set_title("Distribuição da diferença de capacidade Airbnb − RNAL")
        ax.set_xlabel("Diferença de capacidade (hóspedes) — valores limitados visualmente a p1–p99")
        ax.set_ylabel("Número de anúncios")
    else:
        ax.text(.5, .5, "Sem observações comparáveis", ha="center", va="center")
    grafico_hist_cap = guardar_grafico(fig, "02_distribuicao_diferenca_capacidade.png")

    # -----------------------------------------------------------------
    # 3. Comparação temporal
    # -----------------------------------------------------------------
    titulo("3. Comparação temporal entre registo RNAL e primeira review")

    dias = pd.to_numeric(
        dados["days_first_review_minus_rnal_registration"], errors="coerce"
    )
    mask_temp = dias.notna()
    resumo_temporal = pd.DataFrame([
        {"Indicador": "Anúncios no dataset", "Valor": n},
        {"Indicador": "Anúncios temporalmente comparáveis", "Valor": int(mask_temp.sum())},
        {"Indicador": "Primeira review anterior ao registo RNAL", "Valor": int(dados["temporal_comparison"].eq("primeira_review_anterior_ao_registo").sum())},
        {"Indicador": "Primeira review posterior ao registo RNAL", "Valor": int(dados["temporal_comparison"].eq("primeira_review_posterior_ao_registo").sum())},
        {"Indicador": "Primeira review na mesma data", "Valor": int(dados["temporal_comparison"].eq("mesma_data").sum())},
        {"Indicador": "Não comparáveis", "Valor": int((~mask_temp).sum())},
    ])
    stats_temp = estatisticas_numericas(dias)
    resumo_temporal = pd.concat([
        resumo_temporal,
        pd.DataFrame([{"Indicador": f"Diferença temporal (dias) — {k}", "Valor": v} for k, v in stats_temp.items()])
    ], ignore_index=True)
    guardar_csv(resumo_temporal, "07_resumo_temporal.csv")

    distribuicao_temporal = (
        dados["temporal_comparison"].astype("string").fillna("sem classificação")
        .value_counts(dropna=False).rename_axis("Comparação temporal")
        .reset_index(name="Anúncios")
    )
    distribuicao_temporal["Percentagem do total (%)"] = (
        distribuicao_temporal["Anúncios"] / n * 100
    ).round(2)
    guardar_csv(distribuicao_temporal, "08_distribuicao_comparacao_temporal.csv")

    temp_comparavel = dados.loc[mask_temp].copy()
    temp_comparavel["_dias_gap"] = dias.loc[mask_temp]
    temp_comparavel["_review_anterior"] = temp_comparavel["_dias_gap"] < 0

    temp_por_bairro = resumo_por_grupo(
        temp_comparavel, "neighbourhood_cleansed", "_dias_gap", "Bairro"
    )
    temp_por_tipo = resumo_por_grupo(
        temp_comparavel, "room_type", "_dias_gap", "Tipologia Airbnb"
    )
    temp_por_ano = resumo_por_grupo(
        temp_comparavel, "rnal_registration_year", "_dias_gap", "Ano de registo RNAL"
    )
    guardar_csv(temp_por_bairro, "09_diferenca_temporal_por_bairro.csv")
    guardar_csv(temp_por_tipo, "10_diferenca_temporal_por_tipologia.csv")
    guardar_csv(temp_por_ano, "11_diferenca_temporal_por_ano_registo.csv")

    anterior_por_bairro = (
        temp_comparavel.groupby("neighbourhood_cleansed", dropna=False)
        .agg(anuncios_comparaveis=("id", "count"),
             primeira_review_anterior=("_review_anterior", "sum"))
        .reset_index()
        .rename(columns={"neighbourhood_cleansed": "Bairro"})
    )
    anterior_por_bairro["percentagem_review_anterior (%)"] = (
        anterior_por_bairro["primeira_review_anterior"] /
        anterior_por_bairro["anuncios_comparaveis"] * 100
    ).round(2)
    anterior_por_bairro = anterior_por_bairro.sort_values(
        "anuncios_comparaveis", ascending=False
    )
    guardar_csv(anterior_por_bairro, "12_reviews_anteriores_por_bairro.csv")

    anterior_por_tipo = (
        temp_comparavel.groupby("room_type", dropna=False)
        .agg(anuncios_comparaveis=("id", "count"),
             primeira_review_anterior=("_review_anterior", "sum"))
        .reset_index()
        .rename(columns={"room_type": "Tipologia Airbnb"})
    )
    anterior_por_tipo["percentagem_review_anterior (%)"] = (
        anterior_por_tipo["primeira_review_anterior"] /
        anterior_por_tipo["anuncios_comparaveis"] * 100
    ).round(2)
    guardar_csv(anterior_por_tipo, "13_reviews_anteriores_por_tipologia.csv")

    # Histograma temporal com janela visual p1–p99; não remove observações.
    fig, ax = plt.subplots(figsize=(9, 5))
    if not dias.dropna().empty:
        lo, hi = dias.dropna().quantile(.01), dias.dropna().quantile(.99)
        ax.hist(dias.dropna().clip(lower=lo, upper=hi), bins=40, edgecolor="black")
        ax.axvline(0, linestyle="--", linewidth=1)
        ax.set_title("Diferença entre first_review e DataRegisto do RNAL")
        ax.set_xlabel("first_review − DataRegisto (dias) — janela visual p1–p99")
        ax.set_ylabel("Número de anúncios")
    else:
        ax.text(.5, .5, "Sem observações temporalmente comparáveis", ha="center", va="center")
    grafico_temp = guardar_grafico(fig, "03_distribuicao_diferenca_temporal.png")

    # -----------------------------------------------------------------
    # 4. Estado do cruzamento por características dos anúncios
    # -----------------------------------------------------------------
    titulo("4. Estado do cruzamento por grupos")

    grupos = [
        ("neighbourhood_cleansed", "Bairro", "14_join_por_bairro.csv"),
        ("room_type", "Tipologia Airbnb", "15_join_por_room_type.csv"),
        ("tipo_unidade_analise", "Tipo de unidade", "16_join_por_tipo_unidade.csv"),
        ("host_listing_band", "Dimensão do anfitrião", "17_join_por_dimensao_anfitriao.csv"),
    ]

    tabelas_join = {}
    for coluna, nome, ficheiro in grupos:
        tabela = tabela_join_por_grupo(dados, coluna, nome)
        tabelas_join[nome] = tabela
        guardar_csv(tabela, ficheiro)

    # Gráfico 100% empilhado para os bairros, mantendo todos os estados.
    bairro_plot = tabelas_join["Bairro"].copy()
    col_pct = [f"{estado} (%)" for estado in ESTADOS_JOIN]
    bairro_plot = bairro_plot.sort_values("Anúncios", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 9))
    esquerda = np.zeros(len(bairro_plot))
    for estado in ESTADOS_JOIN:
        valores = bairro_plot[f"{estado} (%)"].to_numpy(dtype=float)
        ax.barh(bairro_plot["Bairro"], valores, left=esquerda, label=estado)
        esquerda += valores
    ax.set_xlim(0, 100)
    ax.set_xlabel("Percentagem dentro de cada bairro (%)")
    ax.set_title("Distribuição dos estados do cruzamento por bairro")
    ax.legend(title="Estado do cruzamento", bbox_to_anchor=(1.02, 1), loc="upper left")
    grafico_join = guardar_grafico(fig, "04_estados_join_por_bairro.png")

    # -----------------------------------------------------------------
    # 5. Análise complementar por modalidade RNAL e por registo distinto
    # -----------------------------------------------------------------
    titulo("5. Análise complementar por modalidade e registo RNAL")

    cap_comparavel = dados.loc[mask_cap].copy()
    cap_comparavel["flag_excesso_capacidade"] = capacidade.loc[mask_cap].gt(0)
    cap_comparavel["rnal_key_analysis"] = cap_comparavel["rnal_NrRNAL_key_normalized"].astype("string")

    por_modalidade = (
        cap_comparavel.groupby("rnal_Modalidade", dropna=False)
        .agg(
            anuncios_comparaveis=("id", "count"),
            anuncios_com_excesso=("flag_excesso_capacidade", "sum"),
            registos_rnal_distintos=("rnal_key_analysis", "nunique"),
        ).reset_index()
        .rename(columns={"rnal_Modalidade": "Modalidade RNAL"})
    )
    por_modalidade["percentagem_anuncios_com_excesso (%)"] = (
        por_modalidade["anuncios_com_excesso"] /
        por_modalidade["anuncios_comparaveis"].replace(0, np.nan) * 100
    ).round(2)
    por_modalidade = por_modalidade.sort_values("anuncios_comparaveis", ascending=False)
    guardar_csv(por_modalidade, "20_lotacao_por_modalidade_rnal.csv")

    # Uma linha por número RNAL distinto. Um registo partilhado por vários
    # anúncios conta uma única vez nesta perspetiva complementar.
    registos_rnal = cap_comparavel.groupby("rnal_key_analysis", dropna=False).agg(
        modalidade_rnal=("rnal_Modalidade", "first"),
        capacidade_registada=("rnal_capacity_numeric", "first"),
        anuncios_associados=("id", "count"),
        anuncios_com_excesso=("flag_excesso_capacidade", "sum"),
    ).reset_index()
    registos_rnal["registo_com_pelo_menos_um_excesso"] = registos_rnal["anuncios_com_excesso"].gt(0)
    registos_rnal["registo_partilhado_por_varios_anuncios"] = registos_rnal["anuncios_associados"].gt(1)

    temp_por_rnal = dados.loc[
        dados["temporal_comparable"].fillna(False)
        & dados["rnal_NrRNAL_key_normalized"].notna()
    ].copy()
    temp_por_rnal["rnal_key_analysis"] = temp_por_rnal["rnal_NrRNAL_key_normalized"].astype("string")
    temp_por_rnal["flag_review_anterior"] = pd.to_numeric(
        temp_por_rnal["days_first_review_minus_rnal_registration"], errors="coerce"
    ).lt(0)
    anteriores_por_rnal = temp_por_rnal.groupby("rnal_key_analysis")["flag_review_anterior"].any()
    registos_rnal["registo_com_pelo_menos_uma_review_anterior"] = (
        registos_rnal["rnal_key_analysis"].map(anteriores_por_rnal).astype("boolean").fillna(False).astype(bool)
    )
    guardar_csv(registos_rnal, "21_analise_por_registo_rnal.csv")

    resumo_registos = pd.DataFrame([
        {"Indicador": "Registos RNAL distintos associados a anúncios com capacidade comparável", "Valor": len(registos_rnal)},
        {"Indicador": "Registos associados a mais de um anúncio", "Valor": int(registos_rnal["registo_partilhado_por_varios_anuncios"].sum())},
        {"Indicador": "Registos com pelo menos um anúncio acima da capacidade RNAL", "Valor": int(registos_rnal["registo_com_pelo_menos_um_excesso"].sum())},
        {"Indicador": "Registos com pelo menos uma review anterior ao registo", "Valor": int(registos_rnal["registo_com_pelo_menos_uma_review_anterior"].sum())},
    ])
    guardar_csv(resumo_registos, "22_resumo_registos_rnal_distintos.csv")

    # Cruzamento descritivo dos dois sinais ao nível do anúncio. Não é
    # aplicado teste de associação nem inferência estatística.
    mask_ambos = mask_cap & mask_temp
    conjunto_ambos = pd.DataFrame({
        "possivel_excesso_lotacao": capacidade.loc[mask_ambos].gt(0),
        "primeira_review_anterior": pd.to_numeric(
            dados.loc[mask_ambos, "days_first_review_minus_rnal_registration"], errors="coerce"
        ).lt(0),
    })
    cruzamento_sinais = pd.crosstab(
        conjunto_ambos["possivel_excesso_lotacao"],
        conjunto_ambos["primeira_review_anterior"],
        dropna=False
    ).reindex(index=[False, True], columns=[False, True], fill_value=0)
    cruzamento_sinais.index = ["Sem possível excesso", "Com possível excesso"]
    cruzamento_sinais.columns = ["Review não anterior", "Review anterior"]
    cruzamento_sinais = cruzamento_sinais.reset_index(names="Indicador de lotação")
    guardar_csv(cruzamento_sinais, "23_cruzamento_lotacao_cronologia.csv")

    total_ambos = len(conjunto_ambos)
    n_excesso = int(conjunto_ambos["possivel_excesso_lotacao"].sum()) if total_ambos else 0
    n_anterior = int(conjunto_ambos["primeira_review_anterior"].sum()) if total_ambos else 0
    n_ambos_sinais = int((conjunto_ambos["possivel_excesso_lotacao"] & conjunto_ambos["primeira_review_anterior"]).sum()) if total_ambos else 0
    resumo_cruzamento_sinais = pd.DataFrame([
        {"Indicador": "Anúncios com ambos os indicadores comparáveis", "Valor": total_ambos},
        {"Indicador": "Com possível excesso de lotação", "Valor": n_excesso},
        {"Indicador": "Com primeira review anterior ao registo", "Valor": n_anterior},
        {"Indicador": "Com os dois sinais simultaneamente", "Valor": n_ambos_sinais},
        {"Indicador": "Percentagem com os dois sinais (%)", "Valor": round(n_ambos_sinais / total_ambos * 100, 2) if total_ambos else np.nan},
    ])
    guardar_csv(resumo_cruzamento_sinais, "24_resumo_cruzamento_lotacao_cronologia.csv")

    # -----------------------------------------------------------------
    # 6. Validação e relatório
    # -----------------------------------------------------------------
    titulo("6. Validação final e atualização do relatório")

    hash_depois = hash_ficheiro(FICHEIRO_ENTRADA)
    if hash_antes != hash_depois:
        raise RuntimeError(
            "O hash de 4_ready.csv mudou durante a execução. "
            "Interrompido para sinalizar possível alteração do ficheiro."
        )
    if len(dados) != n or (ids_entrada is not None and not dados["id"].equals(ids_entrada)):
        raise RuntimeError("A validação de linhas/IDs falhou.")

    n_cap = int(mask_cap.sum())
    n_temp = int(mask_temp.sum())
    n_review_anterior = int(dados["temporal_comparison"].eq(
        "primeira_review_anterior_ao_registo"
    ).sum())
    pct_review_anterior = (n_review_anterior / n_temp * 100) if n_temp else np.nan

    capacidade_mediana = stats_cap["mediana"]
    temporal_mediana = stats_temp["mediana"]

    conteudo = f"""
    <h3>Âmbito e integridade dos dados</h3>
    <p>A etapa 6 analisou {n:,} anúncios e {len(dados.columns)} variáveis a partir de
    <code>4_ready.csv</code>. A entrada foi utilizada apenas para leitura. A validação
    SHA-256 confirmou que o ficheiro não foi alterado durante a execução.</p>

    <h3>Comparação de capacidade Airbnb–RNAL</h3>
    <p>Foram comparados {n_cap:,} anúncios com valores de capacidade disponíveis.
    A diferença corresponde a <strong>accommodates − rnal_NrUtentes</strong>:
    valores negativos indicam capacidade Airbnb inferior à registada no RNAL;
    valores positivos indicam capacidade Airbnb superior. A mediana da diferença
    foi {formato_numero(capacidade_mediana, 1)} hóspedes.</p>
    {tabela_html(resumo_capacidade)}
    <p><img src="resultados_lisboa_6/{grafico_cap}" alt="Comparação de capacidade" style="max-width:100%;height:auto;"></p>
    <p><img src="resultados_lisboa_6/{grafico_hist_cap}" alt="Distribuição da diferença de capacidade" style="max-width:100%;height:auto;"></p>
    <p>As tabelas por bairro, tipologia e dimensão do anfitrião encontram-se nos ficheiros
    CSV exportados. Não foram removidas diferenças extremas.</p>

    <h3>Comparação temporal</h3>
    <p>Foram comparáveis {n_temp:,} anúncios. Em {n_review_anterior:,} casos,
    a primeira review disponível é anterior à data de registo RNAL ({formato_numero(pct_review_anterior, 2)}%
    dos casos temporalmente comparáveis). A mediana de
    <code>first_review − DataRegisto</code> foi {formato_numero(temporal_mediana, 1)} dias.</p>
    {tabela_html(resumo_temporal)}
    <p><img src="resultados_lisboa_6/{grafico_temp}" alt="Distribuição temporal" style="max-width:100%;height:auto;"></p>
    <p><strong>Limitação de interpretação:</strong> <code>first_review</code> é a data da
    primeira avaliação observada no Airbnb, não necessariamente a data de publicação
    do anúncio nem a data da primeira estadia. Uma review anterior ao registo RNAL é
    um sinal para investigação, não prova de atividade ilegal ou de ausência de registo.</p>

    <h3>Estado do cruzamento por grupos</h3>
    <p>As tabelas apresentam contagens e percentagens calculadas dentro de cada grupo.
    Isto permite comparar a composição dos estados de cruzamento entre bairros,
    tipologias, tipos de unidade, dimensão dos anfitriões e a flag operacional de hotel.</p>
    {tabela_html(tabelas_join['Bairro'].head(10))}
    <p><img src="resultados_lisboa_6/{grafico_join}" alt="Estados do cruzamento por bairro" style="max-width:100%;height:auto;"></p>

    <h3>Lotação por modalidade RNAL</h3>
    <p>A tabela segmenta os anúncios com capacidade comparável pela modalidade registada no RNAL.
    A taxa é calculada ao nível do anúncio; o número de registos RNAL distintos é apresentado
    para tornar visível a partilha de um mesmo registo por vários anúncios.</p>
    {tabela_html(por_modalidade)}

    <h3>Análise complementar por registo RNAL distinto</h3>
    <p>Esta perspetiva conta cada chave RNAL uma única vez. Um registo é considerado partilhado
    quando está associado a mais de um anúncio. Os indicadores de excesso e cronologia significam
    que pelo menos um dos anúncios associados apresenta o respetivo sinal; não significam que
    todos os anúncios ou o estabelecimento físico tenham esse comportamento.</p>
    {tabela_html(resumo_registos)}

    <h3>Relação descritiva entre lotação e cronologia</h3>
    <p>Foram cruzados os dois indicadores apenas nos anúncios em que ambas as comparações são
    válidas. A tabela apresenta contagens, sem testes de hipótese, valores-p ou conclusões causais.</p>
    {tabela_html(cruzamento_sinais)}
    {tabela_html(resumo_cruzamento_sinais)}

    <h3>Ficheiros produzidos</h3>
    <p>Foram exportadas tabelas CSV de capacidade, cronologia, estados do cruzamento,
    modalidade RNAL, registos RNAL distintos e cruzamento descritivo dos dois sinais,
    bem como 4 gráficos PNG, para a pasta
    <code>resultados_lisboa_6</code>. A etapa não efetuou imputação, eliminação de
    registos, alteração de variáveis ou novo cruzamento de bases de dados.</p>
    <p><strong>Integridade:</strong> {n:,} linhas preservadas; hash SHA-256 da entrada
    inalterado; relatório atualizado em {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}.</p>
    """

    adicionar_secao_relatorio(
        "Etapa 6 — Análise comparativa", conteudo
    )

    # Confirma marcadores únicos e preservação do histórico das etapas anteriores.
    relatorio = FICHEIRO_RELATORIO.read_text(encoding="utf-8")
    if relatorio.count(MARCADOR_INICIO) != 1 or relatorio.count(MARCADOR_FIM) != 1:
        raise RuntimeError("Os marcadores da etapa 6 não ficaram únicos no relatório.")
    for marcador in [
        "<!-- BEGIN ETAPA 3 JOIN -->", "<!-- END ETAPA 3 JOIN -->",
        "<!-- BEGIN ETAPA 4 TRANSFORM -->", "<!-- END ETAPA 4 TRANSFORM -->",
        "<!-- BEGIN ETAPA 5 DESCRIBE -->", "<!-- END ETAPA 5 DESCRIBE -->",
    ]:
        if marcador not in relatorio:
            raise RuntimeError(f"O relatório perdeu o marcador anterior: {marcador}")

    print(f"\nRegistos analisados: {n:,}")
    print(f"Comparações de capacidade: {n_cap:,}")
    print(f"Comparações temporais: {n_temp:,}")
    print(f"Reviews anteriores ao registo RNAL: {n_review_anterior:,} ({formato_numero(pct_review_anterior, 2)}%)")
    print(f"Hash da entrada preservado: {hash_antes == hash_depois}")
    print(f"Resultados: {PASTA_RESULTADOS}")
    print(f"Relatório atualizado: {FICHEIRO_RELATORIO}")
    print("Etapa 6 concluída com sucesso.")


if __name__ == "__main__":
    try:
        main()
    except Exception as erro:
        print(f"\nERRO NA ETAPA 6: {erro}", file=sys.stderr)
        raise
