# -*- coding: utf-8 -*-
"""
lisboa_5_describe.py

ETAPA 5 — ANÁLISE DESCRITIVA
Projeto: Airbnb Lisboa vs. Registo Nacional de Alojamento Local (RNAL)

Entrada:
    4_ready.csv

Saídas:
    resultados_lisboa_5/*.csv
    resultados_lisboa_5/*.png
    pipeline_report.html (secção da etapa 5 acrescentada/atualizada)

Esta etapa é exclusivamente analítica:
- Não altera 4_ready.csv.
- Não elimina nem imputa registos.
- Não repete o join.
- Não converte a moeda nem assume que os preços são euros.
- Mantém os outliers nos resumos estatísticos.
"""

from pathlib import Path
from datetime import datetime
import html
import os
import sys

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
PASTA_RESULTADOS = PASTA / "resultados_lisboa_5"

MARCADOR_INICIO = "<!-- BEGIN ETAPA 5 DESCRIBE -->"
MARCADOR_FIM = "<!-- END ETAPA 5 DESCRIBE -->"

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


def tabela_html(df):
    if df.empty:
        return "<p><em>Sem registos para apresentar.</em></p>"
    return df.to_html(
        index=False, border=0, classes="dados", escape=True, na_rep="—"
    )


def guardar_csv(df, nome):
    caminho = PASTA_RESULTADOS / nome
    df.to_csv(caminho, index=False, encoding="utf-8-sig")
    return caminho


def adicionar_secao_relatorio(titulo_secao, conteudo_html):
    if not FICHEIRO_RELATORIO.exists():
        raise FileNotFoundError(
            f"Não foi encontrado {FICHEIRO_RELATORIO.name}. "
            "É necessário usar o relatório completo das etapas 1 a 4."
        )

    texto = FICHEIRO_RELATORIO.read_text(encoding="utf-8")
    if "</body>" not in texto:
        raise ValueError("O relatório não contém </body>; não foi alterado.")

    inicio_existe = MARCADOR_INICIO in texto
    fim_existe = MARCADOR_FIM in texto
    if inicio_existe != fim_existe:
        raise ValueError(
            "O relatório contém apenas um marcador da etapa 5. "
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


def resumo_frequencia(serie, nome_coluna, total):
    out = (
        serie.value_counts(dropna=False)
        .rename_axis(nome_coluna)
        .reset_index(name="Anúncios")
    )
    out["Percentagem (%)"] = (out["Anúncios"] / total * 100).round(2)
    return out


def guardar_grafico(fig, nome):
    caminho = PASTA_RESULTADOS / nome
    fig.tight_layout()
    fig.savefig(caminho, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return caminho.name


# =====================================================================
# 3. EXECUÇÃO
# =====================================================================

def main():
    titulo("1. Leitura e validação do dataset")

    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    dados = ler_dados(FICHEIRO_ENTRADA)
    n = len(dados)
    colunas = dados.columns.tolist()

    obrigatorias = [
        "id", "host_id", "neighbourhood_cleansed",
        "property_type", "room_type", "price_num",
        "join_estado", "host_listing_band", "is_hotel",
        "flag_hotel_keyword", "flag_anuncio_real",
        "duplicate_group_id", "estado_duplicado",
    ]
    ausentes = [c for c in obrigatorias if c not in dados.columns]
    if ausentes:
        raise KeyError("Colunas obrigatórias ausentes: " + ", ".join(ausentes))
    if dados["id"].isna().any() or dados["id"].duplicated().any():
        raise ValueError("O dataset contém IDs Airbnb vazios ou duplicados.")

    ids_entrada = dados["id"].copy()
    print(f"Dataset: {FICHEIRO_ENTRADA.name}")
    print(f"Registos: {n:,}")
    print(f"Colunas: {len(colunas)}")
    print(f"Hosts distintos: {dados['host_id'].nunique():,}")

    # -----------------------------------------------------------------
    # 2. Visão geral e estado do cruzamento
    # -----------------------------------------------------------------
    titulo("2. Visão geral e estados do cruzamento")

    resumo_join = resumo_frequencia(
        dados["join_estado"].astype("string").fillna("sem classificação"),
        "Estado do cruzamento", n
    )
    resumo_join["Estado do cruzamento"] = pd.Categorical(
        resumo_join["Estado do cruzamento"],
        categories=ESTADOS_JOIN + ["sem classificação"],
        ordered=True
    )
    resumo_join = resumo_join.sort_values("Estado do cruzamento")
    resumo_join["Estado do cruzamento"] = resumo_join["Estado do cruzamento"].astype("string")

    overview = pd.DataFrame([
        {"Indicador": "Anúncios Airbnb", "Valor": n},
        {"Indicador": "Anfitriões distintos", "Valor": dados["host_id"].nunique()},
        {"Indicador": "Bairros/zones distintos", "Valor": dados["neighbourhood_cleansed"].nunique()},
        {"Indicador": "Preços observados", "Valor": int(pd.to_numeric(dados["price_num"], errors="coerce").notna().sum())},
        {"Indicador": "Preços em falta", "Valor": int(pd.to_numeric(dados["price_num"], errors="coerce").isna().sum())},
        {"Indicador": "Correspondências RNAL", "Valor": int(dados["join_estado"].eq("no registo").sum())},
    ])

    # -----------------------------------------------------------------
    # 3. Distribuição geográfica
    # -----------------------------------------------------------------
    titulo("3. Distribuição geográfica")

    bairros = (
        dados.groupby("neighbourhood_cleansed", dropna=False)
        .agg(
            anuncios=("id", "nunique"),
            anfitrioes=("host_id", "nunique"),
            preco_mediano=("price_num", "median"),
            preco_observado=("price_num", "count"),
        )
        .reset_index()
        .rename(columns={"neighbourhood_cleansed": "Bairro"})
        .sort_values("anuncios", ascending=False)
    )
    bairros["percentagem_anuncios"] = (bairros["anuncios"] / n * 100).round(2)
    bairros["preco_mediano"] = bairros["preco_mediano"].round(2)

    join_bairro = pd.crosstab(
        dados["neighbourhood_cleansed"],
        dados["join_estado"],
        dropna=False
    ).reset_index().rename(columns={"neighbourhood_cleansed": "Bairro"})
    for estado in ESTADOS_JOIN:
        if estado not in join_bairro.columns:
            join_bairro[estado] = 0
    join_bairro = join_bairro[["Bairro"] + ESTADOS_JOIN]
    join_bairro["Total"] = join_bairro[ESTADOS_JOIN].sum(axis=1)
    join_bairro["Correspondência RNAL (%)"] = (
        join_bairro["no registo"] / join_bairro["Total"] * 100
    ).round(2)
    join_bairro = join_bairro.sort_values("Total", ascending=False)

    # -----------------------------------------------------------------
    # 4. Tipologias e tipos de propriedade
    # -----------------------------------------------------------------
    titulo("4. Tipologias e tipos de propriedade")

    resumo_room = resumo_frequencia(
        dados["room_type"].astype("string").fillna("sem informação"),
        "Tipologia (room_type)", n
    )
    resumo_tipo_analise = resumo_frequencia(
        dados["tipo_unidade_analise"].astype("string").fillna("sem informação"),
        "Tipologia agrupada", n
    )
    resumo_property = resumo_frequencia(
        dados["property_type"].astype("string").fillna("sem informação"),
        "Tipo de propriedade", n
    )

    # -----------------------------------------------------------------
    # 5. Preços
    # -----------------------------------------------------------------
    titulo("5. Distribuição dos preços")

    preco = pd.to_numeric(dados["price_num"], errors="coerce")
    resumo_preco_geral = pd.DataFrame([estatisticas_numericas(preco)])
    resumo_preco_geral.insert(0, "Grupo", "Todos os anúncios com preço observado")

    preco_tipologia = []
    for grupo, sub in dados.groupby("room_type", dropna=False):
        linha = {"Grupo": "sem informação" if pd.isna(grupo) else str(grupo)}
        linha.update(estatisticas_numericas(sub["price_num"]))
        preco_tipologia.append(linha)
    resumo_preco_tipologia = pd.DataFrame(preco_tipologia).sort_values("n", ascending=False)

    # Preço por bairro, com n explícito; não se excluem extremos.
    preco_bairro = (
        dados.groupby("neighbourhood_cleansed", dropna=False)["price_num"]
        .agg(n="count", mediana="median", média="mean", p75=lambda x: x.quantile(.75))
        .reset_index()
        .rename(columns={"neighbourhood_cleansed": "Bairro"})
        .sort_values("n", ascending=False)
    )
    for c in ["mediana", "média", "p75"]:
        preco_bairro[c] = preco_bairro[c].round(2)

    # -----------------------------------------------------------------
    # 6. Anfitriões e concentração
    # -----------------------------------------------------------------
    titulo("6. Dimensão e concentração dos anfitriões")

    por_host = (
        dados.groupby("host_id", dropna=False)["id"]
        .nunique()
        .rename("anuncios_no_dataset")
        .reset_index()
        .sort_values("anuncios_no_dataset", ascending=False)
    )
    n_hosts = len(por_host)
    por_host["percentagem_anuncios"] = (
        por_host["anuncios_no_dataset"] / n * 100
    ).round(3)

    host_distribution = resumo_frequencia(
        pd.cut(
            por_host["anuncios_no_dataset"],
            bins=[0, 1, 5, 10, 20, np.inf],
            labels=["1 anúncio", "2–5 anúncios", "6–10 anúncios",
                    "11–20 anúncios", ">20 anúncios"],
            include_lowest=True
        ).astype("string"),
        "Anúncios por anfitrião", n_hosts
    )

    top10 = por_host.head(10).copy()
    top10["percentagem_acumulada_anuncios"] = (
        top10["anuncios_no_dataset"].cumsum() / n * 100
    ).round(2)

    # Concentração calculada a partir dos anúncios efetivamente presentes
    # no dataset, não a partir da carteira global do anfitrião fora de Lisboa.
    host_concentration = pd.DataFrame([
        {"Indicador": "Hosts distintos", "Valor": n_hosts},
        {"Indicador": "Hosts com mais de um anúncio", "Valor": int((por_host["anuncios_no_dataset"] > 1).sum())},
        {"Indicador": "Anúncios dos 10 maiores hosts (%)", "Valor": round(top10["anuncios_no_dataset"].sum() / n * 100, 2)},
        {"Indicador": "Anúncios dos 1% maiores hosts (%)", "Valor": round(por_host.head(max(1, int(np.ceil(n_hosts * .01))))["anuncios_no_dataset"].sum() / n * 100, 2)},
        {"Indicador": "Maior número de anúncios por host", "Valor": int(por_host["anuncios_no_dataset"].max())},
    ])

    # -----------------------------------------------------------------
    # 7. Indicadores operacionais: hotéis e duplicados
    # -----------------------------------------------------------------
    titulo("7. Indicadores operacionais: hotéis e duplicados")

    resumo_flags = pd.DataFrame([
        {"Indicador": "Marcados por palavra-chave de hotel", "Anúncios": int(dados["flag_hotel_keyword"].fillna(False).astype(bool).sum())},
        {"Indicador": "Classificados como hotel (is_hotel)", "Anúncios": int(dados["is_hotel"].fillna(False).astype(bool).sum())},
        {"Indicador": "Marcados como anúncio real", "Anúncios": int(dados["flag_anuncio_real"].fillna(False).astype(bool).sum())},
        {"Indicador": "Não marcados como anúncio real", "Anúncios": int((~dados["flag_anuncio_real"].fillna(False).astype(bool)).sum())},
        {"Indicador": "Registos associados a grupos de duplicados", "Anúncios": int(dados["duplicate_group_id"].notna().sum())},
        {"Indicador": "Grupos de duplicados identificados", "Anúncios": int(dados["duplicate_group_id"].nunique(dropna=True))},
    ])
    resumo_duplicados = resumo_frequencia(
        dados["estado_duplicado"].astype("string").fillna("sem classificação"),
        "Estado da análise de duplicados", n
    )

    # -----------------------------------------------------------------
    # 8. Guardar tabelas e gráficos
    # -----------------------------------------------------------------
    titulo("8. Exportação de resultados")

    tabelas = {
        "resumo_geral.csv": overview,
        "resumo_estados_join.csv": resumo_join,
        "resumo_bairros.csv": bairros,
        "join_por_bairro.csv": join_bairro,
        "resumo_room_type.csv": resumo_room,
        "resumo_tipologia_agrupada.csv": resumo_tipo_analise,
        "resumo_property_type.csv": resumo_property,
        "resumo_precos_geral.csv": resumo_preco_geral,
        "resumo_precos_por_tipologia.csv": resumo_preco_tipologia,
        "resumo_precos_por_bairro.csv": preco_bairro,
        "resumo_dimensao_anfitrioes.csv": host_distribution,
        "top_10_anfitrioes.csv": top10,
        "concentracao_anfitrioes.csv": host_concentration,
        "resumo_flags_operacionais.csv": resumo_flags,
        "resumo_duplicados.csv": resumo_duplicados,
    }
    for nome, tabela in tabelas.items():
        guardar_csv(tabela, nome)

    graficos = []

    # 1. Estados do join
    fig, ax = plt.subplots(figsize=(8, 4.8))
    plot_join = resumo_join.dropna(subset=["Estado do cruzamento"])
    ax.bar(plot_join["Estado do cruzamento"].astype(str), plot_join["Anúncios"])
    ax.set_title("Estado do cruzamento Airbnb–RNAL")
    ax.set_ylabel("Número de anúncios")
    ax.tick_params(axis="x", rotation=15)
    graficos.append(guardar_grafico(fig, "01_estados_join.png"))

    # 2. Bairros — top 15
    top_bairros = bairros.head(15).sort_values("anuncios", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top_bairros["Bairro"].astype(str), top_bairros["anuncios"])
    ax.set_title("Anúncios Airbnb por bairro — 15 bairros com mais anúncios")
    ax.set_xlabel("Número de anúncios")
    graficos.append(guardar_grafico(fig, "02_anuncios_por_bairro.png"))

    # 3. Tipologia
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(resumo_room["Tipologia (room_type)"].astype(str), resumo_room["Anúncios"])
    ax.set_title("Distribuição por tipologia de quarto")
    ax.set_ylabel("Número de anúncios")
    ax.tick_params(axis="x", rotation=15)
    graficos.append(guardar_grafico(fig, "03_tipologias.png"))

    # 4. Preços observados — eixo logarítmico para acomodar assimetria
    valores_preco = preco.dropna()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    if not valores_preco.empty:
        ax.hist(valores_preco[valores_preco > 0], bins=45)
        ax.set_xscale("log")
    ax.set_title("Distribuição dos preços observados (escala logarítmica)")
    ax.set_xlabel("Valor de price_num — moeda não confirmada")
    ax.set_ylabel("Número de anúncios")
    graficos.append(guardar_grafico(fig, "04_distribuicao_precos.png"))

    # 5. Carteira observada por anfitrião
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.hist(por_host["anuncios_no_dataset"], bins=35)
    ax.set_xscale("log")
    ax.set_title("Número de anúncios por anfitrião no dataset")
    ax.set_xlabel("Anúncios por anfitrião (escala logarítmica)")
    ax.set_ylabel("Número de anfitriões")
    graficos.append(guardar_grafico(fig, "05_dimensao_anfitrioes.png"))

    # -----------------------------------------------------------------
    # 9. Verificação de integridade e atualização do relatório
    # -----------------------------------------------------------------
    titulo("9. Verificação da integridade")

    if len(dados) != n:
        raise AssertionError("A análise descritiva alterou o número de linhas.")
    if not dados["id"].reset_index(drop=True).equals(ids_entrada.reset_index(drop=True)):
        raise AssertionError("A análise descritiva alterou os IDs ou a sua ordem.")

    print(f"Linhas analisadas: {n:,}")
    print(f"Colunas lidas: {len(colunas)}")
    print(f"Hosts distintos: {n_hosts:,}")
    print(f"Preços observados: {int(preco.notna().sum()):,}")
    print(f"Preços em falta: {int(preco.isna().sum()):,}")
    print(f"Ficheiros de tabela: {len(tabelas)}")
    print(f"Gráficos: {len(graficos)}")
    print("Dataset 4_ready.csv alterado: não")

    conteudo = f"""
    <p><strong>Data de execução:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    <h3>Objetivo e universo</h3>
    <p>Caracterizar os anúncios Airbnb de Lisboa presentes em
    <code>4_ready.csv</code>, descrevendo a distribuição geográfica, tipologias,
    preços, anfitriões e indicadores operacionais previamente criados.
    A análise abrange {n:,} anúncios e {n_hosts:,} anfitriões distintos.</p>
    <p>Esta etapa é exclusivamente descritiva: não altera o dataset, não elimina
    anúncios, não imputa valores e não volta a executar o cruzamento com o RNAL.</p>

    <h3>Visão geral</h3>
    {tabela_html(overview)}

    <h3>Estado do cruzamento Airbnb–RNAL</h3>
    {tabela_html(resumo_join)}
    <p>O estado <code>não encontrado</code> indica ausência de correspondência
    automática pelo identificador utilizado na etapa 3; não constitui, por si só,
    prova de inexistência de registo ou de ilegalidade. Os estados <code>isento</code>
    e <code>vazio</code> são apresentados separadamente.</p>

    <h3>Distribuição geográfica</h3>
    <p>Os bairros são ordenados pelo número de anúncios. A tabela inclui também
    o número de anfitriões distintos e a mediana de preço observado por bairro.
    Os valores de preço em falta não entram no cálculo da mediana.</p>
    {tabela_html(bairros.head(20))}
    <h4>Estado do cruzamento por bairro</h4>
    {tabela_html(join_bairro.head(20))}

    <h3>Tipologias e tipos de propriedade</h3>
    <h4>Tipologia original (room_type)</h4>
    {tabela_html(resumo_room)}
    <h4>Tipologia agrupada</h4>
    {tabela_html(resumo_tipo_analise)}
    <h4>Tipos de propriedade mais frequentes</h4>
    {tabela_html(resumo_property.head(15))}

    <h3>Distribuição dos preços</h3>
    <p>Estatísticas calculadas apenas sobre os preços observados
    ({int(preco.notna().sum()):,} anúncios). Não foi feita imputação, remoção
    de outliers ou conversão monetária. A moeda não foi confirmada; por isso,
    os valores são apresentados sem assumir euros. Os extremos permanecem
    incluídos nas estatísticas.</p>
    {tabela_html(resumo_preco_geral)}
    <h4>Preços por tipologia</h4>
    {tabela_html(resumo_preco_tipologia)}
    <h4>Preços por bairro</h4>
    {tabela_html(preco_bairro)}

    <h3>Dimensão e concentração dos anfitriões</h3>
    <p>A concentração é calculada a partir do número de anúncios de cada
    <code>host_id</code> efetivamente presente neste dataset de Lisboa.
    Não deve ser interpretada como a carteira total do anfitrião na plataforma,
    que pode incluir anúncios fora do universo analisado.</p>
    {tabela_html(host_concentration)}
    <h4>Distribuição do número de anúncios por anfitrião</h4>
    {tabela_html(host_distribution)}
    <h4>Dez anfitriões com mais anúncios observados</h4>
    {tabela_html(top10)}

    <h3>Indicadores operacionais: hotéis e duplicados</h3>
    {tabela_html(resumo_flags)}
    <h4>Estados da análise de duplicados</h4>
    {tabela_html(resumo_duplicados)}
    <p>As flags de hotel, duplicação e anúncio real são critérios operacionais
    previamente definidos nas etapas anteriores. Não equivalem a uma
    classificação jurídica nem autorizam a exclusão automática de anúncios.</p>

    <h3>Gráficos</h3>
    <ul>
      {''.join(f'<li><a href="{PASTA_RESULTADOS.name}/{html.escape(nome)}">{html.escape(nome)}</a></li>' for nome in graficos)}
    </ul>
    <p>Os gráficos são também guardados na pasta
    <code>{html.escape(PASTA_RESULTADOS.name)}</code>.</p>

    <h3>Ficheiros exportados</h3>
    <ul>
      {''.join(f'<li><code>{html.escape(nome)}</code></li>' for nome in tabelas.keys())}
      {''.join(f'<li><code>{html.escape(nome)}</code></li>' for nome in graficos)}
    </ul>

    <h3>Limitações</h3>
    <ul>
      <li>A análise é descritiva e não permite inferir causalidade.</li>
      <li>O dataset representa a recolha Airbnb usada no projeto, não necessariamente
      o universo completo ou atual de alojamentos em Lisboa.</li>
      <li>Os preços não têm moeda confirmada e os valores em falta foram mantidos.</li>
      <li>As contagens de anfitriões referem-se apenas aos anúncios presentes
      no dataset analisado.</li>
      <li>Os estados de correspondência e as flags operacionais não constituem
      conclusões jurídicas.</li>
    </ul>
    """

    adicionar_secao_relatorio("05 — Análise descritiva", conteudo)

    titulo("10. Etapa 5 concluída")
    print(f"Resultados guardados em: {PASTA_RESULTADOS}")
    print(f"Relatório atualizado: {FICHEIRO_RELATORIO}")
    print("O ficheiro 4_ready.csv foi apenas lido; não foi modificado.")


if __name__ == "__main__":
    try:
        main()
    except Exception as erro:
        print("\nERRO NA ETAPA 5 — DESCRIBE")
        print(str(erro))
        sys.exit(1)
