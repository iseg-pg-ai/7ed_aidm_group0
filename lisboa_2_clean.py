# -*- coding: utf-8 -*-
"""
lisboa_2_clean.py

ETAPA 2 — CLEAN
Projeto: Airbnb Lisboa vs. Registo Nacional de Alojamento Local (RNAL)

Entrada:
    1_loaded.csv

Saídas:
    2_clean.csv
    pipeline_report.html (secção da etapa 2 acrescentada ao relatório existente)

Princípios metodológicos:
- Não elimina qualquer anúncio.
- Não preenche nem substitui valores em falta.
- Não altera as colunas originais.
- Mantém as marcas criadas na etapa 1 e verifica a sua consistência.
- Distingue preços em falta de preços numericamente inválidos (zero/negativos).
- As datas são novamente interpretadas como datas durante o processamento e
  exportadas em formato ISO (YYYY-MM-DD).
"""

from pathlib import Path
from datetime import datetime
import html
import os
import sys

import pandas as pd


# =====================================================================
# 1. CONFIGURAÇÃO DOS CAMINHOS
# =====================================================================

PASTA = Path(
    os.environ.get(
        "AIRBNB_PROJECT_DIR",
        r"C:\Users\tamar\OneDrive\Ambiente de Trabalho\Documentos\Pós Graduação AI e Machine Learning\2. AI Data Modeling\Airbnb_Lisboa_relatorio_e_apresentacao\scripts"
    )
)

FICHEIRO_ENTRADA = PASTA / "1_loaded.csv"
FICHEIRO_SAIDA = PASTA / "2_clean.csv"
FICHEIRO_RELATORIO = PASTA / "pipeline_report.html"


# =====================================================================
# 2. FUNÇÕES GERAIS
# =====================================================================

def titulo(texto):
    """Imprime uma linha em branco e o título de secção."""
    print()
    print(f"==={texto}===")
    print()


def tabela_html(dataframe):
    """Converte um DataFrame numa tabela HTML."""
    if dataframe.empty:
        return "<p><em>Sem registos para apresentar.</em></p>"

    return dataframe.to_html(
        index=False,
        border=0,
        classes="dados",
        escape=True,
        na_rep="—"
    )


def adicionar_secao_relatorio(titulo_secao, conteudo_html):
    """Acrescenta a etapa 2 ao relatório da etapa 1 sem o substituir."""
    if not FICHEIRO_RELATORIO.exists():
        raise FileNotFoundError(
            f"Não foi encontrado {FICHEIRO_RELATORIO.name}.\n"
            "Executa primeiro lisboa_1_load.py para criar o relatório "
            "e preservar o histórico do pipeline."
        )

    texto = FICHEIRO_RELATORIO.read_text(encoding="utf-8")
    marcador = "</body>"

    if marcador not in texto:
        raise ValueError(
            "O relatório HTML existente não contém o fecho </body>. "
            "Não foi alterado para evitar danificar o histórico."
        )

    secao = (
        f"\n<section><h2>{html.escape(titulo_secao)}</h2>"
        f"{conteudo_html}</section>\n"
    )

    texto = texto.replace(marcador, secao + marcador, 1)
    FICHEIRO_RELATORIO.write_text(texto, encoding="utf-8")


def valores_em_falta(serie):
    """Conta NA e strings vazias/brancas como valores em falta."""
    if pd.api.types.is_object_dtype(serie) or pd.api.types.is_string_dtype(serie):
        texto = serie.astype("string").str.strip()
        return serie.isna() | texto.eq("").fillna(False)
    return serie.isna()


def verificar_colunas(df, colunas_obrigatorias):
    """Interrompe a execução se faltar alguma coluna necessária."""
    em_falta = [col for col in colunas_obrigatorias if col not in df.columns]
    if em_falta:
        raise KeyError(
            "O ficheiro 1_loaded.csv não contém todas as colunas necessárias: "
            + ", ".join(em_falta)
        )


def verificar_flag_existente(df, nome, esperado):
    """Compara uma marca da etapa 1 com a regra documentada, sem a sobrescrever."""
    existente = df[nome]
    if existente.isna().any():
        raise ValueError(f"A coluna {nome} contém valores em falta inesperados.")

    # O pandas lê os booleanos True/False do CSV como bool.
    existente_bool = existente.astype(bool)
    esperado_bool = esperado.fillna(False).astype(bool)
    divergencias = int((existente_bool != esperado_bool).sum())

    if divergencias:
        raise ValueError(
            f"A marca {nome} diverge da regra esperada em {divergencias:,} "
            "registos. A execução foi interrompida para não alterar "
            "silenciosamente decisões da etapa 1."
        )

    return divergencias


# =====================================================================
# 3. EXECUÇÃO DO PIPELINE — ETAPA 2
# =====================================================================

def main():

    titulo("1. Leitura de 1_loaded.csv")

    if not FICHEIRO_ENTRADA.exists():
        raise FileNotFoundError(
            f"Não foi encontrado o ficheiro de entrada:\n{FICHEIRO_ENTRADA}\n\n"
            "Executa primeiro lisboa_1_load.py."
        )

    # As datas são novamente interpretadas nesta etapa, conforme definido
    # para o pipeline. A exportação volta a guardá-las como YYYY-MM-DD.
    df = pd.read_csv(
        FICHEIRO_ENTRADA,
        encoding="utf-8-sig",
        low_memory=False,
        parse_dates=["first_review", "last_review"]
    )

    linhas_entrada = len(df)
    colunas_entrada = len(df.columns)

    print(f"Ficheiro: {FICHEIRO_ENTRADA.name}")
    print(f"Registos à entrada: {linhas_entrada:,}")
    print(f"Colunas à entrada: {colunas_entrada}")

    obrigatorias = [
        "id", "price", "price_num", "license", "first_review",
        "last_review", "bedrooms", "flag_preco", "flag_caro",
        "flag_anuncio_real", "neighbourhood_group_cleansed"
    ]
    verificar_colunas(df, obrigatorias)

    if df["id"].duplicated().any():
        n_duplicados_id = int(df["id"].duplicated(keep=False).sum())
        raise ValueError(
            f"Foram encontrados {n_duplicados_id:,} registos com IDs repetidos. "
            "A etapa 2 foi interrompida para investigar a integridade da entrada."
        )

    if not df["neighbourhood_group_cleansed"].astype("string").str.strip().str.casefold().eq("lisboa").all():
        raise ValueError(
            "Foram encontrados registos fora do concelho de Lisboa em 1_loaded.csv."
        )

    # Preservar a fotografia das colunas existentes antes de criar novas marcas.
    colunas_originais = df.columns.tolist()
    ids_originais = df["id"].copy()
    n_antes = len(df)

    # -----------------------------------------------------------------
    # 3.1 Verificação das marcas de preço já criadas na etapa 1
    # -----------------------------------------------------------------

    titulo("2. Verificação das marcas de preço da etapa 1")

    precos = pd.to_numeric(df["price_num"], errors="coerce")
    precos_validos = precos.dropna()

    if precos_validos.empty:
        raise ValueError("Não existem preços numéricos para calcular os limites IQR.")

    q1 = float(precos_validos.quantile(0.25))
    q3 = float(precos_validos.quantile(0.75))
    iqr = q3 - q1
    limite_inferior = q1 - 1.5 * iqr
    limite_superior = q3 + 1.5 * iqr

    esperado_iqr = precos.notna() & (
        (precos < limite_inferior) | (precos > limite_superior)
    )
    esperado_caro = precos.notna() & precos.gt(1000)

    verificar_flag_existente(df, "flag_preco", esperado_iqr)
    verificar_flag_existente(df, "flag_caro", esperado_caro)

    n_preco_iqr = int(df["flag_preco"].astype(bool).sum())
    n_preco_caro = int(df["flag_caro"].astype(bool).sum())

    print(f"Q1: {q1:.2f} €")
    print(f"Q3: {q3:.2f} €")
    print(f"IQR: {iqr:.2f} €")
    print(f"Limite inferior: {limite_inferior:.2f} €")
    print(f"Limite superior: {limite_superior:.2f} €")
    print(f"Preços sinalizados pelo IQR: {n_preco_iqr:,}")
    print(f"Preços superiores a 1 000 €: {n_preco_caro:,}")
    print("As marcas da etapa 1 foram verificadas e mantidas sem alteração.")

    # -----------------------------------------------------------------
    # 3.2 Distinguir preços em falta de preços inválidos
    # -----------------------------------------------------------------

    titulo("3. Identificação de preços em falta ou inválidos")

    df["flag_preco_em_falta"] = valores_em_falta(df["price"]) | precos.isna()
    df["flag_preco_invalido"] = precos.notna() & precos.le(0)

    n_preco_em_falta = int(df["flag_preco_em_falta"].sum())
    n_preco_invalido = int(df["flag_preco_invalido"].sum())

    print(f"Preços em falta: {n_preco_em_falta:,}")
    print(f"Preços iguais a zero ou negativos: {n_preco_invalido:,}")

    # -----------------------------------------------------------------
    # 3.3 Identificação de outros valores em falta
    # -----------------------------------------------------------------

    titulo("4. Identificação de outros valores em falta")

    colunas_a_verificar = {
        "license": "flag_licenca_em_falta",
        "first_review": "flag_first_review_em_falta",
        "last_review": "flag_last_review_em_falta",
        "bedrooms": "flag_bedrooms_em_falta"
    }

    resumo_faltas = []

    for coluna, nome_flag in colunas_a_verificar.items():
        df[nome_flag] = valores_em_falta(df[coluna])
        quantidade = int(df[nome_flag].sum())
        percentagem = (quantidade / linhas_entrada * 100) if linhas_entrada else 0

        resumo_faltas.append({
            "Variável original": coluna,
            "Marca criada": nome_flag,
            "Valores em falta": quantidade,
            "Percentagem (%)": round(percentagem, 2)
        })

        print(f"{coluna}: {quantidade:,} valores em falta ({percentagem:.2f}%)")

    # Marca agregada: pelo menos um dos campos analisados está em falta.
    flags_falta = [
        "flag_preco_em_falta",
        *colunas_a_verificar.values()
    ]
    df["flag_dados_em_falta"] = df[flags_falta].any(axis=1)
    n_com_faltas = int(df["flag_dados_em_falta"].sum())

    # -----------------------------------------------------------------
    # 3.4 Resumo das marcas existentes e integridade da classificação
    # -----------------------------------------------------------------

    titulo("5. Revisão das marcas de qualidade e anúncio real")

    flags_etapa1 = [
        "flag_preco", "flag_caro", "flag_parado", "flag_parado_forte",
        "flag_parado_moderado", "flag_hotel_keyword", "is_hotel",
        "flag_grupo_duplicado", "flag_duplicado_provavel",
        "flag_duplicado_incerto", "flag_anuncio_real"
    ]
    verificar_colunas(df, flags_etapa1)

    resumo_flags = []
    for coluna in flags_etapa1:
        quantidade = int(df[coluna].fillna(False).astype(bool).sum())
        resumo_flags.append({
            "Marca": coluna,
            "Registos sinalizados": quantidade,
            "Percentagem (%)": round(quantidade / linhas_entrada * 100, 2)
        })
        print(f"{coluna}: {quantidade:,}")

    # A classificação preliminar é herdada da etapa 1. Nesta etapa não se
    # redefine nem se elimina qualquer anúncio com base nessa classificação.
    n_candidatos = int(df["flag_anuncio_real"].astype(bool).sum())
    n_nao_candidatos = linhas_entrada - n_candidatos

    # -----------------------------------------------------------------
    # 3.5 Verificação final e exportação
    # -----------------------------------------------------------------

    titulo("6. Verificação final e exportação")

    novas_colunas = [col for col in df.columns if col not in colunas_originais]
    if len(df) != n_antes:
        raise AssertionError("O número de registos foi alterado durante a etapa 2.")
    if not df["id"].equals(ids_originais):
        raise AssertionError("A sequência de IDs foi alterada durante a etapa 2.")
    if df["id"].duplicated().any():
        raise AssertionError("Foram introduzidos IDs duplicados.")

    # Verifica que nenhuma coluna preexistente foi removida ou reordenada.
    if df.columns[:len(colunas_originais)].tolist() != colunas_originais:
        raise AssertionError("A ordem das colunas de entrada foi alterada.")

    df.to_csv(
        FICHEIRO_SAIDA,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d"
    )

    print(f"Registos à entrada: {n_antes:,}")
    print(f"Registos à saída: {len(df):,}")
    print(f"Novas colunas: {len(novas_colunas)}")
    print(f"Ficheiro criado: {FICHEIRO_SAIDA}")
    print("Nenhuma linha foi eliminada.")
    print("Nenhum valor em falta foi preenchido.")

    # -----------------------------------------------------------------
    # 3.6 Atualizar o relatório HTML do pipeline
    # -----------------------------------------------------------------

    titulo("7. Atualização do relatório HTML")

    tabela_faltas = pd.DataFrame(resumo_faltas)
    tabela_flags = pd.DataFrame(resumo_flags)

    resumo_execucao = pd.DataFrame([
        {"Indicador": "Registos à entrada", "Valor": f"{n_antes:,}"},
        {"Indicador": "Registos à saída", "Valor": f"{len(df):,}"},
        {"Indicador": "Linhas eliminadas", "Valor": "0"},
        {"Indicador": "Preços em falta", "Valor": f"{n_preco_em_falta:,}"},
        {"Indicador": "Preços iguais a zero ou negativos", "Valor": f"{n_preco_invalido:,}"},
        {"Indicador": "Preços sinalizados pelo IQR", "Valor": f"{n_preco_iqr:,}"},
        {"Indicador": "Preços superiores a 1 000 €", "Valor": f"{n_preco_caro:,}"},
        {"Indicador": "Anúncios classificados preliminarmente como reais", "Valor": f"{n_candidatos:,}"},
        {"Indicador": "Anúncios não classificados preliminarmente como reais", "Valor": f"{n_nao_candidatos:,}"},
        {"Indicador": "Registos com pelo menos um dos campos analisados em falta", "Valor": f"{n_com_faltas:,}"}
    ])

    conteudo = f"""
    <p><strong>Data de execução:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

    <h3>Objetivo e princípios da etapa</h3>
    <p>Esta etapa identifica problemas de qualidade e valores em falta, sem
    eliminar anúncios e sem imputar, substituir ou corrigir valores originais.
    As marcas são variáveis de apoio à análise; não constituem critérios de
    exclusão automática.</p>

    <h3>Resumo da execução</h3>
    {tabela_html(resumo_execucao)}

    <h3>Preços: critérios e interpretação</h3>
    <p><code>flag_preco</code> identifica preços fora dos limites de 1,5 × IQR.
    Os limites foram calculados a partir dos preços numéricos disponíveis:</p>
    <ul>
      <li>Q1: <strong>{q1:.2f} €</strong></li>
      <li>Q3: <strong>{q3:.2f} €</strong></li>
      <li>IQR: <strong>{iqr:.2f} €</strong></li>
      <li>Limite inferior: <strong>{limite_inferior:.2f} €</strong></li>
      <li>Limite superior: <strong>{limite_superior:.2f} €</strong></li>
    </ul>
    <p><code>flag_caro</code> identifica preços superiores a 1 000 €.
    <code>flag_preco_invalido</code> identifica valores numéricos iguais a zero
    ou negativos. Os preços em falta são assinalados separadamente por
    <code>flag_preco_em_falta</code>, porque a ausência de um valor não é um
    preço numérico inválido.</p>
    <p>As marcas <code>flag_preco</code> e <code>flag_caro</code> já tinham sido
    criadas na etapa 1. Foram recalculadas apenas para verificação; os valores
    existentes foram mantidos e a execução seria interrompida se houvesse
    divergências.</p>

    <h3>Valores em falta</h3>
    <p>Não foi feita qualquer imputação. Cada campo foi mantido como estava
    no ficheiro de entrada e foi criada uma marca própria para permitir
    análises posteriores.</p>
    {tabela_html(tabela_faltas)}

    <h3>Marcas herdadas da etapa 1</h3>
    <p>A classificação preliminar de anúncio real e as marcas de hotel,
    anúncio parado e duplicados foram preservadas. A marca <code>flag_parado</code>
    corresponde ao indício forte; <code>flag_parado_moderado</code> identifica
    o cenário de disponibilidade positiva. A exclusão analítica será aplicada
    apenas na etapa 4, mantendo aqui todos os registos.</p>
    {tabela_html(tabela_flags)}

    <h3>Novas colunas criadas na etapa 2</h3>
    {tabela_html(pd.DataFrame([
        {"Coluna": "flag_preco_em_falta", "Definição": "Preço original em falta ou sem conversão numérica."},
        {"Coluna": "flag_preco_invalido", "Definição": "Preço numérico igual a zero ou negativo."},
        {"Coluna": "flag_licenca_em_falta", "Definição": "Campo license vazio ou em falta."},
        {"Coluna": "flag_first_review_em_falta", "Definição": "Campo first_review vazio ou em falta."},
        {"Coluna": "flag_last_review_em_falta", "Definição": "Campo last_review vazio ou em falta."},
        {"Coluna": "flag_bedrooms_em_falta", "Definição": "Campo bedrooms vazio ou em falta."},
        {"Coluna": "flag_dados_em_falta", "Definição": "Pelo menos um dos campos analisados está em falta."}
    ]) )}

    <h3>Integridade dos dados</h3>
    <div class="ok">
      Foram preservados os <strong>{len(df):,} registos</strong> e a sequência
      original de IDs. Não foram eliminadas linhas, não foram preenchidos
      valores em falta e todas as colunas da entrada foram mantidas.
    </div>
    <p><strong>Ficheiro de saída:</strong> {html.escape(FICHEIRO_SAIDA.name)}</p>
    <p><strong>Novas colunas:</strong> {len(novas_colunas)} —
    {html.escape(', '.join(novas_colunas))}</p>
    """

    adicionar_secao_relatorio(
        "02 — Clean: qualidade dos dados e valores em falta",
        conteudo
    )

    print(f"Relatório atualizado: {FICHEIRO_RELATORIO}")


if __name__ == "__main__":
    try:
        main()
    except Exception as erro:
        print("\nERRO NA ETAPA 2")
        print(str(erro))
        sys.exit(1)
