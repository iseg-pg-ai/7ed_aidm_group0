# -*- coding: utf-8 -*-
"""
lisboa_7_data_modeling.py

ETAPA 7 — CODIFICAÇÃO E ESCALONAMENTO EXPLORATÓRIO

Entrada: 4_ready.csv (universo analítico ativo e sem hotéis/hostels)
Saídas principais:
- resultados_lisboa_7/7_modeling_base.csv (cópia sem transformações)
- resultados_lisboa_7/7_modeling_encoded_exploratory.csv
- tabelas de mapeamento, missingness e catálogo de transformações
- preprocessing_template.py (pipeline para futuro treino, com fit apenas no treino)
- atualização do pipeline_report.html

Não seleciona variável-alvo, não divide treino/teste e não treina modelos.
As transformações executadas nesta etapa são demonstrativas/exploratórias.
Para avaliação preditiva, os transformadores devem ser ajustados apenas no
conjunto de treino, depois de definida a variável-alvo e as features.
"""
from pathlib import Path
from datetime import datetime
import hashlib
import html
import os
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

PASTA = Path(r"C:\Users\tamar\OneDrive\Ambiente de Trabalho\Documentos\Pós Graduação AI e Machine Learning\2. AI Data Modeling\Airbnb_Lisboa_relatorio_e_apresentacao\scripts")
FICHEIRO_ENTRADA = PASTA / "4_ready.csv"
FICHEIRO_RELATORIO = PASTA / "pipeline_report.html"
PASTA_RESULTADOS = PASTA / "resultados_lisboa_7"
MARCADOR_INICIO = "<!-- BEGIN ETAPA 7 DATA MODELING -->"
MARCADOR_FIM = "<!-- END ETAPA 7 DATA MODELING -->"


def titulo(texto):
    print(f"\n==={texto}===\n")


def hash_ficheiro(caminho):
    sha = hashlib.sha256()
    with caminho.open("rb") as f:
        for bloco in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(bloco)
    return sha.hexdigest()


def tabela_html(df, max_linhas=80):
    if df.empty:
        return "<p><em>Sem registos.</em></p>"
    return df.head(max_linhas).to_html(index=False, border=0, classes="dados", escape=True, na_rep="—")


def guardar_csv(df, nome):
    caminho = PASTA_RESULTADOS / nome
    df.to_csv(caminho, index=False, encoding="utf-8-sig")
    return caminho


def adicionar_secao_relatorio(conteudo):
    if not FICHEIRO_RELATORIO.exists():
        raise FileNotFoundError(f"Relatório não encontrado: {FICHEIRO_RELATORIO}")
    texto = FICHEIRO_RELATORIO.read_text(encoding="utf-8")
    if "</body>" not in texto:
        raise ValueError("Relatório sem </body>.")
    inicio, fim = MARCADOR_INICIO in texto, MARCADOR_FIM in texto
    if inicio != fim:
        raise ValueError("Marcadores incompletos da etapa 7; relatório não alterado.")
    secao = f"\n{MARCADOR_INICIO}\n<section><h2>Etapa 7 — Codificação e escalonamento para Data Modeling</h2>{conteudo}</section>\n{MARCADOR_FIM}\n"
    if inicio:
        i = texto.index(MARCADOR_INICIO)
        j = texto.index(MARCADOR_FIM) + len(MARCADOR_FIM)
        texto = texto[:i] + secao + texto[j:]
    else:
        texto = texto.replace("</body>", secao + "</body>", 1)
    FICHEIRO_RELATORIO.write_text(texto, encoding="utf-8")


def exportar_template():
    codigo = r'''# Template para futuro objetivo de Machine Learning.
# Definir target e features antes de utilizar.
# Fazer train_test_split antes de chamar fit; nunca ajustar transformadores
# usando simultaneamente treino e teste.
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder

NUMERICAS = ["accommodates", "bedrooms", "availability_365",
             "number_of_reviews", "calculated_host_listings_count", "price_num"]
NOMINAIS = ["room_type", "neighbourhood_cleansed"]
ORDINAIS = ["host_listing_band"]
ORDEM_CARTEIRA = [["1 anúncio", "2–5 anúncios", "6–20 anúncios", ">20 anúncios"]]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ("scaler", MinMaxScaler())
])
nominal_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="Desconhecido")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])
ordinal_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="sem informação")),
    ("ordinal", OrdinalEncoder(categories=ORDEM_CARTEIRA,
                                handle_unknown="use_encoded_value", unknown_value=-1))
])
preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, NUMERICAS),
    ("nominal", nominal_pipeline, NOMINAIS),
    ("ordinal", ordinal_pipeline, ORDINAIS)
], remainder="drop")

# Exemplo (não executar sem definir o objetivo):
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestRegressor
# df = pd.read_csv("4_ready.csv")
# target = "DEFINIR_TARGET"
# features = [c for c in NUMERICAS + NOMINAIS + ORDINAIS if c != target]
# X_train, X_test, y_train, y_test = train_test_split(
#     df[features], df[target], test_size=0.2, random_state=42)
# modelo = Pipeline([("preprocess", preprocessor),
#                    ("model", RandomForestRegressor(random_state=42))])
# modelo.fit(X_train, y_train)
'''
    caminho = PASTA_RESULTADOS / "preprocessing_template.py"
    caminho.write_text(codigo, encoding="utf-8")
    return caminho


def main():
    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    titulo("ETAPA 7 — CODIFICAÇÃO E ESCALONAMENTO")
    hash_antes = hash_ficheiro(FICHEIRO_ENTRADA)
    df = pd.read_csv(FICHEIRO_ENTRADA, encoding="utf-8-sig", low_memory=False,
                     dtype={"id": "string", "host_id": "string"})
    n, p = df.shape
    print(f"Base analítica: {n:,} linhas × {p} colunas")
    if "flag_incluido_universo_analitico" in df and not df["flag_incluido_universo_analitico"].fillna(False).all():
        raise ValueError("4_ready.csv contém anúncios que não cumprem os filtros analíticos.")

    # Base neutra sem transformações.
    base_path = guardar_csv(df, "7_modeling_base.csv")

    # 1) Label/ordinal encoding: a dimensão da carteira tem uma ordem natural.
    ordem_carteira = {
        "1 anúncio": 0,
        "2–5 anúncios": 1,
        "6–20 anúncios": 2,
        ">20 anúncios": 3,
    }
    label = df["host_listing_band"].map(ordem_carteira).astype("Int64")
    label_df = pd.DataFrame({"id": df["id"], "host_listing_band": df["host_listing_band"],
                             "host_listing_band_label_encoded": label})
    guardar_csv(label_df, "01_label_encoding_host_band.csv")

    # 2) One-hot encoding: room_type e freguesia são categorias nominais.
    # Não existe uma ordem natural entre as respetivas categorias.
    nominal_cols = ["room_type", "neighbourhood_cleansed"]
    nominal = df[nominal_cols].astype("string").fillna("Desconhecido")
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.int8)
    encoded_array = ohe.fit_transform(nominal)
    ohe_names = ohe.get_feature_names_out(nominal_cols)
    ohe_df = pd.DataFrame(encoded_array, columns=ohe_names, index=df.index)
    ohe_df.insert(0, "id", df["id"].astype("string"))
    guardar_csv(ohe_df, "02_one_hot_encoding.csv")

    # 3) Min-Max scaling: variáveis quantitativas com unidades/escalas distintas.
    # Mediana é usada apenas para viabilizar a demonstração nas colunas com missing.
    numeric_cols = ["accommodates", "bedrooms", "availability_365",
                    "number_of_reviews", "calculated_host_listings_count", "price_num"]
    numeric = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    imputer = SimpleImputer(strategy="median", add_indicator=True)
    numeric_imputed = imputer.fit_transform(numeric)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(numeric_imputed)
    missing_names = []
    if hasattr(imputer, "indicator_") and imputer.indicator_ is not None:
        missing_names = [f"missing_indicator_{numeric_cols[i]}" for i in imputer.indicator_.features_]
    scaled_names = numeric_cols + missing_names
    scaled_df = pd.DataFrame(scaled, columns=[f"{c}_minmax" for c in scaled_names], index=df.index)
    scaled_df.insert(0, "id", df["id"].astype("string"))
    guardar_csv(scaled_df, "03_minmax_scaling.csv")

    # Dataset de representação exploratória, não é X definitivo de qualquer target.
    encoded = pd.concat([
        df[["id"]].reset_index(drop=True),
        label_df[["host_listing_band_label_encoded"]].reset_index(drop=True),
        ohe_df.drop(columns="id").reset_index(drop=True),
        scaled_df.drop(columns="id").reset_index(drop=True),
    ], axis=1)
    encoded_path = guardar_csv(encoded, "7_modeling_encoded_exploratory.csv")

    mapping = pd.DataFrame([
        {"Variável": "host_listing_band", "Categoria": k, "Código": v,
         "Justificação": "Categoria ordinal; a ordem representa aumento da dimensão da carteira."}
        for k, v in ordem_carteira.items()
    ])
    guardar_csv(mapping, "04_label_encoding_mapping.csv")

    imputation = pd.DataFrame({
        "Variável numérica": numeric_cols,
        "Mediana usada na demonstração": [float(x) for x in imputer.statistics_[:len(numeric_cols)]],
        "Valores em falta na base": [int(numeric[c].isna().sum()) for c in numeric_cols],
    })
    guardar_csv(imputation, "05_imputacao_auxiliar_scaling.csv")

    decisions = pd.DataFrame([
        {"Técnica": "Label/ordinal encoding", "Variáveis": "host_listing_band", "Aplicada": "Sim",
         "Justificação": "As classes 1, 2–5, 6–20 e >20 anúncios têm ordem natural; o mapeamento é explícito."},
        {"Técnica": "One-hot encoding", "Variáveis": "room_type; neighbourhood_cleansed", "Aplicada": "Sim",
         "Justificação": "São categorias nominais sem ordem natural; cria indicadores binários sem impor hierarquia."},
        {"Técnica": "Min-Max scaling", "Variáveis": ", ".join(numeric_cols), "Aplicada": "Sim",
         "Justificação": "Coloca medidas em escala [0,1], útil para algoritmos sensíveis à escala."},
        {"Técnica": "Label encoding de categorias nominais", "Variáveis": "Não aplicada", "Aplicada": "Não",
         "Justificação": "Criaria uma ordem artificial entre categorias sem hierarquia."},
        {"Técnica": "One-hot de IDs e texto livre", "Variáveis": "id; host_id; name; license", "Aplicada": "Não",
         "Justificação": "Identificadores/texto livre não são categorias de baixa cardinalidade adequadas a este encoding geral."},
        {"Técnica": "One-hot de property_type", "Variáveis": "property_type", "Aplicada": "Não nesta representação geral",
         "Justificação": "Tem mais categorias e níveis pouco frequentes; a eventual agregação de níveis raros deve ser decidida em função do objetivo."},
    ])
    guardar_csv(decisions, "06_transformations_decisions.csv")

    missing_profile = pd.DataFrame({
        "Variável": df.columns,
        "Valores em falta": [int(df[c].isna().sum()) for c in df.columns],
        "Percentagem em falta (%)": [round(float(df[c].isna().mean()*100), 2) for c in df.columns],
    }).sort_values("Valores em falta", ascending=False)
    guardar_csv(missing_profile, "07_missingness_profile_active.csv")

    template_path = exportar_template()
    hash_depois = hash_ficheiro(FICHEIRO_ENTRADA)
    if hash_antes != hash_depois:
        raise RuntimeError("O hash de 4_ready.csv mudou durante a etapa 7.")
    if len(encoded) != n or encoded["id"].astype("string").tolist() != df["id"].astype("string").tolist():
        raise RuntimeError("A base codificada não preservou as linhas/IDs e respetiva ordem.")

    resumo = pd.DataFrame([
        {"Indicador": "Anúncios na base analítica", "Valor": n},
        {"Indicador": "Variáveis na base original", "Valor": p},
        {"Indicador": "Variáveis na base codificada exploratória (incluindo id)", "Valor": encoded.shape[1]},
        {"Indicador": "Colunas one-hot criadas", "Valor": len(ohe_names)},
        {"Indicador": "Variáveis Min-Max escaladas", "Valor": len(scaled_names)},
        {"Indicador": "Categorias ordinais codificadas", "Valor": len(ordem_carteira)},
        {"Indicador": "Modelos treinados", "Valor": 0},
        {"Indicador": "Variável-alvo selecionada", "Valor": "Não"},
    ])
    guardar_csv(resumo, "00_stage7_summary.csv")

    conteudo = f"""
    <h3>Objetivo e âmbito</h3>
    <p>A etapa aplica codificações e escalonamento a uma representação exploratória do universo analítico ativo.\n    Não seleciona uma variável-alvo, não divide treino/teste e não treina modelos.\n    A base original da etapa 4 permanece inalterada.</p>
    <h3>Dimensões e integridade</h3>
    {tabela_html(resumo)}
    <p>O hash SHA-256 de <code>4_ready.csv</code> foi preservado.\n    <code>7_modeling_base.csv</code> é uma cópia sem transformações;\n    <code>7_modeling_encoded_exploratory.csv</code> é uma representação transformada e exploratória.</p>
    <h3>Label / ordinal encoding</h3>
    <p>Aplicado a <code>host_listing_band</code>, porque as classes têm uma ordem natural: 1 anúncio, 2–5, 6–20 e &gt;20.\n    O mapeamento explícito evita depender de ordenação alfabética.</p>
    {tabela_html(mapping)}
    <h3>One-hot encoding</h3>
    <p>Aplicado a <code>room_type</code> e <code>neighbourhood_cleansed</code>. São variáveis nominais:\n    nenhuma categoria é maior ou menor do que outra. O one-hot cria uma coluna binária por categoria.</p>
    <p>Foram criadas {len(ohe_names)} colunas indicadoras. IDs, nomes e licenças não foram codificados porque são identificadores ou texto livre, não categorias gerais adequadas a este tratamento.</p>
    <h3>Min-Max scaling</h3>
    <p>Aplicado a {len(scaled_names)} colunas derivadas de <code>{', '.join(numeric_cols)}</code>.\n    Cada variável numérica é convertida para a escala [0,1] usando os mínimos e máximos observados nesta base.</p>
    <p>Para viabilizar a demonstração, os valores em falta nas variáveis numéricas foram substituídos pela mediana da respetiva coluna antes do scaling.\n    As colunas originais em <code>7_modeling_base.csv</code> não foram alteradas. Os valores de mediana e contagens de missingness estão em <code>05_imputacao_auxiliar_scaling.csv</code>.</p>
    {tabela_html(imputation)}
    <h3>Decisões de transformação</h3>
    {tabela_html(decisions)}
    <h3>Limitação essencial — evitar data leakage</h3>
    <p>As transformações desta etapa foram ajustadas à base completa apenas para demonstrar os métodos e produzir uma matriz exploratória.\n    <strong>Esta matriz não deve ser usada para avaliar modelos preditivos.</strong> Quando o target for definido,\n    deve ser feita a divisão treino/teste primeiro e o imputador, scaler e encoder devem ser ajustados apenas no treino,\n    dentro de um Pipeline/ColumnTransformer. A seleção de variáveis também depende do target: por exemplo,\n    <code>price_num</code> não pode ser preditor quando o próprio preço for a variável-alvo.</p>
    <h3>Ficheiros produzidos</h3>
    <ul>
      <li><code>7_modeling_base.csv</code> — cópia original sem transformações.</li>
      <li><code>7_modeling_encoded_exploratory.csv</code> — matriz exploratória com label/ordinal, one-hot e Min-Max.</li>
      <li><code>01_label_encoding_host_band.csv</code> e <code>04_label_encoding_mapping.csv</code> — codificação e mapeamento.</li>
      <li><code>02_one_hot_encoding.csv</code> — variáveis one-hot.</li>
      <li><code>03_minmax_scaling.csv</code> — variáveis escaladas.</li>
      <li><code>05_imputacao_auxiliar_scaling.csv</code> — medianas usadas apenas na demonstração.</li>
      <li><code>06_transformations_decisions.csv</code> — justificação das escolhas.</li>
      <li><code>preprocessing_template.py</code> — template para treino futuro sem leakage.</li>
    </ul>
    <p><strong>Executado:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}.</p>
    """
    adicionar_secao_relatorio(conteudo)
    print(f"Base: {base_path}")
    print(f"Base codificada: {encoded_path}")
    print(f"Template: {template_path}")
    print("Modelos treinados: 0; target selecionado: não")
    print("Etapa 7 concluída.")


if __name__ == "__main__":
    main()
