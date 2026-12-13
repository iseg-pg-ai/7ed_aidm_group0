# -*- coding: utf-8 -*-
"""
lisboa_3_join.py

ETAPA 3 — JOIN
Projeto: Airbnb Lisboa vs. Registo Nacional de Alojamento Local (RNAL)

Entrada:
    2_clean.csv
    Alojamento_Local.csv

Saídas:
    3_join.csv
    pipeline_report.html (secção da etapa 3 acrescentada ao relatório existente)

Objetivo:
    Cruzar cada anúncio Airbnb com o RNAL do concelho de Lisboa através do
    identificador de licença, preservando todos os anúncios e os valores
    originais.

Princípios metodológicos:
- A coluna original `license` nunca é alterada.
- A normalização é feita numa coluna auxiliar e apenas para correspondência.
- Não são usados nomes, moradas ou coordenadas como correspondência alternativa.
- Não se aplica correspondência aproximada (fuzzy matching).
- Todos os anúncios Airbnb são mantidos, mesmo quando não têm correspondência.
- O cruzamento tem cardinalidade muitos-para-um: cada anúncio pode corresponder
  a, no máximo, um registo RNAL.
- Uma correspondência no RNAL não constitui, por si só, uma certificação da
  validade jurídica atual da licença.

Estados de `join_estado`:
    no registo       — identificador encontrado no RNAL de Lisboa.
    não encontrado   — identificador preenchido sem correspondência unívoca.
    isento           — campo de licença indica expressamente "Exempt".
    vazio            — campo de licença vazio ou em falta.

Dependências:
    pip install pandas
"""

from pathlib import Path
from datetime import datetime
import html
import os
import re
import sys
import unicodedata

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

FICHEIRO_AIRBNB = PASTA / "2_clean.csv"
FICHEIRO_RNAL = PASTA / "Alojamento_Local.csv"
FICHEIRO_SAIDA = PASTA / "3_join.csv"
FICHEIRO_RELATORIO = PASTA / "pipeline_report.html"

MARCADOR_INICIO_JOIN = "<!-- BEGIN ETAPA 3 JOIN -->"
MARCADOR_FIM_JOIN = "<!-- END ETAPA 3 JOIN -->"

COLUNAS_RNAL = [
    "NrRNAL", "Denominacao", "DataRegisto", "DataAberturaPublico",
    "Modalidade", "NrUtentes", "Endereco", "CodigoPostal",
    "LOCALIDADE", "LatLong", "FiabilidadeGeo", "DTMNFR",
    "Freguesia", "Concelho", "Distrito", "NUTSIII", "NUTSII",
    "ERT", "SeloCleanSafe", "X", "Y"
]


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
        index=False, border=0, classes="dados", escape=True, na_rep="—"
    )


def adicionar_secao_relatorio(titulo_secao, conteudo_html):
    """Acrescenta ou atualiza a etapa 3 sem duplicar secções no relatório."""
    if not FICHEIRO_RELATORIO.exists():
        raise FileNotFoundError(
            f"Não foi encontrado {FICHEIRO_RELATORIO.name}.\\n"
            "Coloca o relatório atualizado das etapas anteriores na pasta do projeto."
        )

    texto = FICHEIRO_RELATORIO.read_text(encoding="utf-8")
    marcador = "</body>"
    if marcador not in texto:
        raise ValueError(
            "O relatório HTML não contém o fecho </body>. "
            "Não foi alterado para proteger o histórico."
        )

    secao = (
        f"\\n{MARCADOR_INICIO_JOIN}\\n"
        f"<section><h2>{html.escape(titulo_secao)}</h2>"
        f"{conteudo_html}</section>\\n"
        f"{MARCADOR_FIM_JOIN}\\n"
    )

    if MARCADOR_INICIO_JOIN in texto and MARCADOR_FIM_JOIN in texto:
        inicio = texto.index(MARCADOR_INICIO_JOIN)
        fim = texto.index(MARCADOR_FIM_JOIN) + len(MARCADOR_FIM_JOIN)
        texto = texto[:inicio] + secao + texto[fim:]
    else:
        texto = texto.replace(marcador, secao + marcador, 1)

    FICHEIRO_RELATORIO.write_text(texto, encoding="utf-8")


def ler_csv(caminho, **kwargs):
    """Lê CSV com encoding explícito e mensagem de erro clara."""
    if not caminho.exists():
        raise FileNotFoundError(
            f"Não foi encontrado o ficheiro:\n{caminho}\n\n"
            "Confirma o nome do ficheiro e a pasta AIRBNB_PROJECT_DIR."
        )
    return pd.read_csv(
        caminho, encoding="utf-8-sig", low_memory=False, **kwargs
    )


def limpar_texto_identificador(valor):
    """Uniformiza Unicode e remove caracteres de controlo/invisíveis."""
    if pd.isna(valor):
        return ""
    texto = unicodedata.normalize("NFKC", str(valor))
    # Remove controlos como backspace e tabulação, que surgem em algumas
    # licenças exportadas. Os valores originais permanecem intactos.
    texto = "".join(
        c for c in texto
        if unicodedata.category(c) not in {"Cc", "Cf"}
    )
    return texto.strip().upper()


def normalizar_chave_rnal(valor):
    """
    Normaliza NrRNAL como texto numérico.
    Não usa float e não remove zeros iniciais.
    """
    texto = limpar_texto_identificador(valor)
    if not texto:
        return None, "vazio"
    if re.fullmatch(r"\d+(?:\.0+)?", texto):
        return re.sub(r"\.0+$", "", texto), "identificador_numerico_valido"
    return None, "identificador_rnal_invalido"


def normalizar_licenca_airbnb(valor):
    """
    Extrai um identificador apenas quando existe um único número distinto
    e um marcador explícito AL/A-L.

    Aceita texto explicativo antes/depois do identificador (ex.: "Registration
    Number: 12345/AL") e separadores não convencionais imediatamente antes
    de AL (ex.: 12345\\AL ou 12345&AL). A interpretação fica registada em
    license_normalization_detail.

    Não interpreta formatos ano, POL, UT, RNT/RNET/RNAVT/RNAAT sem marcador
    AL explícito, nem escolhe entre vários números distintos.
    """
    texto = limpar_texto_identificador(valor)
    if not texto:
        return None, "vazio"
    if texto == "EXEMPT":
        return None, "isento"

    # Número isolado: mesma representação canónica do RNAL.
    if re.fullmatch(r"\d+(?:\.0+)?", texto):
        return re.sub(r"\.0+$", "", texto), "identificador_numerico_valido"

    # Ponto como separador de milhares, apenas com marcador AL explícito.
    milhares = re.fullmatch(
        r"\s*(\d{1,3}(?:\.\d{3})+)\s*[/\\&]?\s*A\s*/?\s*L\s*\.?\s*",
        texto
    )
    if milhares:
        return (
            milhares.group(1).replace(".", ""),
            "identificador_al_separador_milhar"
        )

    # O marcador AL tem de estar explicitamente presente e delimitado.
    marcador_al = re.search(r"(?<![A-Z])A\s*/?\s*L(?![A-Z])", texto)
    if not marcador_al:
        return None, "formato_nao_reconhecido"

    numeros = re.findall(r"\d+", texto)
    numeros_unicos = list(dict.fromkeys(numeros))

    if not numeros_unicos:
        return None, "formato_nao_reconhecido"
    if len(numeros_unicos) > 1:
        return None, "identificador_multiplo_ou_ambiguo"

    chave = numeros_unicos[0]

    # Distinguir o formato convencional de AL, separadores não convencionais
    # e texto explicativo. Isto permite auditar exatamente a regra aplicada.
    if re.fullmatch(r"\s*\d+\s*/\s*A\s*/?\s*L\s*\.?\s*", texto):
        return chave, "identificador_al_formato_convencional"

    texto_sem_al = re.sub(
        r"(?<![A-Z])A\s*/?\s*L(?![A-Z])", " ", texto
    )
    texto_sem_numeros = re.sub(r"\d+", " ", texto_sem_al)

    if re.fullmatch(r"[\s/.,;:_\\&-]*", texto_sem_numeros):
        return chave, "identificador_al_separador_nao_convencional"

    return chave, "identificador_al_recuperado_de_texto"

def verificar_colunas(dataframe, colunas, nome):
    em_falta = [coluna for coluna in colunas if coluna not in dataframe.columns]
    if em_falta:
        raise KeyError(
            f"O dataset {nome} não contém as colunas obrigatórias: "
            + ", ".join(em_falta)
        )



# =====================================================================
# 3. EXECUÇÃO — ETAPA 3: JOIN
# =====================================================================

def main():
    titulo("1. Leitura dos dados da etapa 2 e do RNAL original")

    airbnb = ler_csv(FICHEIRO_AIRBNB, dtype={"license": "string"})
    rnal = ler_csv(FICHEIRO_RNAL, dtype={"NrRNAL": "string"})

    n_airbnb_entrada = len(airbnb)
    n_rnal_original = len(rnal)

    print(f"Airbnb de entrada: {FICHEIRO_AIRBNB.name}")
    print(f"Registos Airbnb: {n_airbnb_entrada:,}")
    print(f"RNAL de entrada: {FICHEIRO_RNAL.name}")
    print(f"Registos RNAL: {n_rnal_original:,}")

    verificar_colunas(airbnb, ["id", "license"], "Airbnb")
    verificar_colunas(rnal, ["NrRNAL", "Concelho", *COLUNAS_RNAL], "RNAL")

    if airbnb["id"].duplicated().any():
        raise ValueError("O ficheiro 2_clean.csv contém IDs Airbnb duplicados.")

    if airbnb["id"].isna().any():
        raise ValueError("O ficheiro 2_clean.csv contém IDs Airbnb vazios.")

    ids_entrada = airbnb["id"].copy()
    colunas_entrada = airbnb.columns.tolist()

    titulo("2. Seleção dos registos RNAL do concelho de Lisboa")

    mascara_lisboa = (
        rnal["Concelho"].fillna("").astype("string")
        .str.strip().str.casefold().eq("lisboa")
    )
    rnal_lisboa = rnal.loc[mascara_lisboa, COLUNAS_RNAL].copy()
    n_rnal_lisboa = len(rnal_lisboa)

    print(f"Registos RNAL antes do filtro: {n_rnal_original:,}")
    print(f"Registos RNAL de Lisboa: {n_rnal_lisboa:,}")
    print(f"Registos RNAL fora de Lisboa: {n_rnal_original - n_rnal_lisboa:,}")

    # Normalizar NrRNAL com regra canónica numérica, sem alterar o original.
    normalizados_rnal = rnal_lisboa["NrRNAL"].map(normalizar_chave_rnal)
    rnal_lisboa["NrRNAL_key_normalized"] = normalizados_rnal.map(lambda x: x[0])
    rnal_lisboa["rnal_key_status"] = normalizados_rnal.map(lambda x: x[1])

    if rnal_lisboa["NrRNAL_key_normalized"].isna().any():
        invalidos = rnal_lisboa.loc[
            rnal_lisboa["NrRNAL_key_normalized"].isna(),
            ["NrRNAL", "Endereco", "rnal_key_status"]
        ].head(10)
        n_invalidas = int(rnal_lisboa["NrRNAL_key_normalized"].isna().sum())
        raise ValueError(
            f"Existem {n_invalidas:,} identificadores NrRNAL inválidos em Lisboa. "
            "O join foi interrompido. Exemplos:\n" + invalidos.to_string(index=False)
        )

    duplicados_rnal = rnal_lisboa["NrRNAL_key_normalized"].duplicated(keep=False)
    if duplicados_rnal.any():
        exemplos = rnal_lisboa.loc[
            duplicados_rnal, ["NrRNAL", "NrRNAL_key_normalized", "Endereco"]
        ].head(10).to_string(index=False)
        raise ValueError(
            "Existem chaves RNAL duplicadas após normalização. O join foi interrompido. "
            "Exemplos:\n" + exemplos
        )

    print(
        "Chaves RNAL válidas e únicas após normalização: "
        f"{rnal_lisboa['NrRNAL_key_normalized'].nunique():,}"
    )

    titulo("3. Normalização auxiliar das licenças Airbnb")
    normalizados_airbnb = airbnb["license"].map(normalizar_licenca_airbnb)
    airbnb["license_key_normalized"] = normalizados_airbnb.map(lambda x: x[0])
    airbnb["license_normalization_detail"] = normalizados_airbnb.map(lambda x: x[1])
    airbnb["join_detalhe"] = airbnb["license_normalization_detail"].copy()

    chaves_rnal = set(rnal_lisboa["NrRNAL_key_normalized"])
    tem_chave = airbnb["license_key_normalized"].notna()
    corresponde = tem_chave & airbnb["license_key_normalized"].isin(chaves_rnal)

    airbnb["join_estado"] = "não encontrado"
    airbnb.loc[airbnb["join_detalhe"].eq("vazio"), "join_estado"] = "vazio"
    airbnb.loc[airbnb["join_detalhe"].eq("isento"), "join_estado"] = "isento"
    airbnb.loc[corresponde, "join_estado"] = "no registo"

    airbnb.loc[
        corresponde, "join_detalhe"
    ] = "correspondencia_exata_por_identificador_normalizado"
    airbnb.loc[
        tem_chave & ~corresponde, "join_detalhe"
    ] = "identificador_nao_existe_no_RNAL_Lisboa"

    # Criar tabela RNAL com prefixo para evitar colisões de nomes.
    rnal_join = rnal_lisboa.rename(
        columns={
            **{coluna: f"rnal_{coluna}" for coluna in COLUNAS_RNAL},
            "NrRNAL_key_normalized": "rnal_NrRNAL_key_normalized",
            "rnal_key_status": "rnal_key_status"
        }
    )

    # Merge pelas duas chaves normalizadas; ambas ficam auditáveis na saída.
    resultado = airbnb.merge(
        rnal_join,
        left_on="license_key_normalized",
        right_on="rnal_NrRNAL_key_normalized",
        how="left",
        validate="many_to_one",
        sort=False
    )

    # Confirmar que o merge não multiplicou nem reordenou anúncios.
    if len(resultado) != n_airbnb_entrada:
        raise AssertionError(
            "O join alterou o número de anúncios Airbnb. "
            "A execução foi interrompida."
        )
    if not resultado["id"].reset_index(drop=True).equals(
        ids_entrada.reset_index(drop=True)
    ):
        raise AssertionError("O join alterou a sequência original dos IDs Airbnb.")
    if resultado["id"].duplicated().any():
        raise AssertionError("O join introduziu IDs Airbnb duplicados.")
    if resultado["join_estado"].isna().any():
        raise AssertionError("Existem anúncios sem classificação de join.")

    # As duas chaves normalizadas permanecem na saída para auditoria.
    # license e rnal_NrRNAL originais também são preservados.

    titulo("4. Resultados do cruzamento")

    contagem = (
        resultado["join_estado"].value_counts()
        .reindex(["no registo", "não encontrado", "isento", "vazio"], fill_value=0)
    )
    resumo_estados = pd.DataFrame({
        "Estado": contagem.index,
        "Registos": contagem.values,
        "Percentagem (%)": (contagem.values / len(resultado) * 100).round(2)
    })

    n_correspondencias = int(contagem["no registo"])
    n_nao_encontrados = int(contagem["não encontrado"])
    n_isentos = int(contagem["isento"])
    n_vazios = int(contagem["vazio"])

    print(resumo_estados.to_string(index=False))
    print(f"Total de anúncios Airbnb: {len(resultado):,}")
    print(f"Correspondências RNAL: {n_correspondencias:,}")

    # Diagnóstico de não correspondências: formatos ambíguos/não reconhecidos
    # e identificadores válidos que não existem no universo RNAL de Lisboa.
    diagnostico = (
        resultado.loc[resultado["join_estado"].eq("não encontrado"), "join_detalhe"]
        .value_counts().rename_axis("Motivo").reset_index(name="Registos")
    )

    diagnostico_normalizacao = (
        resultado["license_normalization_detail"]
        .value_counts().rename_axis("Regra de normalização")
        .reset_index(name="Registos")
    )

    exemplos_nao_encontrados = (
        resultado.loc[
            resultado["join_estado"].eq("não encontrado"),
            ["license", "join_detalhe"]
        ]
        .assign(license=lambda d: d["license"].astype("string"))
        .groupby(["license", "join_detalhe"], dropna=False)
        .size().reset_index(name="Frequência")
        .sort_values("Frequência", ascending=False)
        .head(20)
    )

    titulo("5. Verificação da integridade do resultado")

    novas_colunas = [c for c in resultado.columns if c not in colunas_entrada]
    print(f"Linhas antes do join: {n_airbnb_entrada:,}")
    print(f"Linhas depois do join: {len(resultado):,}")
    print(f"Colunas à entrada: {len(colunas_entrada)}")
    print(f"Colunas à saída: {len(resultado.columns)}")
    print(f"Novas colunas: {len(novas_colunas)}")
    print("IDs duplicados à saída: 0")
    print("Coluna original 'license' preservada: True")

    resultado.to_csv(FICHEIRO_SAIDA, index=False, encoding="utf-8-sig")

    print(f"Ficheiro criado: {FICHEIRO_SAIDA}")

    titulo("6. Atualização do relatório do pipeline")

    tabela_colunas = pd.DataFrame([
        {"Coluna": "license", "Origem": "Airbnb original", "Tratamento": "Preservada sem alterações."},
        {"Coluna": "license_key_normalized", "Origem": "Derivada de license", "Tratamento": "Chave auxiliar normalizada com representação canónica numérica."},
        {"Coluna": "license_normalization_detail", "Origem": "Derivada de license", "Tratamento": "Regista se o identificador foi reconhecido como número isolado, formato AL, texto explicativo, separador não convencional ou formato não reconhecido."},
        {"Coluna": "rnal_NrRNAL_key_normalized", "Origem": "Derivada de NrRNAL", "Tratamento": "Chave auxiliar normalizada do RNAL; NrRNAL original preservado."},
        {"Coluna": "join_estado", "Origem": "Derivada do join", "Tratamento": "Classificação em quatro estados."},
        {"Coluna": "join_detalhe", "Origem": "Derivada da normalização/join", "Tratamento": "Explica a regra aplicada ou a razão da não correspondência."},
        *[
            {"Coluna": f"rnal_{c}", "Origem": "RNAL", "Tratamento": "Valor original do registo RNAL correspondente; vazio sem correspondência."}
            for c in COLUNAS_RNAL
        ]
    ])

    conteudo = f"""
    <p><strong>Data de execução:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

    <h3>Objetivo</h3>
    <p>Cruzar os anúncios Airbnb de Lisboa, provenientes de <code>2_clean.csv</code>,
    com os registos RNAL do concelho de Lisboa através do identificador de licença.
    O cruzamento é feito pelo identificador, sem recorrer a nomes, moradas,
    coordenadas ou correspondência aproximada.</p>

    <h3>Universo de dados</h3>
    <ul>
      <li>Anúncios Airbnb à entrada: <strong>{n_airbnb_entrada:,}</strong>.</li>
      <li>Registos RNAL no ficheiro original: {n_rnal_original:,}.</li>
      <li>Registos RNAL após filtro <code>Concelho == 'Lisboa'</code>: <strong>{n_rnal_lisboa:,}</strong>.</li>
      <li>Identificadores RNAL únicos no concelho: {rnal_lisboa['NrRNAL_key_normalized'].nunique():,}.</li>
    </ul>

    <h3>Normalização do identificador</h3>
    <p>Os valores originais <code>license</code> e <code>NrRNAL</code> foram preservados.
    Foram criadas as chaves auxiliares <code>license_key_normalized</code> e
    <code>rnal_NrRNAL_key_normalized</code>. Ambos os lados usam a mesma representação
    canónica: identificador numérico em texto, sem conversão para <code>float</code>
    e preservando zeros iniciais. No Airbnb são aceites números isolados e números
    associados explicitamente a <code>AL</code>/<code>A/L</code>. Quando existe um
    único número e o marcador AL é explícito, também se recupera o identificador
    de texto explicativo (por exemplo, "Registration Number: 12345/AL") e de
    separadores não convencionais (por exemplo, <code>12345\\AL</code>).
    Cada regra fica documentada em <code>license_normalization_detail</code>.</p>
    <p>Não são inferidos identificadores a partir de formatos com ano, códigos
    POL/UT/RNT/RNET/RNAVT/RNAAT sem marcador AL explícito, ou campos com vários
    números distintos. Antes do join, foi validado que todas as chaves RNAL de
    Lisboa são válidas e únicas após normalização. Se existirem chaves inválidas
    ou duplicadas, a execução é interrompida.</p>

    <h3>Definição dos estados</h3>
    <ul>
      <li><strong>no registo:</strong> a chave normalizada existe no RNAL filtrado para Lisboa.</li>
      <li><strong>não encontrado:</strong> existe texto no campo de licença, mas não foi obtida uma correspondência unívoca no RNAL de Lisboa.</li>
      <li><strong>isento:</strong> o campo contém expressamente <code>Exempt</code>.</li>
      <li><strong>vazio:</strong> o campo de licença está vazio ou em falta.</li>
    </ul>
    {tabela_html(resumo_estados)}

    <h3>Diagnóstico da normalização</h3>
    {tabela_html(diagnostico_normalizacao)}

    <h3>Diagnóstico dos anúncios sem correspondência</h3>
    {tabela_html(diagnostico)}
    <p>Os formatos ambíguos e não reconhecidos são mantidos no dataset.
    A sua classificação como <code>não encontrado</code> significa apenas
    que o procedimento automático não encontrou uma correspondência unívoca;
    não demonstra inexistência de registo legal.</p>
    <h4>Exemplos mais frequentes</h4>
    {tabela_html(exemplos_nao_encontrados)}

    <h3>Campos RNAL acrescentados</h3>
    <p>Os campos do RNAL foram acrescentados com o prefixo <code>rnal_</code>,
    evitando sobrescrever as colunas Airbnb. Incluem identificador, datas,
    modalidade, capacidade, morada, localização administrativa e coordenadas.</p>
    {tabela_html(tabela_colunas)}

    <h3>Validação da cardinalidade e integridade</h3>
    <ul>
      <li>Linhas Airbnb antes do join: {n_airbnb_entrada:,}.</li>
      <li>Linhas Airbnb depois do join: <strong>{len(resultado):,}</strong>.</li>
      <li>Linhas eliminadas: 0.</li>
      <li>IDs Airbnb duplicados à saída: 0.</li>
      <li>Coluna original <code>license</code> preservada: sim.</li>
      <li>Cardinalidade validada: muitos-para-um (<code>many_to_one</code>).</li>
    </ul>

    <div class="aviso">
      Uma correspondência significa que o identificador do anúncio foi encontrado
      no ficheiro RNAL de Lisboa usado nesta análise. Não certifica, por si só,
      a validade jurídica atual, a situação à data de recolha do Airbnb ou a
      correspondência física inequívoca entre anúncio e alojamento. Da mesma
      forma, <code>não encontrado</code> não equivale automaticamente a ilegalidade.
    </div>
    <p><strong>Ficheiro de saída:</strong> {html.escape(FICHEIRO_SAIDA.name)}</p>
    <p><strong>Novas colunas:</strong> {len(novas_colunas)} — {html.escape(', '.join(novas_colunas))}</p>
    """

    adicionar_secao_relatorio("03 — Join: cruzamento Airbnb–RNAL", conteudo)
    print(f"Relatório atualizado: {FICHEIRO_RELATORIO}")

    titulo("7. Etapa 3 concluída")
    print("O ficheiro 3_join.csv está pronto para a etapa 4 — transform.")
    print("Todos os anúncios Airbnb foram preservados.")


if __name__ == "__main__":
    try:
        main()
    except Exception as erro:
        print("\nERRO NA ETAPA 3 — JOIN")
        print(str(erro))
        sys.exit(1)
