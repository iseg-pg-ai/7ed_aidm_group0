# Airbnb Lisboa e o Registo Nacional de Alojamento Local

Grupo 0 · AI Data Modeling (7.ª edição)

Cruzámos os anúncios do Airbnb em Lisboa com o Registo Nacional de Alojamento Local (RNAL) para ver se a licença de um anúncio aparece no registo mais vezes, ou menos, conforme o anfitrião tem uma casa só ou muitas.

## Os dados

Os dados não estão no GitHub: são grandes e vêm dos sites de origem. Estão na Drive do grupo.

| Ficheiro | O que é | Data dos dados |
|---|---|---|
| `listings.csv.gz` | Os anúncios do Airbnb da zona de Lisboa, do Inside Airbnb | recolhidos de 19 a 22 set 2026 |
| `Alojamento_Local.csv` | O RNAL do país todo, dos dados abertos do Turismo de Portugal | descarregado a 3 dez 2026 |

Criem uma pasta `data` ao lado dos scripts e ponham lá os dois ficheiros, com estes nomes exatos. O `listings.csv.gz` não se descomprime: o pandas lê-o assim.

```
7ed_aidm_group0/
├── run_all.py
├── lisboa_1_load.py … lisboa_6_compare.py
└── data/
    ├── listings.csv.gz
    └── Alojamento_Local.csv
```

## Como correr

Precisa de Python 3.12 ou mais recente e destas bibliotecas:

```
pip install pandas numpy matplotlib scipy scikit-learn
```

Depois, na pasta do projeto:

```
python3 run_all.py              # corre os scripts 1 a 4 e reconstrói data/4_ready.csv
python3 lisboa_5_describe.py    # números e gráficos de uma coluna de cada vez
python3 lisboa_6_compare.py     # números e gráficos que comparam grupos
```

Os gráficos ficam gravados em `data/figuras`.

## Os scripts, por ordem

Os scripts 1 a 4 constroem uma só tabela: cada um lê o CSV do anterior, acrescenta colunas e grava o seguinte. Nenhuma linha é apagada: os anúncios em dúvida ficam marcados numa coluna. Os scripts 5 e 6 só leem a tabela final.

| Script | Lê | Grava | O que faz |
|---|---|---|---|
| `lisboa_1_load.py` | os dois ficheiros originais | `1_loaded.csv` (17 153 × 21) | Fica só com os anúncios do concelho de Lisboa e passa o preço a número |
| `lisboa_2_clean.py` | `1_loaded.csv` | `2_clean.csv` (17 153 × 31) | Marca hotéis, duplicados, anúncios inativos e preços fora do normal |
| `lisboa_3_join.py` | `2_clean.csv` e o RNAL | `3_joined.csv` (17 153 × 44) | Lê o número da licença e junta cada anúncio ao RNAL. Cada anúncio fica com um estado: no registo, isento, não encontrado ou vazio |
| `lisboa_4_transform.py` | `3_joined.csv` | `4_ready.csv` (17 153 × 52) | Conta os anúncios de cada anfitrião e corta-os em faixas, compara a capacidade com a registada, codifica categorias e põe o preço numa escala comum |
| `lisboa_5_describe.py` | `4_ready.csv` | gráficos | Descreve o preço e as categorias, uma coluna de cada vez |
| `lisboa_6_compare.py` | `4_ready.csv` | gráficos | Compara o estado da licença entre faixas de anfitrião, freguesias e tipos de alojamento |

## O grupo

Leonardo Cunha · Sónia Leandro · Tamára Branco · William Lemes
