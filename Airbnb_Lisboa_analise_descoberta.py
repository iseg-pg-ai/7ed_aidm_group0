# -*- coding: utf-8 -*-
"""Análise exploratória de descoberta — Airbnb Lisboa × RNAL.

Entradas: 4_ready.csv (obrigatório) e 3_join.csv (recomendado).
Saídas: analise_descoberta_lisboa.html e resultados_analise_descoberta/*.csv.
Dependências: pip install pandas numpy matplotlib
Execução: python Airbnb_Lisboa_analise_descoberta.py --pasta "C:\\...\\Airbnb"
"""
from __future__ import annotations
import argparse, base64, html, io, os, re, warnings
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def args_parse():
    p=argparse.ArgumentParser(description="Airbnb Lisboa × RNAL — análise exploratória")
    p.add_argument("--pasta",default=os.environ.get("AIRBNB_PROJECT_DIR",str(Path(__file__).resolve().parent)))
    p.add_argument("--sem-3-join",action="store_true",help="Não analisar 3_join.csv")
    return p.parse_args()

def read_csv(path):
    if not path.exists(): raise FileNotFoundError(f"Ficheiro não encontrado: {path}")
    return pd.read_csv(path,encoding="utf-8-sig",low_memory=False,
        dtype={"id":"string","host_id":"string","license":"string","license_key_normalized":"string","license_key_rnal":"string","rnal_NrRNAL":"string","rnal_NrRNAL_key_normalized":"string"})

def num(df,col): return pd.to_numeric(df[col],errors="coerce") if col in df else pd.Series(np.nan,index=df.index)
def cat(s): return s.astype("string").fillna("Sem informação").replace("","Sem informação")
def pct(a,b): return 100*a/b if b else np.nan
def fmt(x):
    try: return f"{int(x):,}".replace(",",".")
    except Exception: return "—"
def save(df,out,name): df.to_csv(out/name,index=False,encoding="utf-8-sig")
def table(df,n=30):
    if df is None or df.empty: return '<p class="muted">Sem observações suficientes.</p>'
    return df.head(n).to_html(index=False,border=0,classes="tbl",escape=True,na_rep="—")
def chart(series,title):
    s=series.dropna().head(15)
    fig,ax=plt.subplots(figsize=(9,max(4,.34*len(s)+1)))
    ax.barh(s.index.astype(str)[::-1],s.values[::-1]); ax.set_title(title); ax.set_xlabel("Anúncios")
    ax.grid(axis="x",alpha=.2); fig.tight_layout()
    b=io.BytesIO(); fig.savefig(b,format="png",dpi=145,bbox_inches="tight"); plt.close(fig)
    return base64.b64encode(b.getvalue()).decode()

def main():
    a=args_parse(); folder=Path(a.pasta).expanduser().resolve(); out=folder/"resultados_analise_descoberta"; out.mkdir(exist_ok=True)
    fready=folder/"4_ready.csv"; fjoin=folder/"3_join.csv"; report=folder/"analise_descoberta_lisboa.html"
    df=read_csv(fready)
    if df.empty or "id" not in df: raise ValueError("4_ready.csv vazio ou sem coluna id.")
    if df.id.isna().any() or df.id.duplicated().any(): raise ValueError("IDs vazios/duplicados em 4_ready.csv; validar pipeline.")
    df["_price"]=num(df,"price_num"); df["_price"]=df["_price"].fillna(num(df,"price"))
    df["_capacity"]=num(df,"accommodates")
    df["_capacity_diff"]=num(df,"capacity_difference_airbnb_minus_rnal")
    df["_days_diff"]=num(df,"days_first_review_minus_rnal_registration")
    valid_price=df._price.gt(0)&df._price.notna()
    sections=[]
    summary=pd.DataFrame([
      ["Anúncios no universo analítico",len(df)],
      ["Anfitriões distintos",df.host_id.nunique() if "host_id" in df else np.nan],
      ["Bairros/zonas",df.neighbourhood_cleansed.nunique() if "neighbourhood_cleansed" in df else np.nan],
      ["Preços observados",int(valid_price.sum())],
      ["Preços em falta/inválidos",int((~valid_price).sum())],
      ["Capacidade Airbnb superior ao RNAL",int(df.capacity_comparison.eq("Airbnb superior ao RNAL").sum()) if "capacity_comparison" in df else np.nan],
      ["Primeira review anterior ao registo",int(df.temporal_comparison.eq("primeira_review_anterior_ao_registo").sum()) if "temporal_comparison" in df else np.nan],
      ["Sem correspondência automática",int(df.join_estado.eq("não encontrado").sum()) if "join_estado" in df else np.nan]],columns=["Indicador","Valor"])
    save(summary,out,"resumo_global.csv")
    sections.append(f'<section><h2>1. Universo e enquadramento</h2><p>Fonte: <code>4_ready.csv</code>, com {fmt(len(df))} anúncios e {fmt(len(df.columns))} colunas. O dataset não é alterado.</p>{table(summary)}</section>')

    # Licenças: 3_join preserva o universo anterior às exclusões analíticas.
    license_tabs={}; license_img=None
    join=None
    if not a.sem_3_join and fjoin.exists(): join=read_csv(fjoin)
    elif not a.sem_3_join: warnings.warn("3_join.csv não encontrado; análise de licenças limitada ao 4_ready.csv."); join=df.copy()
    if join is not None and "license" in join:
        raw=join.license.astype("string")
        detail=cat(join.license_normalization_detail) if "license_normalization_detail" in join else pd.Series("Sem detalhe",index=join.index)
        status=cat(join.join_estado) if "join_estado" in join else pd.Series("Sem estado",index=join.index)
        normcol=next((c for c in ["license_key_normalized","license_key_rnal"] if c in join),None)
        norm=join[normcol].astype("string") if normcol else pd.Series(pd.NA,index=join.index,dtype="string")
        filled=raw.notna()&raw.str.strip().ne("")
        license_tabs["Resumo da limpeza"]=pd.DataFrame([
          ["Anúncios no ficheiro de JOIN",len(join)],["Licença original preenchida",int(filled.sum())],
          ["Chave normalizada disponível",int(norm.notna().sum())],
          ["Correspondência no RNAL",int(status.eq("no registo").sum())],
          ["Sem correspondência automática",int(status.eq("não encontrado").sum())],
          ["Isento declarado",int(status.eq("isento").sum())],["Campo vazio",int(status.eq("vazio").sum())],
          ["Escritas originais distintas",int(raw.nunique())],["Chaves normalizadas distintas",int(norm.nunique())]],columns=["Indicador","Valor"])
        detail_status=pd.DataFrame({"Regra de normalização":detail,"Estado JOIN":status})
        license_tabs["Regras por resultado"]=detail_status.groupby(["Regra de normalização","Estado JOIN"],dropna=False).size().reset_index(name="Anúncios").sort_values("Anúncios",ascending=False)
        license_tabs["Matriz regra × estado"]=pd.crosstab(detail,status).reset_index()
        if norm.notna().any():
            repeated=pd.DataFrame({"Chave normalizada":norm,"Licença original":raw,"Estado JOIN":status}).dropna(subset=["Chave normalizada"])
            repeated=repeated.groupby("Chave normalizada").agg(anuncios=("Chave normalizada","size"),variantes_originais=("Licença original","nunique"),estados=("Estado JOIN",lambda x:" | ".join(sorted(set(x.astype(str)))))).reset_index()
            repeated=repeated[(repeated.anuncios>1)|(repeated.variantes_originais>1)].sort_values(["anuncios","variantes_originais"],ascending=False)
            license_tabs["Chaves repetidas pós-normalização"]=repeated
        for name,tab in license_tabs.items(): save(tab,out,"licencas_"+re.sub(r"\W+","_",name.lower()).strip("_")+".csv")
        license_img=chart(license_tabs["Regras por resultado"].groupby("Regra de normalização")["Anúncios"].sum().sort_values(ascending=False),"Frequência das regras de normalização")
        sections.append(f'<section><h2>2. As licenças: da escrita original à chave de correspondência</h2><p>Aqui o objetivo é perceber que formatos foram reconhecidos, quais foram recuperados pela normalização e quais permaneceram sem correspondência. A correspondência automática não certifica validade jurídica; a ausência de match não prova inexistência de registo.</p><h3>Resumo do processo</h3>{table(license_tabs["Resumo da limpeza"])}<h3>Regras de normalização por resultado</h3>{table(license_tabs["Regras por resultado"],40)}<h3>Chaves repetidas após normalização</h3>{table(license_tabs.get("Chaves repetidas pós-normalização"),40)}<img class="chart" src="data:image/png;base64,{license_img}" alt="Frequência das regras de normalização"><p class="note">Inspecionar especialmente os formatos que geram chave normalizada mas não encontram RNAL, e as diferentes escritas originais que convergem para a mesma chave.</p></section>')
    else: sections.append('<section><h2>2. Limpeza das licenças</h2><p>Sem 3_join.csv: esta secção não pode reconstruir integralmente o processo anterior às exclusões analíticas.</p></section>')

    # Preços atípicos dentro de cada bairro × tipologia.
    priced=df.loc[valid_price].copy(); groups=[c for c in ["room_type","neighbourhood_cleansed"] if c in priced]
    price_anoms=pd.DataFrame(); price_profiles=pd.DataFrame()
    if groups:
        gp=priced.groupby(groups,dropna=False)._price
        q1=gp.transform(lambda x:x.quantile(.25)); q3=gp.transform(lambda x:x.quantile(.75)); iqr=q3-q1
        priced["_flag_outlier_segmento"]=(priced._price<q1-1.5*iqr)|(priced._price>q3+1.5*iqr)
        cols=[c for c in ["id","name","host_name","neighbourhood_cleansed","room_type","_price","_capacity","license","join_estado"] if c in priced]
        price_anoms=priced.loc[priced._flag_outlier_segmento,cols].rename(columns={"_price":"Preço fonte","_capacity":"Capacidade Airbnb"}).sort_values("Preço fonte",ascending=False)
        price_profiles=priced.groupby(groups,dropna=False).agg(anuncios=("id","size"),preco_mediano=("_price","median"),p25=("_price",lambda x:x.quantile(.25)),p75=("_price",lambda x:x.quantile(.75)),preco_maximo=("_price","max"),capacidade_mediana=("_capacity","median")).reset_index().sort_values("anuncios",ascending=False)
        save(price_anoms,out,"precos_anomalos_dentro_do_segmento.csv"); save(price_profiles,out,"perfil_preco_por_bairro_tipologia.csv")
    sections.append(f'<section><h2>3. Alojamentos que fogem ao padrão de preço do seu segmento</h2><p>Potenciais outliers calculados dentro de cada combinação bairro × tipologia, pela regra 1,5 × IQR. Não são erros automáticos. A moeda não é inferida nem convertida.</p><p><strong>Registos sinalizados:</strong> {fmt(len(price_anoms))}</p>{table(price_anoms,30)}<h3>Perfil de preço por segmento</h3>{table(price_profiles,35)}</section>')

    # Hosts: concentração, diversidade e geografia.
    host_tables={}
    if "host_id" in df:
        h=df.dropna(subset=["host_id"])
        agg={"anuncios":("id","size"),"preco_mediano":("_price","median"),"capacidade_mediana":("_capacity","median")}
        if "neighbourhood_cleansed" in h: agg["bairros"]=("neighbourhood_cleansed","nunique")
        if "room_type" in h: agg["tipologias"]=("room_type","nunique")
        if "join_estado" in h: agg["matches_rnal"]=("join_estado",lambda x:int(x.eq("no registo").sum()))
        hosts=h.groupby("host_id").agg(**agg).reset_index().sort_values("anuncios",ascending=False)
        if "matches_rnal" in hosts: hosts["taxa_match_pct"]=hosts.matches_rnal/hosts.anuncios*100
        concentration=pd.DataFrame([{"Top anfitriões":k,"Anúncios":int(hosts.head(k).anuncios.sum()),"Percentagem do universo (%)":pct(hosts.head(k).anuncios.sum(),len(h))} for k in [1,5,10,20,50,100]])
        host_tables["Concentração de anfitriões"]=concentration; host_tables["Maiores carteiras"]=hosts.head(30)
        save(hosts,out,"perfil_anfitrioes.csv"); save(concentration,out,"concentracao_anfitrioes.csv")
        if "neighbourhood_cleansed" in h:
            hb=h.groupby("neighbourhood_cleansed").agg(anuncios=("id","size"),anfitrioes=("host_id","nunique")).reset_index()
            hb["anuncios_por_anfitriao"]=hb.anuncios/hb.anfitrioes.replace(0,np.nan)
            host_tables["Estrutura por bairro"]=hb.sort_values("anuncios",ascending=False); save(host_tables["Estrutura por bairro"],out,"estrutura_anfitrioes_por_bairro.csv")
        sections.append(f'<section><h2>4. A concentração e a geografia dos anfitriões</h2><p>Esta análise procura perceber se a oferta está distribuída por muitos anfitriões ou concentrada em carteiras maiores, e se a estrutura varia entre bairros. Uma carteira grande não é evidência de irregularidade.</p><h3>Concentração</h3>{table(concentration)}<h3>Maiores carteiras</h3>{table(hosts.head(25))}<h3>Estrutura por bairro</h3>{table(host_tables.get("Estrutura por bairro"),30)}</section>')

    # Geografia das situações menos comuns, limiar 30.
    geo=pd.DataFrame()
    if "neighbourhood_cleansed" in df:
        g=df.copy(); g["_bairro"]=cat(g.neighbourhood_cleansed)
        g["_sem_match"]=g.join_estado.eq("não encontrado") if "join_estado" in g else False
        g["_cap_maior"]=g.capacity_comparison.eq("Airbnb superior ao RNAL") if "capacity_comparison" in g else False
        g["_review_antes"]=g.temporal_comparison.eq("primeira_review_anterior_ao_registo") if "temporal_comparison" in g else False
        geo=g.groupby("_bairro").agg(anuncios=("id","size"),sem_match=("_sem_match","sum"),capacidade_superior=("_cap_maior","sum"),review_anterior=("_review_antes","sum"),anfitrioes=("host_id","nunique") if "host_id" in g else ("id","size"),preco_mediano=("_price","median")).reset_index().rename(columns={"_bairro":"Bairro"})
        for c in ["sem_match","capacidade_superior","review_anterior"]: geo[c+"_pct"]=geo[c]/geo.anuncios*100
        geo=geo[geo.anuncios>=30].sort_values("anuncios",ascending=False); save(geo,out,"indicadores_por_bairro.csv")
        sections.append(f'<section><h2>5. A geografia das situações menos comuns</h2><p>Inclui bairros com pelo menos 30 anúncios. As percentagens usam todos os anúncios do bairro como denominador; para interpretações sobre capacidade e cronologia, deve também considerar-se o universo comparável específico.</p>{table(geo,35)}</section>')

    # Interseções multi-indicador.
    cross=pd.DataFrame()
    if {"join_estado","capacity_comparison","temporal_comparison"}.issubset(df.columns):
        matched=df.join_estado.eq("no registo")
        cap_high=df.capacity_comparison.eq("Airbnb superior ao RNAL")
        review_before=df.temporal_comparison.eq("primeira_review_anterior_ao_registo")
        masks=[("Correspondência RNAL + capacidade superior",matched&cap_high),
               ("Correspondência RNAL + review anterior",matched&review_before),
               ("Capacidade superior + review anterior",cap_high&review_before)]
        if "host_multi_listing" in df:
            multi=df.host_multi_listing.fillna(False).astype(bool)
            masks.extend([("Anfitrião com vários anúncios + sem correspondência",multi&df.join_estado.eq("não encontrado")),
                          ("Anfitrião com vários anúncios + capacidade superior",multi&cap_high),
                          ("Anfitrião com vários anúncios + review anterior",multi&review_before)])
        cross=pd.DataFrame([{"Combinação":label,"Anúncios":int(m.sum()),"Percentagem do universo (%)":pct(m.sum(),len(df))} for label,m in masks])
        save(cross,out,"intersecoes_indicadores.csv")
        selected=df.loc[matched& (cap_high|review_before) | df.join_estado.eq("não encontrado"),
                        [c for c in ["id","name","host_name","neighbourhood_cleansed","room_type","license","join_estado","host_multi_listing","capacity_comparison","temporal_comparison","accommodates","rnal_NrUtentes","days_first_review_minus_rnal_registration"] if c in df]]
        save(selected,out,"registos_com_indicadores_para_revisao.csv")
        sections.append(f'<section><h2>6. Quando os indicadores se cruzam</h2><p>As combinações são definidas de forma compatível: capacidade e cronologia só podem ser comparadas quando existe correspondência RNAL. São sinais operacionais, não conclusões sobre incumprimento.</p>{table(cross)}<p>O CSV <code>registos_com_indicadores_para_revisao.csv</code> reúne anúncios sem correspondência automática e anúncios com indicadores comparáveis para revisão individual.</p></section>')

    sections.append(f'<section><h2>7. Como transformar resultados em descobertas</h2><ol><li>Escolher um padrão substantivamente interessante, não apenas numericamente grande.</li><li>Verificar denominador, número absoluto de casos e qualidade dos campos.</li><li>Inspecionar exemplos individuais e excluir explicações por parsing, duplicação ou classificação.</li><li>Comparar grupos equivalentes e testar critérios alternativos.</li><li>Usar linguagem proporcional à evidência: padrão observado, sinal ou associação — nunca prova de ilegalidade.</li></ol><h3>Limitações</h3><ul><li>O dataset é uma fotografia temporal das fontes usadas no projeto.</li><li>Um anúncio não equivale necessariamente a uma unidade física única.</li><li>Anúncios do mesmo anfitrião não são observações independentes.</li><li>Correspondência automática não certifica validade jurídica; ausência de correspondência não prova ausência de registo.</li><li>Outliers não são automaticamente erros.</li></ul><p class="muted">Gerado em {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}. Entradas: 4_ready.csv e {"3_join.csv" if join is not None else "sem 3_join.csv"}.</p></section>')
    css='''body{margin:0;background:#f3f6f8;color:#182632;font:15px/1.6 Arial,sans-serif}header{background:#102a43;color:white;padding:38px max(5vw,24px)}header small{color:#b6cfdd;letter-spacing:.12em;text-transform:uppercase}h1{font-size:32px;line-height:1.2;margin:8px 0}header p{max-width:900px;color:#dce7ed}main{max-width:1180px;margin:28px auto;padding:0 20px}section{background:white;border:1px solid #dce3e8;border-radius:12px;padding:24px;margin-bottom:22px}h2{font-size:22px;color:#123b53;margin-top:0}h3{font-size:17px;color:#286078;margin-top:22px}.tbl{border-collapse:collapse;width:100%;display:block;overflow-x:auto;white-space:nowrap;font-size:13px}.tbl th,.tbl td{padding:8px 10px;border-bottom:1px solid #e1e7eb;text-align:left}.tbl th{background:#eaf1f5}.chart{display:block;max-width:100%;margin:18px auto}.note{background:#eff6f8;border-left:4px solid #176b87;padding:12px 15px}.muted{color:#657786;font-size:13px}code{background:#edf2f5;padding:2px 5px;border-radius:4px}li{margin:7px 0}footer{text-align:center;color:#687987;padding:18px;font-size:12px}@media print{body{background:white}section{break-inside:avoid}}'''
    doc=f'<!doctype html><html lang="pt"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Análise de Descoberta — Airbnb Lisboa × RNAL</title><style>{css}</style></head><body><header><small>Airbnb Lisboa × RNAL · exploração avançada</small><h1>Para além dos números:<br>descoberta de padrões nos dados</h1><p>Uma exploração orientada para identificar comportamentos invulgares, concentração, diferenças territoriais e o efeito prático da normalização das licenças.</p></header><main>{"".join(sections)}</main><footer>Relatório exploratório · Não constitui auditoria jurídica nem validação individual de licenças.</footer></body></html>'
    report.write_text(doc,encoding="utf-8")
    print(f"Relatório: {report}\nResultados CSV: {out}\nAnúncios analisados: {len(df):,}")

if __name__=="__main__": main()
