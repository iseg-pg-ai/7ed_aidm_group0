# -*- coding: utf-8 -*-\n
# Airbnb Lisboa x RNAL — segmentacao e desvios de preco
# Entradas: 4_ready.csv
# Saidas: relatorio_segmentos_precos.html e resultados_segmentos_precos/*.csv
# Dependencias: pip install pandas numpy matplotlib
import argparse, base64, io, os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = ['DejaVu Sans', 'Arial', 'sans-serif']

MIN_LOCAL, MIN_TIPO_CAP, MIN_TIPO = 25, 30, 40

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument(
    '--pasta',
    default=r"C:\Users\tamar\OneDrive\Ambiente de Trabalho\Documentos\Pós Graduação AI e Machine Learning\2. AI Data Modeling\Airbnb_Lisboa_relatorio_e_apresentacao\scripts"
)
    args=parser.parse_args()
    folder=Path(args.pasta).expanduser().resolve()
    src=folder/'4_ready.csv'
    if not src.exists(): raise FileNotFoundError(f'Nao encontrei {src}')
    df=pd.read_csv(src,encoding='utf-8-sig',low_memory=False,dtype={'id':'string','host_id':'string'})
    required=['id','room_type','accommodates','neighbourhood_cleansed']
    missing=[c for c in required if c not in df]
    if missing: raise KeyError('Colunas em falta: '+', '.join(missing))
    if df.id.isna().any() or df.id.duplicated().any(): raise ValueError('IDs vazios ou duplicados.')
    d=df.copy()
    d['_price']=pd.to_numeric(d.get('price_num'),errors='coerce')
    if 'price' in d: d['_price']=d['_price'].where(d['_price'].gt(0),pd.to_numeric(d.price,errors='coerce'))
    d=d[d['_price'].gt(0)&d['_price'].notna()].copy()
    d['_room']=d.room_type.astype('string').fillna('Sem informação').str.strip()
    d['_hood']=d.neighbourhood_cleansed.astype('string').fillna('Sem informação').str.strip()
    d['_capacity']=pd.to_numeric(d.accommodates,errors='coerce')
    d['_cap_band']=pd.cut(d['_capacity'],[0,2,4,6,np.inf],labels=['1–2 hóspedes','3–4 hóspedes','5–6 hóspedes','7+ hóspedes']).astype('string').fillna('Capacidade desconhecida')
    local=['_hood','_room','_cap_band']; mid=['_room','_cap_band']
    nloc=d.groupby(local,dropna=False)['_price'].transform('size')
    nmid=d.groupby(mid,dropna=False)['_price'].transform('size')
    nroom=d.groupby('_room',dropna=False)['_price'].transform('size')
    d['_level']=np.select([nloc>=MIN_LOCAL,nmid>=MIN_TIPO_CAP,nroom>=MIN_TIPO],['Bairro × tipologia × capacidade','Tipologia × capacidade','Tipologia'],default='Amostra insuficiente')
    d['_segment']=np.select([d['_level'].eq('Bairro × tipologia × capacidade'),d['_level'].eq('Tipologia × capacidade'),d['_level'].eq('Tipologia')],
        [d['_hood']+' | '+d['_room']+' | '+d['_cap_band'],d['_room']+' | '+d['_cap_band'],d['_room']],default='Sem segmento robusto')
    u=d[d['_level'].ne('Amostra insuficiente')].copy()
    g=u.groupby(['_segment','_level'],dropna=False)['_price']
    stats=g.agg(n='size',mediana='median',media='mean').reset_index()
    qs=g.quantile([.25,.75]).unstack().rename(columns={.25:'q1',.75:'q3'}).reset_index()
    stats=stats.merge(qs,on=['_segment','_level'])
    stats['iqr']=stats.q3-stats.q1
    stats['limite_inf']=stats.q1-1.5*stats.iqr
    stats['limite_sup']=stats.q3+1.5*stats.iqr
    u=u.merge(stats,on=['_segment','_level'],how='left')
    u['desvio_pct']=(u['_price']/u.mediana-1)*100
    u['outlier_iqr']=(u['_price']<u.limite_inf)|(u['_price']>u.limite_sup)
    u['_logp']=np.log(u['_price'])
    medlog=u.groupby('_segment')['_logp'].transform('median')
    mad=u.groupby('_segment')['_logp'].transform(lambda x: np.median(np.abs(x-np.median(x))))
    u['z_robusto_log']=0.6745*(u['_logp']-medlog)/mad.replace(0,np.nan)
    u['outlier_mad']=u.z_robusto_log.abs()>3.5
    u['sinalizado']=u.outlier_iqr|u.outlier_mad
    u['tipo_desvio']=np.select([u['_price']>u.limite_sup,u['_price']<u.limite_inf],['Acima do padrão','Abaixo do padrão'],default='Dentro do intervalo IQR')
    profile=u.groupby(['_segment','_level'],dropna=False).agg(anuncios=('id','size'),preco_mediano=('_price','median'),preco_medio=('_price','mean'),q1=('_price',lambda x:x.quantile(.25)),q3=('_price',lambda x:x.quantile(.75)),capacidade_mediana=('_capacity','median')).reset_index().sort_values('anuncios',ascending=False)
    anomalies=u[u.sinalizado].copy()
    keep=[c for c in ['id','name','host_name','neighbourhood_cleansed','room_type','property_type','accommodates','bedrooms','host_listing_band','join_estado','capacity_comparison','temporal_comparison','availability_365','number_of_reviews','license'] if c in anomalies]
    anomalies=anomalies[keep+['_segment','_level','_price','mediana','desvio_pct','z_robusto_log','tipo_desvio']].sort_values('desvio_pct',ascending=False)
    result=folder/'resultados_segmentos_precos'; result.mkdir(exist_ok=True)
    profile.to_csv(result/'01_perfil_segmentos.csv',index=False,encoding='utf-8-sig')
    anomalies.to_csv(result/'02_alojamentos_sinalizados.csv',index=False,encoding='utf-8-sig')
    u.to_csv(result/'03_dataset_segmentado_com_desvios.csv',index=False,encoding='utf-8-sig')
    # Charts
    def uri(fig):
        fig.tight_layout(); b=io.BytesIO(); fig.savefig(b,format='png',dpi=150,bbox_inches='tight'); plt.close(fig)
        return 'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()
    top=profile.head(15).sort_values('preco_mediano')
    fig,ax=plt.subplots(figsize=(11,max(5,.4*len(top))))
    ax.barh(top['_segment'],top.preco_mediano); ax.set_xlabel('Preço mediano (valor da fonte)'); ax.set_title('Preço típico nos 15 segmentos mais representados'); ax.grid(axis='x',alpha=.2)
    img1=uri(fig)
    names=profile.head(10)['_segment'].tolist()
    box=[u.loc[u['_segment'].eq(s),'_price'].clip(upper=u['_price'].quantile(.99)).values for s in names]
    fig,ax=plt.subplots(figsize=(12,7)); ax.boxplot(box,labels=[s[:45] for s in names],vert=False,showfliers=False)
    ax.set_xlabel('Preço (cauda visual limitada ao P99 global)'); ax.set_title('Distribuição do preço nos 10 segmentos principais'); ax.grid(axis='x',alpha=.2)
    img2=uri(fig)
    plot=u.sample(min(len(u),6000),random_state=42) if len(u)>6000 else u
    fig,ax=plt.subplots(figsize=(8,7))
    ax.scatter(plot.loc[~plot.sinalizado,'mediana'],plot.loc[~plot.sinalizado,'_price'],s=10,alpha=.2,label='Não sinalizado')
    ax.scatter(plot.loc[plot.sinalizado,'mediana'],plot.loc[plot.sinalizado,'_price'],s=18,alpha=.7,label='Sinalizado')
    lim=max(plot.mediana.max(),plot['_price'].quantile(.99)); ax.plot([0,lim],[0,lim],'--',label='Preço = mediana')
    ax.set(xlabel='Mediana do segmento',ylabel='Preço observado',title='Preço observado face ao padrão do segmento'); ax.legend(); ax.grid(alpha=.2)
    img3=uri(fig)
    tails=anomalies.assign(abs_dev=lambda x:x.desvio_pct.abs()).nlargest(25,'abs_dev').sort_values('desvio_pct')
    fig,ax=plt.subplots(figsize=(10,8)); ax.barh(tails.id.astype(str),tails.desvio_pct); ax.axvline(0,ls='--'); ax.set_xlabel('Desvio face à mediana (%)'); ax.set_title('25 maiores desvios relativos'); ax.grid(axis='x',alpha=.2)
    img4=uri(fig)
    nprice=len(d); nseg=len(u); nflag=int(u.sinalizado.sum())
    counts=u.groupby(['_segment','_level']).agg(anuncios=('id','size'),sinalizados=('sinalizado','sum'),mediana=('mediana','first')).reset_index()
    counts['sinalizados_pct']=100*counts.sinalizados/counts.anuncios
    counts=counts.sort_values(['sinalizados_pct','anuncios'],ascending=[False,False])
    counts.to_csv(result/'04_sinalizados_por_segmento.csv',index=False,encoding='utf-8-sig')
    detail=anomalies.head(60).copy()
    # Compact HTML tables
    def tab(x,n=40):
        return x.head(n).to_html(index=False,classes='tbl',border=0,escape=True,na_rep='—')
    profile_show=profile.rename(columns={'_segment':'Segmento','_level':'Nível','anuncios':'Anúncios','preco_mediano':'Preço mediano','preco_medio':'Preço médio','q1':'Q1','q3':'Q3','capacidade_mediana':'Capacidade mediana'})
    counts_show=counts.rename(columns={'_segment':'Segmento','_level':'Nível','anuncios':'Anúncios','sinalizados':'Sinalizados','mediana':'Mediana preço','sinalizados_pct':'Sinalizados (%)'})
    anomaly_show=detail.rename(columns={'_segment':'Segmento','_level':'Nível','_price':'Preço observado','mediana':'Mediana segmento','desvio_pct':'Desvio (%)','z_robusto_log':'Z robusto','tipo_desvio':'Tipo de desvio'})
    html_doc=f'''<!doctype html><html lang="pt"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Airbnb Lisboa — Segmentos e preços</title>
<style>
body{{margin:0;background:#f4f6fa;color:#172033;font:15px/1.6 Arial,sans-serif}}header{{background:#172b45;color:white;padding:38px max(22px,calc((100% - 1150px)/2))}}header h1{{font-size:30px;margin:0 0 8px}}header p{{max-width:900px;color:#dbe5ef}}main{{max-width:1150px;margin:24px auto;padding:0 20px}}section{{background:white;border:1px solid #e1e6ed;border-radius:13px;padding:22px;margin:18px 0}}h2{{margin:0 0 12px;font-size:22px}}h3{{margin:20px 0 8px}}.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}}.kpi{{background:white;border:1px solid #e1e6ed;border-radius:12px;padding:15px}}.kpi b{{display:block;font-size:26px;color:#245b91}}.kpi span{{color:#667085;font-size:13px}}img{{max-width:100%;height:auto;margin:12px 0;border:1px solid #e1e6ed;border-radius:8px}}.tbl{{border-collapse:collapse;width:100%;display:block;overflow-x:auto;white-space:nowrap;font-size:13px}}.tbl th,.tbl td{{padding:8px 10px;border-bottom:1px solid #e6e9ef;text-align:left}}.tbl th{{background:#edf2f7}}.note{{background:#edf3f9;padding:12px;border-radius:8px;color:#455468}}.muted{{color:#667085}}@media(max-width:700px){{section{{padding:15px}}header h1{{font-size:24px}}}}</style></head><body>
<header><h1>Airbnb Lisboa: segmentos e padrões de preço</h1><p>Definir grupos comparáveis, estimar o preço típico e identificar alojamentos cujo preço se afasta do comportamento dos seus pares.</p></header><main>
<div class="kpis"><div class="kpi"><b>{len(df):,}</b><span>Anúncios no universo analítico</span></div><div class="kpi"><b>{nprice:,}</b><span>Com preço positivo</span></div><div class="kpi"><b>{nseg:,}</b><span>Com segmento de referência</span></div><div class="kpi"><b>{nflag:,}</b><span>Potenciais desvios sinalizados</span></div></div>
<section><h2>1. Pergunta e unidade de análise</h2><p>Um alojamento deve ser comparado com outros de características semelhantes. A comparação de todos os preços em conjunto mistura tipologias, capacidades e mercados locais diferentes.</p><p>O preço analisado é o valor disponibilizado na base Airbnb. O símbolo monetário original é mantido; não é assumida conversão cambial.</p><p class="note">A análise é exploratória. Um preço invulgar não significa erro, ilegalidade ou preço injustificado.</p></section>
<section><h2>2. Definição dos segmentos</h2><p>Dimensões: bairro, tipologia Airbnb e capacidade em hóspedes. Cada anúncio recebe o segmento mais específico com amostra suficiente.</p><table class="tbl"><tr><th>Nível</th><th>Composição</th><th>Amostra mínima</th></tr><tr><td>Local detalhado</td><td>Bairro × tipologia × capacidade</td><td>{MIN_LOCAL}</td></tr><tr><td>Intermédio</td><td>Tipologia × capacidade</td><td>{MIN_TIPO_CAP}</td></tr><tr><td>Amplo</td><td>Tipologia</td><td>{MIN_TIPO}</td></tr><tr><td>Sem referência</td><td>Abaixo dos mínimos</td><td>Não segmentado</td></tr></table><p>Esta é uma segmentação interpretável por regras, não um clustering automático. Os limiares são ajustáveis e devem ser testados numa análise de sensibilidade.</p><h3>Segmentos com maior amostra</h3>{tab(profile_show,30)}</section>
<section><h2>3. Padrão de preço por segmento</h2><p>A mediana representa o preço típico. Q1–Q3 contém os 50% centrais da distribuição.</p><img src="{img1}"><img src="{img2}"></section>
<section><h2>4. Alojamentos que fogem ao padrão</h2><p>Dois critérios são combinados: (i) regra de Tukey, abaixo de Q1 − 1,5 × IQR ou acima de Q3 + 1,5 × IQR; (ii) desvio robusto do log-preço superior a 3,5 em valor absoluto, escalado pela MAD do segmento. O anúncio é sinalizado se cumprir pelo menos um critério.</p><img src="{img3}"><img src="{img4}"><h3>Segmentos com maior proporção de sinalizações</h3>{tab(counts_show,40)}<h3>Casos para investigação</h3>{tab(anomaly_show,60)}</section>
<section><h2>5. Como validar uma descoberta</h2><ol><li>Verificar se tipologia, capacidade e bairro estão corretamente classificados.</li><li>Inspecionar os anúncios e as suas características observáveis.</li><li>Verificar se o desvio persiste com outros limiares de amostra e definições de segmento.</li><li>Considerar duplicados e dependência entre anúncios do mesmo anfitrião.</li><li>Não interpretar preço anunciado como preço efetivamente pago ou receita.</li></ol><p class="note">A análise não estabelece causalidade. O preço pode refletir atributos não observados, sazonalidade, qualidade, localização micro ou condições específicas do anúncio.</p></section>
<section><h2>6. Ficheiros CSV produzidos</h2><ul><li>01_perfil_segmentos.csv</li><li>02_alojamentos_sinalizados.csv</li><li>03_dataset_segmentado_com_desvios.csv</li><li>04_sinalizados_por_segmento.csv</li></ul></section>
<footer class="muted">Gerado automaticamente a partir de 4_ready.csv. Os dados originais não são alterados.</footer></main></body></html>'''
    report=folder/'relatorio_segmentos_precos.html'
    report.write_text(html_doc, encoding='utf-8', newline='')
    print('Relatorio:',report)
    print('Resultados:',result)
    print('Resumo: total',len(df),'preco',nprice,'segmentados',nseg,'sinalizados',nflag)
    print(profile.head(15).to_string(index=False))
if __name__=='__main__': main()
