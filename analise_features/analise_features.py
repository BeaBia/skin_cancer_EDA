"""Associações univariadas entre características clínicas e cada diagnóstico do PAD-UFES-20.

Execute da raiz do seu projeto: python analise_features_pad_ufes20/analise_features.py
Opcional: python analise_features_pad_ufes20/analise_features.py "caminho/metadata.csv"
Não treina modelos. Não faz imputação. Não usa imagens.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu

BASE_DIR = Path(__file__).resolve().parent
PROJETO = BASE_DIR.parent
SAIDA = BASE_DIR / 'resultados_features'
GRAFICOS = SAIDA / 'graficos'
EXCLUIR = {'patient_id','lesion_id','img_id','image_id','diagnostic','biopsed'}
NUMERICAS = {'age', 'diameter_1', 'diameter_2', 'fitspatrick', 'fitzpatrick'}
AUSENTES = {'', 'UNK', 'UNKNOWN', 'N/A', 'NA', 'NULL', 'NONE'}
CLASSES = ['BCC','SCC','MEL','ACK','NEV','SEK']


def localizar_csv(arg: str | None) -> Path:
    if arg:
        destino = Path(arg).expanduser()
        if not destino.is_absolute():
            destino = (Path.cwd() / destino).resolve()
        if not destino.exists():
            raise FileNotFoundError(destino)
        return destino
    ambiente = os.getenv('METADATA_CSV')
    if ambiente:
        destino = Path(ambiente).expanduser().resolve()
        if not destino.exists():
            raise FileNotFoundError(destino)
        return destino
    for pasta in (PROJETO / 'data', BASE_DIR / 'data'):
        csv = pasta / 'metadata.csv'
        if csv.exists():
            return csv
    import kagglehub
    print('Obtendo apenas metadata.csv pelo KaggleHub (sem imagens)...')
    return Path(kagglehub.dataset_download('mahdavi1202/skin-cancer', path='metadata.csv'))


def limpar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.select_dtypes(include=['object','string']).columns:
        serie = df[c].astype('string').str.strip()
        df[c] = serie.mask(serie.str.upper().isin(AUSENTES).fillna(False))
    for c in NUMERICAS.intersection(df.columns):
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df['diagnostic'] = df['diagnostic'].astype('string').str.upper().str.strip()
    return df


def deduplicar_lesoes(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    # Algumas lesões têm várias imagens. Selecionar uma linha por lesão evita
    # inflar as contagens; NÃO torna lesões do mesmo paciente independentes.
    anteriores = len(df)
    if {'patient_id','lesion_id'}.issubset(df.columns):
        chave = ['patient_id','lesion_id']
        unicos = df.drop_duplicates(subset=chave).copy()
    elif 'lesion_id' in df.columns:
        unicos = df.drop_duplicates(subset=['lesion_id']).copy()
    else:
        unicos = df.copy()
    return unicos, anteriores - len(unicos)


def ajustar_bh(p: pd.Series) -> pd.Series:
    """Correção Benjamini-Hochberg por diagnóstico (exploratória)."""
    v = pd.to_numeric(p, errors='coerce').to_numpy(dtype=float)
    resposta = np.full(len(v), np.nan)
    indices = np.flatnonzero(np.isfinite(v))
    if len(indices) == 0:
        return pd.Series(resposta, index=p.index)
    ordenados = indices[np.argsort(v[indices])]
    m = len(ordenados)
    q = np.minimum.accumulate((v[ordenados] * m / np.arange(1,m+1))[::-1])[::-1]
    resposta[ordenados] = np.minimum(q, 1)
    return pd.Series(resposta, index=p.index)


def avaliar_numerica(df: pd.DataFrame, coluna: str, classe: str) -> dict | None:
    grupo = df['diagnostic'].eq(classe).fillna(False)
    a = pd.to_numeric(df.loc[grupo, coluna], errors='coerce').dropna().to_numpy(dtype=float)
    b = pd.to_numeric(df.loc[~grupo, coluna], errors='coerce').dropna().to_numpy(dtype=float)
    if len(a) < 5 or len(b) < 5:
        return None
    if len(np.unique(np.r_[a,b])) < 2:
        return None
    try:
        teste = mannwhitneyu(a, b, alternative='two-sided')
        pval = float(teste.pvalue)
        # Efeito rank-biserial: positivo => valores maiores no grupo-alvo.
        efeito = float(2 * teste.statistic / (len(a)*len(b)) - 1)
    except ValueError:
        return None
    return {'diagnostico':classe,'variavel':coluna,'tipo':'numerica',
            'teste':'Mann-Whitney U', 'p_valor':pval,'efeito':efeito,
            'medida_efeito':'rank-biserial (com sinal)',
            'n_classe':len(a),'n_outras':len(b),
            'ausencia_classe_pct':round(100 * df.loc[grupo,coluna].isna().mean(),2),
            'ausencia_outras_pct':round(100 * df.loc[~grupo,coluna].isna().mean(),2),
            'resumo_classe':f'mediana={np.median(a):.3g}; Q1={np.quantile(a,.25):.3g}; Q3={np.quantile(a,.75):.3g}',
            'resumo_outras':f'mediana={np.median(b):.3g}; Q1={np.quantile(b,.25):.3g}; Q3={np.quantile(b,.75):.3g}'}


def avaliar_categorica(df: pd.DataFrame, coluna: str, classe: str) -> dict | None:
    grupo = df['diagnostic'].eq(classe).fillna(False)
    observado = df[coluna].notna()
    cats = df.loc[observado,coluna].astype('string')
    alvo = grupo.loc[observado].astype(bool)
    if cats.nunique() < 2 or alvo.nunique() < 2 or len(cats) < 15:
        return None
    tab = pd.crosstab(alvo, cats)
    if tab.shape[0] != 2 or tab.shape[1] < 2:
        return None
    try:
        chi2,pval,_,esperados = chi2_contingency(tab, correction=False)
    except ValueError:
        return None
    n = tab.to_numpy().sum()
    cramer = float(np.sqrt(chi2 / (n * min(tab.shape[0]-1,tab.shape[1]-1))))
    freq_classe = (tab.loc[True]/tab.loc[True].sum()).sort_values(ascending=False)
    freq_outras = (tab.loc[False]/tab.loc[False].sum()).sort_values(ascending=False)
    aviso = 'Baixa frequência esperada: qui-quadrado aproximado' if (esperados < 5).mean() > .2 else ''
    return {'diagnostico':classe,'variavel':coluna,'tipo':'categorica',
            'teste':'Qui-quadrado', 'p_valor':float(pval),'efeito':cramer,
            'medida_efeito':'V de Cramer (sem sinal)',
            'n_classe':int(tab.loc[True].sum()),'n_outras':int(tab.loc[False].sum()),
            'ausencia_classe_pct':round(100 * df.loc[grupo,coluna].isna().mean(),2),
            'ausencia_outras_pct':round(100 * df.loc[~grupo,coluna].isna().mean(),2),
            'resumo_classe':f'{freq_classe.index[0]}: {freq_classe.iloc[0]*100:.1f}%',
            'resumo_outras':f'{freq_outras.index[0]}: {freq_outras.iloc[0]*100:.1f}%',
            'observacao':aviso}


def plot_importancias(resultados: pd.DataFrame) -> None:
    """Ranking separado por tipo: V de Cramer e rank-biserial não são comparáveis."""
    for classe in sorted(resultados['diagnostico'].unique()):
        for tipo, etiqueta in [('numerica', 'rank-biserial |efeito|'),
                              ('categorica', 'V de Cramér')]:
            d = (resultados[(resultados['diagnostico'] == classe) &
                            (resultados['tipo'] == tipo)]
                 .sort_values('magnitude_efeito', ascending=False).head(12))
            if d.empty:
                continue
            fig,ax=plt.subplots(figsize=(10,max(4, len(d)*.46+1)))
            y=np.arange(len(d))
            ax.barh(y,d['magnitude_efeito'])
            ax.set_yticks(y,d['variavel'])
            ax.invert_yaxis()
            ax.set_xlabel(etiqueta)
            ax.set_title(f'{classe}: associações exploratórias ({tipo})')
            for yy, linha in enumerate(d.itertuples()):
                q=linha.q_bh
                legenda=(f'q={q:.3g}' if pd.notna(q) else 'q=NA')
                if tipo == 'numerica':
                    legenda += ' (+)' if linha.efeito > 0 else ' (-)'
                ax.text(float(linha.magnitude_efeito)+.015, yy, legenda, va='center', fontsize=8)
            ax.set_xlim(0,max(1.15,float(d['magnitude_efeito'].max())+.18))
            fig.tight_layout()
            fig.savefig(GRAFICOS/f'{classe}_ranking_{tipo}.png',dpi=160)
            plt.close(fig)


def plot_ausencias(df:pd.DataFrame) -> None:
    cols=[c for c in df.columns if c not in EXCLUIR]
    tab=pd.DataFrame({classe:df.loc[df['diagnostic'].eq(classe),cols].isna().mean()*100 for classe in CLASSES if classe in set(df['diagnostic'].dropna())})
    tab.to_csv(SAIDA/'ausencia_por_diagnostico.csv',encoding='utf-8-sig',float_format='%.2f')
    fig,ax=plt.subplots(figsize=(10,max(5,len(cols)*.33)))
    im=ax.imshow(tab.to_numpy(dtype=float),aspect='auto',vmin=0,vmax=100,cmap='viridis')
    ax.set_xticks(np.arange(tab.shape[1]), tab.columns)
    ax.set_yticks(np.arange(tab.shape[0]), tab.index,fontsize=8)
    fig.colorbar(im,ax=ax,label='Ausência (%)')
    ax.set_title('Valores ausentes por diagnóstico e variável')
    fig.tight_layout();fig.savefig(GRAFICOS/'mapa_ausencias.png',dpi=160);plt.close(fig)


def plot_proporcoes(df:pd.DataFrame) -> None:
    cat=[c for c in df.columns if c not in EXCLUIR and c not in NUMERICAS and 2<=df[c].nunique(dropna=True)<=15]
    for c in cat:
        tb=pd.crosstab(df['diagnostic'],df[c].fillna('AUSENTE').astype(str),normalize='index')*100
        ax=tb.plot(kind='bar',stacked=True,figsize=(10,5),width=.8)
        ax.set_title(f'{c}: proporção das categorias por diagnóstico')
        ax.set_xlabel('Diagnóstico');ax.set_ylabel('% das lesões')
        ax.legend(title=c,bbox_to_anchor=(1.02,1),loc='upper left',fontsize=8)
        plt.tight_layout();plt.savefig(GRAFICOS/f'proporcao_{c}.png',dpi=160,bbox_inches='tight');plt.close()
    for c in sorted(NUMERICAS.intersection(df.columns)):
        grupos=[pd.to_numeric(df.loc[df['diagnostic'].eq(classe),c],errors='coerce').dropna().to_numpy() for classe in CLASSES]
        grupos=[g for g in grupos if len(g)>0]
        nomes=[cl for cl in CLASSES if df.loc[df['diagnostic'].eq(cl),c].notna().any()]
        if len(grupos)<2:continue
        fig,ax=plt.subplots(figsize=(9,5))
        ax.boxplot(grupos,tick_labels=nomes,showfliers=False)
        ax.set_title(f'{c}: distribuição por diagnóstico (sem extremos no gráfico)')
        ax.set_xlabel('Diagnóstico');ax.set_ylabel(c)
        fig.tight_layout();fig.savefig(GRAFICOS/f'boxplot_{c}.png',dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description='Associação estatística de variáveis clínicas por diagnóstico.')
    parser.add_argument('csv',nargs='?',help='Caminho para metadata.csv (opcional)')
    args=parser.parse_args()
    caminho=localizar_csv(args.csv)
    print('Carregando:',caminho)
    df=limpar(pd.read_csv(caminho))
    if 'diagnostic' not in df.columns:
        raise ValueError('Coluna diagnostic não encontrada')
    df=df[df['diagnostic'].isin(CLASSES)].copy()
    df,duplicadas=deduplicar_lesoes(df)
    SAIDA.mkdir(exist_ok=True,parents=True)
    GRAFICOS.mkdir(exist_ok=True,parents=True)
    total=df['diagnostic'].value_counts().rename_axis('diagnostico').reset_index(name='lesoes')
    total.to_csv(SAIDA/'distribuicao_lesoes.csv',index=False,encoding='utf-8-sig')
    cols=[c for c in df.columns if c not in EXCLUIR and df[c].nunique(dropna=True)>=2]
    linhas=[]
    for classe in CLASSES:
        if classe not in set(df['diagnostic']):continue
        for col in cols:
            if col in NUMERICAS:
                item=avaliar_numerica(df,col,classe)
            else:
                item=avaliar_categorica(df,col,classe)
            if item:linhas.append(item)
    if not linhas:raise RuntimeError('Não foi possível executar testes: verifique a quantidade e os tipos dos dados.')
    resultados=pd.DataFrame(linhas)
    resultados['q_bh']=resultados.groupby('diagnostico',group_keys=False)['p_valor'].transform(ajustar_bh)
    resultados['magnitude_efeito']=resultados['efeito'].abs()
    resultados=resultados.sort_values(['diagnostico','q_bh','magnitude_efeito'],ascending=[True,True,False])
    resultados.to_csv(SAIDA/'associacoes_completas.csv',index=False,encoding='utf-8-sig')
    for classe in CLASSES:
        d=resultados[resultados['diagnostico'].eq(classe)].sort_values('magnitude_efeito',ascending=False)
        d.to_csv(SAIDA/f'ranking_{classe}.csv',index=False,encoding='utf-8-sig')
    plot_importancias(resultados)
    plot_ausencias(df)
    plot_proporcoes(df)
    resumo=(f'Fonte: {caminho}\nLinhas iniciais de imagens: {len(df)+duplicadas}\n'
            f'Lesões distintas na análise: {len(df)}\nLinhas repetidas removidas por lesão: {duplicadas}\n'
            f'Pacientes distintos: {df["patient_id"].nunique() if "patient_id" in df.columns else "indisponível"}\n'
            f'Características estudadas: {len(cols)}\n\n'
            'LEITURA DOS RESULTADOS:\n'
            '- Cada teste compara uma classe com todas as outras (um-contra-resto).\n'
            '- p_valor e q_bh: evidência de associação; q_bh corrige múltiplos testes por diagnóstico.\n'
            '- efeito numérico: correlação rank-biserial com sinal; categórico: V de Cramér sem sinal.\n'
            '- NÃO compare diretamente magnitudes numéricas e categóricas como uma escala única.\n'
            '- NÃO é importância de Random Forest, explicação causal nem desempenho de previsão.\n'
            '- Associações podem refletir viés, origem da amostra e dependência entre lesões do mesmo paciente.\n'
            '- Lesões foram deduplicadas; pacientes com múltiplas lesões ainda geram dependência.\n'
            '- p e q são aproximações exploratórias, principalmente em MEL e células raras.\n'
            '- Variáveis ausentes não foram imputadas; testes usam somente valores observados.\n'
            '- biopsed foi excluída: pode refletir o processo de obtenção do diagnóstico.\n'
            '- ACK é pré-cancerosa; não é simplesmente benigna.\n')
    (SAIDA/'LEIA_PRIMEIRO.txt').write_text(resumo,encoding='utf-8')
    print('Concluído! Relatórios:',SAIDA)

if __name__=='__main__':
    main()
