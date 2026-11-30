"""Análise exploratória de dados (EDA) do PAD-UFES-20.

Uso no terminal do VS Code:
    python eda.py                       # busca metadata.csv no KaggleHub se necessário
    python eda.py "data/metadata.csv"   # opcional: usar arquivo local
    python eda.py "data/archive.zip"    # opcional: ler CSV de um ZIP local

Se não houver arquivo informado, METADATA_CSV ou arquivo local,
o KaggleHub baixa somente metadata.csv (não todas as imagens).
Nenhum modelo é treinado e o dataset original não é alterado.
"""

from __future__ import annotations

import argparse
import io
import html
import os
import re
import textwrap
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Gera imagens PNG sem depender de janela gráfica.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pandas.api.types import is_bool_dtype, is_numeric_dtype


PASTA_PROJETO = Path(__file__).resolve().parent
PASTA_DADOS = PASTA_PROJETO / "data"
PASTA_SAIDA = PASTA_PROJETO / "eda_resultados"
PASTA_GRAFICOS = PASTA_SAIDA / "graficos"

# Os marcadores abaixo são apenas códigos explícitos de ausência.
# Consulte o dicionário do dataset antes de adicionar outros valores.
MARCADORES_AUSENTES = {"", "unk", "unknown", "n/a", "na", "null", "none"}
COLUNAS_IDENTIFICADORAS = {"img_id", "patient_id", "lesion_id", "image_id", "id"}
COLUNAS_PRIORITARIAS = (
    "gender", "region", "fitspatrick", "fitzpatrick", "itch", "grew",
    "hurt", "changed", "bleed", "elevation", "skin_cancer_history",
    "cancer_history", "background_father", "background_mother",
)
COLUNAS_NUMERICAS_PRIORITARIAS = ("age", "diameter_1", "diameter_2")

sns.set_theme(style="whitegrid")


def _resolver_caminho(caminho_indicado: str) -> Path:
    """Converte caminhos relativos à pasta do projeto e verifica sua existência."""
    caminho = Path(caminho_indicado).expanduser()
    if not caminho.is_absolute():
        caminho = PASTA_PROJETO / caminho
    if not caminho.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")
    return caminho


def localizar_dataset(caminho_indicado: str | None) -> Path:
    """Prioridade: argumento > METADATA_CSV > arquivo local > KaggleHub.

    Evita baixar todo o dataset (imagens): faz download pontual do metadata.csv.
    """
    if caminho_indicado:
        return _resolver_caminho(caminho_indicado)

    caminho_ambiente = os.getenv("METADATA_CSV")
    if caminho_ambiente:
        return _resolver_caminho(caminho_ambiente)

    if PASTA_DADOS.exists():
        csvs = sorted(PASTA_DADOS.rglob("metadata.csv"))
        if csvs:
            return csvs[0]

        for caminho in sorted(PASTA_DADOS.rglob("*.zip")):
            try:
                with zipfile.ZipFile(caminho) as arquivo:
                    if any(Path(nome).name.lower() == "metadata.csv" for nome in arquivo.namelist()):
                        return caminho
            except zipfile.BadZipFile:
                continue

    try:
        import kagglehub
    except ImportError as exc:
        raise ImportError(
            "KaggleHub não está instalado. Execute: python -m pip install -r requirements.txt"
        ) from exc

    print("Arquivo local não encontrado. Buscando apenas metadata.csv no KaggleHub...")
    try:
        csv_baixado = kagglehub.dataset_download(
            "mahdavi1202/skin-cancer", path="metadata.csv"
        )
    except Exception as exc:
        raise RuntimeError(
            "Não foi possível obter metadata.csv pelo KaggleHub. "
            "Verifique sua internet, a versão do kagglehub e se o arquivo existe no dataset. "
            "Para usar uma cópia local, informe python eda.py 'caminho/metadata.csv' "
            "ou defina METADATA_CSV. O programa não baixará o dataset inteiro automaticamente."
        ) from exc

    caminho = Path(csv_baixado)
    if not caminho.is_file():
        raise FileNotFoundError(
            f"O KaggleHub retornou {caminho}, mas o arquivo metadata.csv não foi encontrado."
        )
    print(f"metadata.csv disponível em: {caminho}")
    return caminho


def carregar_dados(caminho: Path) -> pd.DataFrame:
    if caminho.is_dir():
        encontrado = sorted(caminho.rglob("metadata.csv"))
        if not encontrado:
            raise FileNotFoundError(f"A pasta {caminho} não contém metadata.csv")
        caminho = encontrado[0]

    if caminho.suffix.lower() == ".zip":
        with zipfile.ZipFile(caminho) as arquivo:
            nomes = [nome for nome in arquivo.namelist() if Path(nome).name.lower() == "metadata.csv"]
            if not nomes:
                raise ValueError("O ZIP não contém metadata.csv")
            with arquivo.open(nomes[0]) as item:
                conteudo = item.read()
        df = pd.read_csv(io.BytesIO(conteudo), low_memory=False)
    elif caminho.suffix.lower() == ".csv":
        df = pd.read_csv(caminho, low_memory=False)
    else:
        raise ValueError("Use um arquivo CSV, um ZIP contendo metadata.csv ou uma pasta.")

    # Remove espaços dos nomes das colunas e reconhece strings de ausência.
    df.columns = df.columns.str.strip()
    for nome in df.select_dtypes(include=["object", "string"]).columns:
        serie = df[nome].astype("string").str.strip()
        serie = serie.mask(serie.str.lower().isin(MARCADORES_AUSENTES))
        df[nome] = serie
    return df


def nome_arquivo(texto: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", texto.lower()).strip("_")


def salvar_grafico(nome: str) -> None:
    plt.tight_layout()
    plt.savefig(PASTA_GRAFICOS / f"{nome}.png", dpi=150, bbox_inches="tight")
    plt.close()


def resumo_colunas(df: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for coluna in df.columns:
        s = df[coluna]
        exemplos = ", ".join(map(str, s.dropna().unique()[:4]))
        linhas.append({
            "coluna": coluna,
            "tipo_pandas": str(s.dtype),
            "preenchidos": int(s.notna().sum()),
            "ausentes": int(s.isna().sum()),
            "percentual_ausentes": round(100 * s.isna().mean(), 2),
            "valores_distintos": int(s.nunique(dropna=True)),
            "exemplos": exemplos,
        })
    return pd.DataFrame(linhas).sort_values("percentual_ausentes", ascending=False)


def gerar_relatorios(df: pd.DataFrame, origem: Path) -> None:
    PASTA_SAIDA.mkdir(exist_ok=True)
    PASTA_GRAFICOS.mkdir(exist_ok=True)

    resumo = resumo_colunas(df)
    resumo.to_csv(PASTA_SAIDA / "01_resumo_colunas.csv", index=False, encoding="utf-8-sig")
    # Versão legível em Excel e arquivo textual com nomes, tipos, ausências e exemplos.
    (PASTA_SAIDA / "01_resumo_colunas.txt").write_text(resumo.to_string(index=False), encoding="utf-8")
    (PASTA_SAIDA / "06_todas_as_colunas.txt").write_text("\n".join(
        f"{i:02d}. {coluna} ({df[coluna].dtype})" for i, coluna in enumerate(df.columns, 1)
    ), encoding="utf-8")
    (PASTA_SAIDA / "07_ausencias_ordenadas.csv").write_text(
        df.isna().mean().mul(100).sort_values(ascending=False).rename("percentual_ausentes").to_csv(header=True),
        encoding="utf-8-sig",
    )
    df.head(20).to_csv(PASTA_SAIDA / "02_primeiras_20_linhas.csv", index=False, encoding="utf-8-sig")
    (PASTA_SAIDA / "02_primeiras_20_linhas.txt").write_text(df.head(20).to_string(index=False), encoding="utf-8")
    df.describe(include="all").transpose().to_csv(
        PASTA_SAIDA / "03_estatisticas_descritivas.csv", encoding="utf-8-sig"
    )

    if "diagnostic" in df:
        classes = df["diagnostic"].value_counts(dropna=False).rename_axis("diagnostico").reset_index(name="registros")
        classes["percentual"] = (classes["registros"] / len(df) * 100).round(2)
        classes.to_csv(PASTA_SAIDA / "04_distribuicao_diagnosticos.csv", index=False, encoding="utf-8-sig")
        # Percentuais ausentes por diagnóstico para cada variável.
        colunas_dados = [c for c in df.columns if c not in COLUNAS_IDENTIFICADORAS | {"diagnostic"}]
        if colunas_dados:
            faltantes_por_grupo = df.groupby("diagnostic", dropna=False)[colunas_dados].agg(
                lambda coluna: round(coluna.isna().mean() * 100, 2)
            )
            faltantes_por_grupo.to_csv(
                PASTA_SAIDA / "05_ausencia_por_diagnostico.csv", encoding="utf-8-sig"
            )

    anotacoes = [
        "EDA PAD-UFES-20 — resumo da base carregada",
        f"Arquivo: {origem}",
        f"Total de LINHAS/REGISTROS: {len(df)}",
        f"Total de COLUNAS: {df.shape[1]}",
    ]
    for identificador in ("patient_id", "lesion_id", "img_id"):
        if identificador in df.columns:
            anotacoes.append(f"{identificador} distintos: {df[identificador].nunique(dropna=True)}")
            anotacoes.append(f"{identificador} duplicados: {int(df[identificador].duplicated().sum())}")
    anotacoes.extend([
        "",
        "ATENÇÃO: linhas podem representar imagens, não pacientes independentes.",
        "Valores UNK/UNKNOWN/NA e strings vazias foram reconhecidos como ausentes, apenas em memória.",
        "Nenhuma imputação ou treinamento foi realizado.",
        "A classe 'diagnostic' é o rótulo original; não foi criada categoria benigna/maligna.",
    ])
    (PASTA_SAIDA / "00_leia_primeiro.txt").write_text("\n".join(anotacoes), encoding="utf-8")


def grafico_diagnosticos(df: pd.DataFrame) -> None:
    if "diagnostic" not in df:
        return
    contagem = df["diagnostic"].value_counts(dropna=False)
    plt.figure(figsize=(9, 5))
    ax = plt.gca()
    ax.bar(contagem.index.astype(str), contagem.values)
    for i, valor in enumerate(contagem.values):
        ax.text(i, valor, str(valor), ha="center", va="bottom")
    plt.title("Diagnósticos — quantidade de registros (não de pacientes)")
    plt.xlabel("Diagnóstico do dataset")
    plt.ylabel("Número de registros")
    salvar_grafico("01_diagnosticos")


def grafico_ausencias(df: pd.DataFrame) -> None:
    percentual = (df.isna().mean() * 100).sort_values(ascending=False)
    percentual = percentual[percentual > 0].head(25)
    if percentual.empty:
        print("Não foram detectados dados ausentes nos campos analisados.")
        return
    plt.figure(figsize=(11, max(5, len(percentual) * 0.35)))
    ax = plt.gca()
    ax.barh(percentual.index.astype(str), percentual.values)
    ax.invert_yaxis()
    plt.title("Porcentagem de valores ausentes por coluna (até 25)")
    plt.xlabel("Dados ausentes (%)")
    plt.ylabel("Coluna")
    plt.xlim(0, 100)
    salvar_grafico("02_ausencias_por_coluna")


def grafico_ausencia_por_diagnostico(df: pd.DataFrame) -> None:
    if "diagnostic" not in df:
        return
    faltantes = df.isna().mean().sort_values(ascending=False)
    colunas = [c for c in faltantes.index if faltantes[c] > 0 and c not in COLUNAS_IDENTIFICADORAS and c != "diagnostic"][:15]
    if not colunas:
        return
    tabela = df.groupby("diagnostic", dropna=False)[colunas].agg(lambda s: s.isna().mean() * 100)
    plt.figure(figsize=(max(9, len(colunas) * 0.7), max(4, len(tabela) * 0.7 + 2)))
    # Convert explicitamente a matriz para float: Pandas StringDtype/NA pode resultar em object.
    tabela = tabela.apply(pd.to_numeric, errors="coerce").astype(float)
    sns.heatmap(tabela, cmap="Blues", vmin=0, vmax=100, annot=True, fmt=".0f", cbar_kws={"label": "Ausentes (%)"})
    plt.title("Dados ausentes por diagnóstico (%)")
    plt.xlabel("Variável")
    plt.ylabel("Diagnóstico")
    plt.xticks(rotation=45, ha="right")
    salvar_grafico("03_ausencias_por_diagnostico")


def variaveis_numericas(df: pd.DataFrame) -> list[str]:
    return [
        c for c in df.columns
        if c not in COLUNAS_IDENTIFICADORAS
        and is_numeric_dtype(df[c])
        and not is_bool_dtype(df[c])
        and df[c].nunique(dropna=True) > 8
    ]


def graficos_numericos(df: pd.DataFrame) -> None:
    numericas = variaveis_numericas(df)
    primeiro = [c for c in COLUNAS_NUMERICAS_PRIORITARIAS if c in numericas]
    selecionadas = (primeiro + [c for c in numericas if c not in primeiro])[:8]
    for coluna in selecionadas:
        valores = pd.to_numeric(df[coluna], errors="coerce").dropna()
        if valores.empty:
            continue
        plt.figure(figsize=(8, 5))
        plt.hist(valores, bins=25)
        plt.title(f"Distribuição de {coluna}")
        plt.xlabel(coluna)
        plt.ylabel("Registros")
        salvar_grafico(f"04_hist_{nome_arquivo(coluna)}")

        if "diagnostic" in df.columns and df["diagnostic"].nunique(dropna=True) <= 12:
            dados_plot = df[["diagnostic", coluna]].copy()
            dados_plot[coluna] = pd.to_numeric(dados_plot[coluna], errors="coerce")
            dados_plot = dados_plot.dropna()
            if not dados_plot.empty:
                plt.figure(figsize=(10, 5))
                grupos = [g[coluna].to_numpy() for _, g in dados_plot.groupby("diagnostic", sort=True)]
                rotulos = [str(nome) for nome in sorted(dados_plot["diagnostic"].unique())]
                plt.boxplot(grupos, tick_labels=rotulos, showfliers=False)
                plt.title(f"{coluna} por diagnóstico (distribuição dos registros)")
                plt.xlabel("Diagnóstico")
                plt.ylabel(coluna)
                salvar_grafico(f"05_box_{nome_arquivo(coluna)}_por_diagnostico")


def graficos_categoricos(df: pd.DataFrame) -> None:
    candidatas = []
    for coluna in df.columns:
        distintos = df[coluna].nunique(dropna=True)
        if coluna in COLUNAS_IDENTIFICADORAS | {"diagnostic"} or not (2 <= distintos <= 12):
            continue
        if not is_numeric_dtype(df[coluna]) or distintos <= 8:
            candidatas.append(coluna)

    candidatas.sort(key=lambda col: (col not in COLUNAS_PRIORITARIAS, col))
    for coluna in candidatas[:12]:
        counts = df[coluna].astype("string").fillna("Ausente").value_counts().head(12)
        plt.figure(figsize=(9, 5))
        plt.bar(counts.index.astype(str), counts.values)
        plt.title(f"Frequência de {coluna}")
        plt.xlabel(coluna)
        plt.ylabel("Registros")
        plt.xticks(rotation=30, ha="right")
        salvar_grafico(f"06_cat_{nome_arquivo(coluna)}")


def grafico_sexo_diagnostico(df: pd.DataFrame) -> None:
    if not {"gender", "diagnostic"}.issubset(df.columns):
        return
    tabela = pd.crosstab(
        df["diagnostic"].fillna("Ausente"), df["gender"].fillna("Ausente"), normalize="index"
    ) * 100
    if tabela.empty:
        return
    ax = tabela.plot(kind="bar", stacked=True, figsize=(10, 5))
    ax.set_title("Sexo por diagnóstico (% dentro de cada diagnóstico)")
    ax.set_xlabel("Diagnóstico")
    ax.set_ylabel("Percentual (%)")
    ax.legend(title="Sexo", bbox_to_anchor=(1.02, 1), loc="upper left")
    salvar_grafico("07_sexo_por_diagnostico")


def grafico_correlacao(df: pd.DataFrame) -> None:
    numericas = variaveis_numericas(df)
    if len(numericas) < 2:
        return
    correlacao = df[numericas[:12]].corr(numeric_only=True)
    if correlacao.empty or correlacao.isna().all().all():
        return
    plt.figure(figsize=(max(7, len(correlacao) * 0.8), max(5, len(correlacao) * 0.7)))
    sns.heatmap(correlacao, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1)
    plt.title("Correlação de Pearson — variáveis numéricas selecionadas")
    salvar_grafico("08_correlacao_numericas")


def gerar_relatorio_html(df: pd.DataFrame, origem: Path) -> None:
    """Gera um índice HTML offline para navegar pelos gráficos e tabelas produzidos."""
    resumo = resumo_colunas(df)
    conteudo = [
        "<!doctype html><html lang='pt-BR'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        "<title>EDA — PAD-UFES-20</title>",
        "<style>body{font-family:system-ui,Arial,sans-serif;max-width:1120px;margin:32px auto;padding:0 18px;color:#253246;background:#f7fafc}"
        "h1,h2{color:#15334b}section{background:white;padding:20px;border-radius:12px;margin:20px 0;box-shadow:0 1px 8px #0001}"
        "table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:8px;border-bottom:1px solid #e5e7eb;text-align:left}"
        "th{background:#e9f4f6;position:sticky;top:0}.scroll{overflow:auto;max-height:480px}"
        ".plots{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:18px}"
        "img{width:100%;height:auto;border:1px solid #e5e7eb;border-radius:8px}.plot{padding:10px;background:#fff;border:1px solid #eee;border-radius:10px}"
        "a{color:#096f83}small{color:#64748b}</style></head><body>",
        "<h1>Análise exploratória — PAD-UFES-20</h1>",
        f"<p><strong>{len(df):,}</strong> registros · <strong>{df.shape[1]}</strong> colunas · "
        f"<strong>{df['patient_id'].nunique() if 'patient_id' in df else 'N/D'}</strong> pacientes distintos</p>",
        "<p><small>Fonte: " + html.escape(str(origem)) + "</small></p>",
        "<p>Esta análise descreve os registros do dataset; não representa avaliação médica ou resultado de IA."
        " Nenhuma imputação foi aplicada.</p>",
        "<section><h2>Catálogo de colunas e valores ausentes</h2><div class='scroll'>",
        resumo.to_html(index=False, escape=True, border=0),
        "</div></section><section><h2>Gráficos</h2><div class='plots'>",
    ]
    for arquivo in sorted(PASTA_GRAFICOS.glob('*.png')):
        titulo = arquivo.stem.replace('_', ' ')
        conteudo.append(f"<div class='plot'><h3>{html.escape(titulo)}</h3><img loading='lazy' "
                        f"src='graficos/{html.escape(arquivo.name, quote=True)}' alt='{html.escape(titulo, quote=True)}'></div>")
    conteudo.extend(["</div></section><section><h2>Relatórios CSV</h2><ul>"])
    for arquivo in sorted(PASTA_SAIDA.glob('*.csv')):
        conteudo.append(f"<li><a href='{html.escape(arquivo.name, quote=True)}'>{html.escape(arquivo.name)}</a></li>")
    conteudo.extend(["</ul></section></body></html>"])
    (PASTA_SAIDA / "RELATORIO_EDA.html").write_text("\n".join(conteudo), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gerar análise exploratória do PAD-UFES-20")
    parser.add_argument("arquivo", nargs="?", help="Caminho opcional para metadata.csv ou ZIP; sem argumento usa METADATA_CSV ou KaggleHub")
    args = parser.parse_args()

    PASTA_GRAFICOS.mkdir(parents=True, exist_ok=True)
    origem = localizar_dataset(args.arquivo)
    print(f"Lendo dataset: {origem}")
    df = carregar_dados(origem)
    if df.empty:
        raise ValueError("O CSV está vazio")

    print(f"\nLinhas: {len(df)} | Colunas: {df.shape[1]}")
    print("\nTODAS AS COLUNAS:")
    for n, coluna in enumerate(df.columns, start=1):
        print(f"{n:02d}. {coluna} ({df[coluna].dtype})")
    print("\nPRIMEIRAS 5 LINHAS:")
    print(df.head().to_string(index=False))
    print("\nAUSÊNCIA (%), TOP 15:")
    print((df.isna().mean() * 100).sort_values(ascending=False).head(15).round(1).to_string())

    gerar_relatorios(df, origem)
    grafico_diagnosticos(df)
    grafico_ausencias(df)
    grafico_ausencia_por_diagnostico(df)
    graficos_numericos(df)
    graficos_categoricos(df)
    grafico_sexo_diagnostico(df)
    grafico_correlacao(df)
    gerar_relatorio_html(df, origem)

    print(f"\nPronto! Abra: {PASTA_SAIDA}")
    print("Abra RELATORIO_EDA.html no navegador. Os CSV, TXT e PNG também estão na pasta.")
    print("Lembre-se: esses gráficos descrevem o dataset, não desempenho de IA ou risco clínico.")


if __name__ == "__main__":
    main()
