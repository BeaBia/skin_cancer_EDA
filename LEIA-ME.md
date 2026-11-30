# EDA do PAD-UFES-20 — Visualização em arquivos

## Como usar no VS Code (Windows)

1. Abra esta pasta no VS Code.
2. No terminal, instale: `python -m pip install -r requirements.txt`.
3. Rode: `python eda.py`.
4. Aguarde o download **apenas do metadata.csv**, feito automaticamente pelo KaggleHub quando necessário.
5. Abra **`eda_resultados/RELATORIO_EDA.html`** com duplo clique ou com o navegador.

O terminal serve somente para executar. **Os resultados completos são salvos em arquivos**, incluindo:

- `RELATORIO_EDA.html`: página navegável com todos os gráficos e catálogo de colunas.
- `01_resumo_colunas.csv` e `.txt`: tipos, preenchidos, ausentes, percentual, valores distintos e exemplos.
- `02_primeiras_20_linhas.csv` e `.txt`: amostra das observações.
- `03_estatisticas_descritivas.csv`: estatísticas de todas as colunas.
- `04_distribuicao_diagnosticos.csv`: contagens por diagnóstico.
- `05_ausencia_por_diagnostico.csv`: percentuais de ausências em cada classe.
- `06_todas_as_colunas.txt`: relação completa de colunas.
- `07_ausencias_ordenadas.csv`: porcentagens ausentes em ordem decrescente.
- `graficos/`: gráficos em PNG, inclusive o mapa de calor das ausências por diagnóstico.

O arquivo original não é alterado e nenhuma imputação ou treinamento é realizado. Valores como `UNK` são tratados como ausentes **somente em memória**, para fins da EDA.

Para indicar um CSV local opcionalmente: `python eda.py "C:\caminho\metadata.csv"`.

Se precisar gerar novos gráficos, basta executar de novo. Os relatórios com o mesmo nome serão atualizados.
