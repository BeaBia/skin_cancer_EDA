# 🔬 Análise Exploratória de Dados — PAD-UFES-20

## 📌 Sobre o projeto

Este projeto apresenta uma **Análise Exploratória de Dados (EDA)** e uma investigação estatística das características clínicas de lesões de pele presentes no dataset **PAD-UFES-20**.

O objetivo é compreender a distribuição dos dados, identificar padrões, investigar valores ausentes e analisar quais características apresentam maior associação estatística com os diferentes diagnósticos dermatológicos.

A análise faz parte dos estudos para o desenvolvimento de um modelo de **Machine Learning utilizando Random Forest**, com foco na classificação de lesões de pele a partir de informações clínicas.

> **Importante:** este projeto tem finalidade acadêmica e exploratória. Os resultados não devem ser utilizados para diagnóstico médico.

---

## 🎯 Objetivos

- Explorar a estrutura e a qualidade do dataset.
- Identificar as características clínicas disponíveis.
- Investigar a distribuição dos diagnósticos.
- Analisar a presença de valores ausentes.
- Visualizar padrões nas variáveis numéricas e categóricas.
- Investigar associações estatísticas entre características clínicas e diagnósticos.
- Identificar possíveis vieses na coleta dos dados.
- Apoiar decisões futuras de pré-processamento e seleção de características para modelos de Machine Learning.

---

## 📊 Dataset

Foi utilizado o **PAD-UFES-20**, um conjunto de dados de lesões dermatológicas que contém imagens e informações clínicas associadas.

**Fonte:** [Skin Cancer Dataset — Kaggle](https://www.kaggle.com/datasets/mahdavi1202/skin-cancer)

O projeto utiliza principalmente o arquivo `metadata.csv`, sem necessidade de baixar todas as imagens.

### Características gerais

| Informação | Quantidade |
|---|---|
| Registros de imagens | 2.298 |
| Colunas no arquivo original | 26 |
| Pacientes distintos | 1.373 |
| Classes de diagnóstico | 6 |

### Diagnósticos disponíveis

| Sigla | Diagnóstico |
|---|---|
| BCC | Carcinoma basocelular |
| SCC | Carcinoma espinocelular |
| MEL | Melanoma |
| ACK | Ceratose actínica |
| NEV | Nevo melanocítico |
| SEK | Ceratose seborreica |

A ceratose actínica (ACK) é uma condição pré-cancerosa e não deve ser interpretada simplesmente como uma lesão benigna.

---

## 🧬 Características clínicas analisadas

O dataset contém informações sobre os pacientes e as lesões, incluindo:

- **Idade:** `age`
- **Sexo:** `gender`
- **Região do corpo:** `region`
- **Diâmetros da lesão:** `diameter_1`, `diameter_2`
- **Fototipo de pele:** `fitspatrick`
- **Coceira:** `itch`
- **Crescimento:** `grew`
- **Dor:** `hurt`
- **Mudança de aparência:** `changed`
- **Sangramento:** `bleed`
- **Elevação:** `elevation`
- **Histórico de câncer de pele:** `skin_cancer_history`
- **Histórico de câncer:** `cancer_history`
- **Exposição a pesticidas:** `pesticide`
- **Tabagismo:** `smoke`
- **Consumo de álcool:** `drink`

Além dessas, outras variáveis demográficas e informações sobre os pacientes foram consideradas durante a exploração.

---

## 🔎 Etapas da análise

### 1. Análise exploratória de dados (EDA)

Nesta etapa foram investigados:

- Quantidade de registros e colunas.
- Tipos de dados.
- Estatísticas descritivas.
- Distribuição das classes.
- Frequência das variáveis categóricas.
- Distribuição das variáveis numéricas.
- Relações entre características clínicas e diagnósticos.
- Percentuais de dados ausentes por variável e diagnóstico.

Os resultados são exportados em arquivos CSV, TXT e gráficos PNG, além de relatórios HTML.

### 2. Investigação estatística das características

Foi realizada uma análise univariada para verificar quais características apresentam associação estatística com cada diagnóstico.

Os métodos utilizados incluem:

| Método | Finalidade |
|---|---|
| Mann–Whitney U | Comparação de variáveis numéricas |
| Qui-quadrado | Investigação de associação entre variáveis categóricas |
| V de Cramér | Intensidade da associação categórica |
| Correlação rank-biserial | Medida de efeito para comparações numéricas |
| Benjamini–Hochberg | Ajuste para múltiplos testes estatísticos |

As análises comparam cada diagnóstico com o conjunto das demais classes.

**Atenção:** associação estatística não significa causalidade nem importância preditiva em uma Random Forest.

### 3. Investigação de dados ausentes

Uma parte importante da análise foi dedicada à investigação de valores ausentes.

Algumas variáveis clínicas apresentam aproximadamente **35% de valores ausentes**, enquanto determinadas informações de origem familiar apresentam percentuais ainda maiores.

Também foram observadas diferenças na disponibilidade de informações entre os diagnósticos.

Esse comportamento pode influenciar o aprendizado de modelos de Machine Learning, especialmente quando a ausência dos dados está relacionada ao processo de coleta.

Por esse motivo, a estratégia de imputação deve ser avaliada cuidadosamente.

---

## 📈 Principais observações exploratórias

As análises indicaram associações interessantes entre algumas características clínicas e os diagnósticos:

- **BCC:** sangramento, elevação, dor e região corporal.
- **SCC:** idade, diâmetro e região corporal.
- **MEL:** diâmetro, mudança de aparência e crescimento.
- **ACK:** elevação, crescimento e região corporal.
- **NEV:** idade, coceira e região corporal.
- **SEK:** coceira, idade e região corporal.

Essas observações descrevem associações encontradas no conjunto de dados analisado. Não representam regras diagnósticas nem garantem que essas variáveis sejam as mais importantes para um modelo preditivo.

As análises também estão sujeitas a limitações relacionadas ao número de observações, aos valores ausentes e à possível dependência entre registros do mesmo paciente.

---

## 🛠️ Tecnologias utilizadas

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy
- KaggleHub
- HTML, CSS e JavaScript
- Visual Studio Code

---

## 🚀 Como executar

### 1. Clone o repositório

```bash
git clone https://github.com/SEU-USUARIO/SEU-REPOSITORIO.git
cd SEU-REPOSITORIO
```

Substitua `SEU-USUARIO` e `SEU-REPOSITORIO` pelos dados do seu GitHub.

### 2. Instale as dependências

```bash
python -m pip install -r requirements.txt
python -m pip install scipy
```

### 3. Execute a análise exploratória

```bash
python eda.py
```

### 4. Execute a análise estatística das características

```bash
python analise_features_pad_ufes20/analise_features.py
```

### 5. Gere o relatório HTML integrado

```bash
python gerar_relatorio_completo.py --projeto .
```

Os comandos consideram os scripts organizados na estrutura apresentada abaixo. Caso estejam em outras pastas, ajuste os caminhos.

O KaggleHub é utilizado para localizar ou baixar o `metadata.csv` do dataset.

---

## 📁 Organização do projeto

```text
projeto/
│
├── eda.py
├── requirements.txt
├── gerar_relatorio_completo.py
├── README.md
│
├── analise_features_pad_ufes20/
│   ├── analise_features.py
│   └── README.md
│
├── eda_resultados/
│   ├── RELATORIO_EDA.html
│   ├── arquivos CSV e TXT
│   └── graficos/
│
├── resultados_features/
│   ├── associacoes_completas.csv
│   ├── rankings por diagnostico
│   └── graficos/
│
└── RELATORIO_COMPLETO.html
```

A estrutura pode variar conforme a organização local dos arquivos.

---

## 🌐 Relatório HTML

O projeto inclui um relatório HTML integrado que permite consultar os resultados pelo navegador.

O relatório reúne:

- Visão geral do dataset.
- Gráficos da EDA.
- Análise de valores ausentes.
- Rankings estatísticos das características por diagnóstico.
- Visualizações e explicações das medidas estatísticas.
- Considerações sobre limitações e possíveis vieses.

Para consultar o relatório, abra o arquivo `RELATORIO_COMPLETO.html` no navegador.

---

## 🌳 Relação com a Random Forest

As análises exploratórias e estatísticas serão utilizadas para orientar as próximas etapas do projeto de classificação.

Entre as investigações futuras estão:

1. Comparação de estratégias de tratamento de dados ausentes.
2. Avaliação de diferentes conjuntos de características.
3. Treinamento de modelos Random Forest.
4. Validação com separação por paciente para reduzir vazamento de dados.
5. Avaliação de métricas como precisão, sensibilidade, especificidade e F1-score.
6. Investigação de importância preditiva das variáveis por Permutation Importance.

O objetivo não é apenas obter um bom desempenho, mas compreender quais informações estão sendo utilizadas pelo modelo e identificar possíveis fontes de viés.

---

## ⚠️ Limitações

- O dataset apresenta quantidades relevantes de informações ausentes.
- A distribuição das classes pode ser desbalanceada.
- Há registros de múltiplas imagens e possíveis múltiplas lesões por paciente.
- Testes univariados não consideram simultaneamente todas as características.
- Associações estatísticas não implicam causalidade.
- Os resultados podem refletir características específicas do processo de coleta.

As conclusões devem ser interpretadas considerando essas limitações.

---

## 📚 Referências

**PAD-UFES-20: A Skin Lesion Dataset Composed of Patient Data and Clinical Images Collected from Smartphones.**

PACHECO, A. G. C. et al. *Data in Brief*, 2020.

DOI: https://doi.org/10.1016/j.dib.2020.105328

Dataset utilizado: https://www.kaggle.com/datasets/mahdavi1202/skin-cancer

---

## 🎓 Finalidade acadêmica

Este repositório documenta uma investigação exploratória e estatística sobre lesões dermatológicas, desenvolvida como apoio a um projeto acadêmico de Inteligência Artificial.

O foco é aplicar técnicas de análise de dados, estatística e aprendizado de máquina de maneira interpretável e metodologicamente cuidadosa.

**Este projeto não constitui uma ferramenta de diagnóstico clínico.**
