# Previsão do Preço do Petróleo Brent (USD/barril)

**POSTECH | Data Analytics (Fase 4, Prova Substitutiva)**  
**Base de dados:** IpeaData, *Petróleo bruto - Brent (FOB)* ([`EIA366_PBRENT366`](http://www.ipeadata.gov.br/ExibeSerie.aspx?module=m&serid=1650971490&oper=view))  
**Aplicação publicada:** *(inserir link após o deploy no Streamlit)*

---

## O que foi feito

1. Auditoria e limpeza da base do IpeaData (`10.133` pregões úteis de 1987 a 2026, removendo vazios iniciais, feriados e anomalia de fins de semana).
2. Testes de estacionariedade (**ADF** e **KPSS**) e modelagem em log-retornos diários com reconstrução em dólares.
3. Engenharia de `30` variáveis causais com teste automatizado contra vazamento futuro.
4. Validação temporal *walk-forward* em `5` janelas anuais (`1.260` pregões, 2022 a 2026) comparando 3 famílias (`ARIMA`, `Ridge-ARX`, `LightGBM` e `MLP`) contra `Naive` e `Drift`.
5. Calibração fora da amostra das faixas de risco `P10 a P90` via volatilidade EWMA (`80,0%` de cobertura em D+1) e artefatos salvos em `models/v1/`.
6. Aplicação web em Streamlit (`app.py`) com previsão D+1 a D+15, benchmark, simulador de risco/hedge e tema **Claro / Escuro**.

---

## Resultados (Walk-Forward, 1.260 pregões)

| Modelo | Família | RMSE (USD) | MAE (USD) | MAPE (%) | Acerto Dir. (%) | Theil's U |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **LightGBM** *(Campeão)* | Boosting | **2,7447** | 1,7811 | 1,9728 | 49,96 | **0,9999** |
| Naive (Random Walk) | Baseline | 2,7451 | 1,7781 | 1,9698 | 50,00* | 1,0000 |
| Random Walk com Drift | Baseline | 2,7453 | **1,7778** | **1,9697** | **51,80** | 1,0001 |
| MLP Regularizado | Neural | 2,7453 | 1,7830 | 1,9744 | 48,20 | 1,0001 |
| Ridge-ARX | Econométrico | 2,7778 | 1,8212 | 2,0198 | 48,76 | 1,0119 |
| ARIMA(2,1,1) | Econométrico | 2,7905 | 1,8300 | 2,0280 | 47,55 | 1,0165 |

*\*Referência neutra para o Naive. Como a série é univariada (sem OPEP+, estoques EIA, dólar ou geopolítica) e próxima de Random Walk, o principal valor está nas faixas P10 a P90 e no simulador de risco.*

---

## Estrutura do projeto

```text
.
├── app.py                                   # Aplicação Streamlit (Claro / Escuro)
├── notebooks/
│   └── 01_brent_forecasting_pipeline.ipynb  # Pipeline completa executada
├── src/
│   ├── __init__.py
│   ├── config.py                            # Caminhos e parâmetros globais
│   ├── data_loader.py                       # Leitura UTF-8 BOM e limpeza causal
│   ├── features.py                          # 30 variáveis temporais causais
│   ├── validation.py                        # Walk-forward, ADF/KPSS e métricas
│   ├── modeling.py                          # Baselines + Econométrico, Boosting e Neural
│   ├── train.py                             # Treino, backtest e exportação de artefatos
│   └── inference.py                         # Previsão D+1 a D+15 e simulador de risco
├── models/
│   └── v1/
│       ├── champion_model.joblib            # Modelo campeão (LightGBM)
│       ├── feature_window.parquet           # Janela recente para inferência
│       ├── historical_series.parquet        # Série histórica limpa
│       ├── backtest_predictions.parquet     # Previsões fora da amostra (2022 a 2026)
│       ├── metrics.json                     # Métricas walk-forward e testes ADF/KPSS
│       └── metadata.json                    # Metadados, hiperparâmetros e SHA-256
├── tests/
│   └── test_pipeline.py                     # Testes automatizados (dados, anti-leakage, inferência e app)
├── .streamlit/
│   └── config.toml                          # Configurações base do Streamlit
├── requirements.txt                         # Dependências do projeto
└── serie_EIA366_PBRENT366.csv               # Série histórica bruta do IpeaData
```

---

## Execução local e deploy

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v
streamlit run app.py
```

**Deploy:** publicar o repositório no GitHub (incluindo `models/v1/`) e conectar em [share.streamlit.io](https://share.streamlit.io/) apontando para `app.py` na branch `main`.

## Tecnologias

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-02569B?style=for-the-badge)
![statsmodels](https://img.shields.io/badge/statsmodels-3F51B5?style=for-the-badge)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)
