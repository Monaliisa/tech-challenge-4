# Previsão do Preço do Petróleo Brent (USD/barril)

**POSTECH | Data Analytics (Fase 4, Prova Substitutiva)**  
**Base de dados:** IpeaData, *Petróleo bruto - Brent (FOB)* ([`EIA366_PBRENT366`](http://www.ipeadata.gov.br/ExibeSerie.aspx?module=m&serid=1650971490&oper=view))  
**Aplicação Streamlit:** *(inserir link após o deploy)*

Pipeline de previsão diária do petróleo Brent em dólares, com validação temporal *walk-forward*, comparação entre três famílias de modelos, notebook reprodutível e aplicação Streamlit voltada à tomada de decisão.

---

## Estrutura do projeto

```text
.
├── app.py                                   # Interface Streamlit (Claro/Escuro)
├── notebooks/
│   └── 01_brent_forecasting_pipeline.ipynb  # Pipeline completa executada
├── src/
│   ├── config.py                            # Caminhos e parâmetros globais
│   ├── data_loader.py                       # Leitura UTF-8 BOM e limpeza causal
│   ├── features.py                          # 30 variáveis temporais causais
│   ├── validation.py                        # Walk-forward, ADF/KPSS e métricas
│   ├── modeling.py                          # Baselines + Econométrico, Boosting e Neural
│   ├── train.py                             # Treino, backtest e exportação de artefatos
│   └── inference.py                         # Previsão D+1 a D+15 e simulador financeiro
├── models/v1/                               # Modelo salvo, janela de features, métricas e metadados
├── tests/test_pipeline.py                   # Testes automatizados (anti-leakage, dados, inferência e app)
├── requirements.txt                         # Dependências (Python 3.11+)
└── serie_EIA366_PBRENT366.csv               # Série histórica bruta do IpeaData
```

---

## Metodologia e resultados (Walk-Forward, 2022 a 2026)

- **Limpeza da base (`10.133` pregões úteis, 1987 a 2026):** leitura com UTF-8 BOM, ordenação cronológica crescente, descarte de `499` vazios iniciais, `139` feriados sem pregão e `1.698` registros anômalos de fins de semana (2002 a 2018, com 44,2% de duplicação defasada de 4 dias).
- **Alvo e variáveis:** os testes **ADF** (`p = 0,136` vs. `< 0,001`) e **KPSS** (`p = 0,01` vs. `0,10`) confirmam preço não estacionário e log-retorno diário estacionário. O modelo prevê o log-retorno com `30` variáveis causais e reconstrói o preço em dólares.
- **Validação sem vazamento:** `5` janelas expansivas consecutivas (`1.260` dias úteis fora da amostra), com pré-processamento e *early stopping* ajustados apenas no treino. Faixas `P10 a P90` calibradas fora da amostra com volatilidade EWMA de 21 dias (`80,0%` de cobertura em D+1).

| Modelo | Família | RMSE (USD) | MAE (USD) | MAPE (%) | Acerto Dir. (%) | Theil's U |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **LightGBM** *(Campeão)* | Boosting Tabular | **2,7447** | 1,7811 | 1,9728 | 49,96 | **0,9999** |
| Naive (Random Walk) | Baseline | 2,7451 | 1,7781 | 1,9698 | 50,00* | 1,0000 |
| Random Walk com Drift | Baseline | 2,7453 | **1,7778** | **1,9697** | **51,80** | 1,0001 |
| MLP Sequencial Regularizado | Neural | 2,7453 | 1,7830 | 1,9744 | 48,20 | 1,0001 |
| Ridge-ARX | Econométrico | 2,7778 | 1,8212 | 2,0198 | 48,76 | 1,0119 |
| ARIMA(2,1,1) | Econométrico | 2,7905 | 1,8300 | 2,0280 | 47,55 | 1,0165 |

*\*Referência neutra para o Naive, que prevê variação zero.*

---

## Aplicação Streamlit (`app.py`)

- **Previsão:** série histórica + projeção de 1 a 15 dias úteis (`P50` do `LightGBM`, faixa `P10 a P90` e `Naive`), tabela e exportação em CSV.
- **Comparação de modelos:** métricas *walk-forward*, erro por janela anual, variáveis mais relevantes e inspeção Realizado vs. Previsto.
- **Simulador de risco e hedge:** choques de preço e volatilidade, impacto financeiro em USD/BRL e chance de romper piso ou teto de proteção.
- **Dados e limitações:** auditoria da base IpeaData, testes ADF/KPSS, metadados técnicos e seletor de tema **Claro / Escuro** na barra lateral.

---

## Limitações

- **Comportamento próximo de *Random Walk*:** em horizonte diário com série univariada, o ganho sobre o *Naive* é marginal (`Theil's U = 0,9999`). O principal valor está na calibração da incerteza (`P10 a P90`) e na simulação de cenários.
- **Fatores externos e drift:** a base do IpeaData não inclui OPEP+, estoques EIA, câmbio (DXY) ou choques geopolíticos. Em produção, recomenda-se retreinar periodicamente (`python -m src.train`) e monitorar o RMSE frente ao *Naive* e a cobertura da faixa `P10 a P90`.

---

## Execução local e deploy

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

pytest -v              # testes de dados, anti-leakage, inferência e app
streamlit run app.py   # inicia o app em http://localhost:8501
```

**Deploy no Streamlit Community Cloud:** envie o repositório para o GitHub (incluindo `models/v1/`), conecte em [share.streamlit.io](https://share.streamlit.io/) selecionando a branch `main` e o arquivo principal `app.py`.
