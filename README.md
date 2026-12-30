# Previsão do Preço do Petróleo Brent (USD/barril)

**POSTECH | Data Analytics (Fase 4, Prova Substitutiva)**  
**Base:** IpeaData, *Petróleo bruto - Brent (FOB)* ([`EIA366_PBRENT366`](http://www.ipeadata.gov.br/ExibeSerie.aspx?module=m&serid=1650971490&oper=view))  
**App Streamlit:** *(inserir link após o deploy)*

---

## O que foi feito

1. **Limpeza da base:** leitura com UTF-8 BOM, ordenação cronológica e remoção de `499` vazios iniciais, `139` feriados e `1.698` cotações anômalas de fins de semana (2002 a 2018), fechando em `10.133` pregões úteis (1987 a 2026).
2. **Alvo estacionário:** testes **ADF** e **KPSS** confirmaram preço não estacionário e log-retorno diário estacionário; os modelos preveem o log-retorno e reconstroem o valor em dólares.
3. **Variáveis causais:** criação de `30` indicadores só com dados passados (lags, momentum, volatilidade EWMA, médias, RSI e calendário), com teste automatizado contra vazamento futuro.
4. **Validação e modelagem:** *walk-forward* em `5` janelas anuais (`1.260` pregões, 2022 a 2026) comparando 3 famílias (`ARIMA(2,1,1)` e `Ridge-ARX`, `LightGBM`, `MLP`) contra `Naive` e `Drift`.
5. **Faixas de risco e artefatos:** calibração fora da amostra das bandas `P10 a P90` via volatilidade EWMA (`80,0%` de cobertura em D+1) e exportação em `models/v1/`.
6. **Aplicação Streamlit (`app.py`):** previsão D+1 a D+15 com exportação CSV, comparativo de modelos, simulador de risco e *hedge*, limitações e tema **Claro / Escuro**.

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

*\*Referência neutra para o Naive. Como a série é univariada (sem OPEP+, estoques EIA, dólar ou geopolítica) e próxima de Random Walk, o maior ganho está nas faixas P10 a P90 e no simulador de risco.*

---

## Estrutura

```text
├── app.py                                   # Aplicação Streamlit
├── notebooks/01_brent_forecasting_pipeline.ipynb
├── src/                                     # data_loader, features, validation, modeling, train, inference
├── models/v1/                               # Modelo salvo, janela de features, métricas e metadados
├── tests/test_pipeline.py                   # Testes automatizados (dados, anti-leakage, inferência e app)
└── requirements.txt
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

**Deploy:** subir o repositório no GitHub (com `models/v1/`) e conectar em [share.streamlit.io](https://share.streamlit.io/) apontando para `app.py` na branch `main`.
