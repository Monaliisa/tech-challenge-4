# Brent Spot Intelligence — Modelo Preditivo & Aplicação Executiva

**Programa:** POSTECH — Data Analytics (Fase 4 — Prova Substitutiva)  
**Fonte de dados:** IpeaData — *Petróleo bruto - Brent (FOB)* (`EIA366_PBRENT366`, [`serid=1650971490`](http://www.ipeadata.gov.br/ExibeSerie.aspx?module=m&serid=1650971490&oper=view))  

Solução ponta a ponta de previsão diária do preço do petróleo Brent (USD/barril), estruturada com separação estrita entre pipeline de treinamento (`src/train.py`), artefatos versionados (`models/v1/`), motor de inferência (`src/inference.py`), notebook reprodutível (`notebooks/01_brent_forecasting_pipeline.ipynb`) e aplicação executiva em Streamlit (`app.py`) orientada à tomada de decisão de *hedging*, precificação e orçamento em uma empresa de petróleo.

---

## 1. Arquitetura da Solução

```mermaid
flowchart LR
    A["IpeaData CSV\n(serie_EIA366_PBRENT366.csv)"] --> B["src/data_loader.py\nUTF-8 BOM + Ordem Crescente\nSaneamento Causal"]
    B --> C["src/features.py\n30 Atributos Causais\n(Retornos, Vol EWMA, Momentum)"]
    C --> D["src/validation.py\nWalk-Forward (5 Folds OOS)\nADF / KPSS + Theil's U"]
    D --> E["src/modeling.py\nBaselines + 3 Famílias\n(Econométrico, Boosting, Neural)"]
    E --> F["src/train.py\nSeleção Campeão + Calibração P10–P90"]
    F --> G["models/v1/\nchampion_model.joblib\nfeature_window.parquet\nmetrics.json / metadata.json"]
    G --> H["src/inference.py\nPrevisão Recursiva D+1..D+15\nSimulador Financeiro"]
    H --> I["app.py\nDashboard Executivo Streamlit"]
```

### Estrutura de Diretórios

```text
.
├── app.py                                   # Aplicação Streamlit executiva pronta para deploy
├── notebooks/
│   └── 01_brent_forecasting_pipeline.ipynb  # Pipeline reprodutível completa e executada
├── src/
│   ├── config.py                            # Constantes, caminhos e configurações de validação
│   ├── data_loader.py                       # Leitura UTF-8 BOM, auditoria e saneamento causal
│   ├── features.py                          # Engenharia de atributos estritamente causal (train/serve parity)
│   ├── validation.py                        # Walk-forward temporal, ADF/KPSS e métricas (RMSE, MAE, MAPE, Dir. Acc, Theil's U)
│   ├── modeling.py                          # Baselines + Econométrico (ARIMA/Ridge-ARX) + Boosting (LightGBM) + Neural (MLP)
│   ├── train.py                             # CLI reprodutível de treino e exportação versionada
│   └── inference.py                         # Carregamento validado, previsão multi-horizonte e simulador de hedge
├── models/
│   └── v1/                                  # Artefatos versionados (modelo, janela de features, backtest, métricas e metadados)
├── tests/
│   └── test_pipeline.py                     # Testes automatizados (anti-leakage, calendário, inferência e contrato)
├── .streamlit/config.toml                   # Tema executivo institucional
├── requirements.txt                         # Dependências leves compatíveis com Python 3.13 e Streamlit Cloud
└── serie_EIA366_PBRENT366.csv               # Base oficial IpeaData
```

---

## 2. Auditoria de Dados e Decisões Metodológicas

### Achados Críticos na Base IpeaData (`serie_EIA366_PBRENT366.csv`)
- **Encoding & Ordenação:** O arquivo original possui **UTF-8 com BOM (`\ufeffData`)** e vem ordenado em ordem **decrescente** (`22/12/2026` → `04/01/1986`).
- **Ausências iniciais (`NaN`):** `499` registros anteriores a `1987-05-20` (início efetivo da série Europe Brent FOB na EIA) foram descartados — sem *backfill* artificial.
- **Anomalia de fins de semana (2002–2018):** A auditoria programática identificou `1.698` cotações em sábados e domingos com **44,2% de replicação exata defasada de 4 dias** em relação a pregões úteis anteriores. Remover essas linhas evita corromper lags curtos e autocorrelação espúria.
- **Feriados de mercado:** `139` dias úteis sem cotação (ex.: Natal, Ano Novo, Sexta-Feira Santa) foram removidos sem interpolação futura nem *forward-fill* artificial; a variável explícita `calendar_gap_days` informa o intervalo real de dias corridos entre pregões.

### Estacionariedade e Formulação do Alvo
Testes formais **ADF** e **KPSS** confirmam que o preço Brent em nível é não estacionário $I(1)$, enquanto o log-retorno diário $r_t = \ln(P_t / P_{t-1})$ é estacionário $I(0)$. Modelar em log-retornos com reconstrução multiplicativa $\hat{P}_{t+1} = P_t \exp(\hat{r}_{t+1})$:
1. Garante positividade estrita da projeção;
2. Permite que modelos de árvore (`LightGBM`) generalizem mesmo fora da faixa histórica de preços;
3. Viabiliza comparação direta e honesta contra o *Random Walk* ($\hat{r}_{t+1} = 0$).

### Validação Temporal (*Walk-Forward*) e Calibração de Incerteza
- **Zero vazamento temporal:** Nenhum `train_test_split` aleatório. Validação *Expanding Walk-Forward* em **5 folds consecutivos de 252 pregões úteis (1.260 observações OOS cobrindo 2022–2026)**.
- **Pré-processamento isolado por fold:** `RobustScaler`, parâmetros `ARIMA` (com filtro de Kalman causal via `apply(..., refit=False)`), e *early stopping* cronológico interno (15% finais do treino para `LightGBM` e `MLP`) são ajustados exclusivamente na janela de treino.
- **Bandas de incerteza P10 / P25 / P50 / P75 / P90:** Calibradas fora da amostra via quantis empíricos dos resíduos acumulados padronizados pela volatilidade EWMA de 21 dias ($\hat{\sigma}_t$), garantindo que as bandas se alarguem dinamicamente em períodos de choque.

---

## 3. Resultados Out-of-Sample (Walk-Forward — 1.260 Pregões, 2022–2026)

| Modelo | Família | RMSE (USD) | MAE (USD) | MAPE (%) | Acerto Direcional (%) | Theil's U (vs. Naive) | DP RMSE (Folds) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM [Boosting Tabular]** *(Campeão)* | Boosting Tabular | **2,7447** | 1,7811 | 1,9728 | 49,96 | **0,9999** | **1,2540** |
| Naive (Random Walk) | Baseline | 2,7451 | 1,7781 | 1,9698 | 50,00* | 1,0000 | 1,2563 |
| Random Walk com Drift | Baseline | 2,7453 | **1,7778** | **1,9697** | **51,80** | 1,0001 | 1,2561 |
| MLP Sequencial Regularizado | Neural / Sequencial | 2,7453 | 1,7830 | 1,9744 | 48,20 | 1,0001 | 1,2565 |
| Ridge-ARX Regularizado | Estatístico / Econométrico | 2,7778 | 1,8212 | 2,0198 | 48,76 | 1,0119 | 1,2574 |
| ARIMA(2,1,1) | Estatístico / Econométrico | 2,7905 | 1,8300 | 2,0280 | 47,55 | 1,0165 | 1,2579 |

*\*Para o Naive (Random Walk), cuja taxa de sinal direcional ativo é 0% ($\hat{r}=0$), reporta-se 50,0% como referência neutra.*

### Diagnóstico de Estacionariedade (Série Saneada: 10.133 pregões úteis)
- **Preço Brent (nível):** ADF = `-2,4203` (`p = 0,1361`) | KPSS = `10,4778` (`p = 0,0100`) → **Não estacionária $I(1)$**.
- **Log-retorno diário:** ADF = `-15,7868` (`p < 0,0001`) | KPSS = `0,0289` (`p = 0,1000`) → **Estacionária $I(0)$**.

### Calibração das Bandas de Incerteza
- **Cobertura empírica OOS (h=1, P10–P90):** `80,00%` (aderência exata à meta teórica de 80%), com expansão adaptativa à volatilidade EWMA de 21 dias nos horizontes $h = 1 \dots 15$ pregões úteis.

---

## 4. Limitações Metodológicas, Riscos e MLOps

- **Eficiência de mercado (*Random Walk*):** O petróleo Brent é uma *commodity* global de altíssima liquidez. Em horizonte de 1 pregão com informação estritamente univariada, superar o *Random Walk* de forma ampla e contínua é estruturalmente difícil. O principal valor executivo está na **gestão disciplinada de incerteza (bandas P10–P90 adaptativas)** e na **simulação de sensibilidade financeira**.
- **Fatores exógenos não observados:** Decisões da OPEP+, estoques semanais da EIA, estrutura a termo (*contango/backwardation*), índice DXY e choques geopolíticos não constam na série univariada do IpeaData.
- **Monitoramento e retreinamento:**
  - Retreinamento mensal versionado via `python -m src.train --version vN`.
  - Alerta de *concept drift* caso o RMSE móvel de 21 pregões ultrapasse `1,15 × RMSE_Naive` ou caso a cobertura empírica da banda P10–P90 caia abaixo de `68%` (meta: `80%`).
  - Linhagem auditável via `models/v1/metadata.json` (hash SHA-256 dos dados, corte temporal e hiperparâmetros).

---

## 5. Como Executar Localmente

### Pré-requisitos
- Python `3.11+` (testado em `Python 3.13.3`)

### Instalação e Execução (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. (Opcional) Reexecutar treino completo, walk-forward e geração de artefatos models/v1/
python -m src.train

# 2. Executar testes automatizados (anti-leakage, calendário e inferência)
pytest -v

# 3. Iniciar a aplicação executiva Streamlit
streamlit run app.py
```

---

## 6. Instruções de Deploy no Streamlit Community Cloud

1. Publique este repositório no GitHub (incluindo `app.py`, `src/`, `models/v1/`, `.streamlit/config.toml` e `requirements.txt`).
2. Acesse [share.streamlit.io](https://share.streamlit.io/) e clique em **New app**.
3. Selecione o repositório, branch `main` e defina **Main file path** como `app.py`.
4. Clique em **Deploy** — como os artefatos versionados já estão em `models/v1/` e a pilha não depende de frameworks pesados de GPU, o build inicializa em poucos segundos e consome a inferência diretamente via `src/inference.py`.
