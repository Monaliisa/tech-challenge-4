# Previsão do Preço do Petróleo Brent (USD/barril)

**Programa:** POSTECH | Data Analytics (Fase 4, Prova Substitutiva)  
**Fonte oficial dos dados:** IpeaData, *Petróleo bruto - Brent (FOB)* (`EIA366_PBRENT366`, [acessar série](http://www.ipeadata.gov.br/ExibeSerie.aspx?module=m&serid=1650971490&oper=view))  
**Aplicação publicada (Streamlit):** *(adicione aqui o link após o deploy no Streamlit Community Cloud)*

Projeto completo de previsão do preço diário do petróleo Brent em dólares norte-americanos, pensado para apoiar decisões de caixa, orçamento e proteção financeira (*hedge*) em uma empresa de petróleo. A solução reúne limpeza de dados, validação temporal sem vazamento futuro, comparação entre três famílias de modelos, notebook reproduzível e aplicação interativa em Streamlit com modo claro e escuro.

---

## 1. Arquitetura e estrutura do repositório

```mermaid
flowchart LR
    A["IpeaData CSV\n(serie_EIA366_PBRENT366.csv)"] --> B["src/data_loader.py\nUTF-8 BOM, ordenação\ne limpeza causal"]
    B --> C["src/features.py\n30 variáveis causais\n(retornos, vol EWMA, momentum)"]
    C --> D["src/validation.py\nWalk-Forward (5 janelas)\nADF / KPSS + Theil's U"]
    D --> E["src/modeling.py\nBaselines + 3 famílias\n(Econométrico, Boosting, Neural)"]
    E --> F["src/train.py\nSeleção do campeão e\ncalibração P10 a P90"]
    F --> G["models/v1/\nchampion_model.joblib\nfeature_window.parquet\nmetrics.json e metadata.json"]
    G --> H["src/inference.py\nPrevisão D+1 a D+15 e\nsimulador de hedge"]
    H --> I["app.py\nAplicação Streamlit\n(Claro / Escuro)"]
```

```text
.
├── app.py                                   # Aplicação Streamlit com 4 abas e alternância Claro/Escuro
├── notebooks/
│   └── 01_brent_forecasting_pipeline.ipynb  # Pipeline completa executada com gráficos e explicações
├── src/
│   ├── config.py                            # Caminhos, sementes e parâmetros de validação
│   ├── data_loader.py                       # Leitura UTF-8 BOM, auditoria e limpeza da base
│   ├── features.py                          # 30 variáveis temporais causais (treino e inferência)
│   ├── validation.py                        # Walk-forward temporal, ADF/KPSS e métricas
│   ├── modeling.py                          # Baselines + ARIMA/Ridge-ARX + LightGBM + MLP Neural
│   ├── train.py                             # Script de treino, backtest e exportação de artefatos
│   └── inference.py                         # Carregamento do modelo, previsão D+1..D+15 e simulador
├── models/
│   └── v1/                                  # Artefatos salvos prontos para deploy
├── tests/
│   └── test_pipeline.py                     # 7 testes automatizados (anti-leakage, dados, inferência e app)
├── .streamlit/config.toml                   # Configurações base do Streamlit
├── requirements.txt                         # Dependências leves compatíveis com Python 3.13 e Streamlit Cloud
└── serie_EIA366_PBRENT366.csv               # Base oficial baixada do IpeaData
```

---

## 2. Qualidade dos dados e decisões de modelagem

### Problemas encontrados na base do IpeaData
- **Codificação e ordem:** o arquivo original possui marca UTF-8 BOM (`\ufeffData`) e vem em ordem decrescente (`22/12/2026` até `04/01/1986`).
- **Início sem cotação:** `499` registros vazios anteriores a `20/05/1987` (data de início da série na EIA) foram descartados, sem preenchimento retroativo artificial.
- **Anomalia de fins de semana (2002 a 2018):** a auditoria encontrou `1.698` registros em sábados e domingos nos quais **44,2%** repetiam exatamente a cotação de 4 dias antes. Retirar essas linhas evita distorcer as defasagens curtas do modelo.
- **Feriados sem pregão:** `139` dias úteis sem cotação foram removidos sem interpolação futura. A variável `calendar_gap_days` registra quantos dias corridos o mercado ficou fechado entre pregões consecutivos.
- **Base final limpa:** `10.133` pregões úteis reais de `20/05/1987` a `22/12/2026`.

### Por que modelar variação diária (log-retorno)
Os testes **ADF** e **KPSS** mostram que o preço do Brent em dólar muda de patamar ao longo das décadas (não estacionário), enquanto o log-retorno diário $r_t = \ln(P_t / P_{t-1})$ é estacionário:

| Série testada | ADF (estatística) | ADF (p-valor) | KPSS (estatística) | KPSS (p-valor) | Diagnóstico |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Preço Brent (USD/barril) | `-2,4203` | `0,1361` | `10,4778` | `0,0100` | Não estacionária $I(1)$ |
| Log-retorno diário | `-15,7868` | `< 0,0001` | `0,0289` | `0,1000` | Estacionária $I(0)$ |

Modelar em log-retorno e reconstruir o preço por $\hat{P}_{t+1} = P_t \cdot e^{\hat{r}_{t+1}}$ mantém todas as projeções positivas, permite que modelos de árvore (`LightGBM`) funcionem mesmo em novos recordes de preço e possibilita comparação direta com o *Random Walk* ($\hat{r}_{t+1} = 0$).

### Validação temporal (*walk-forward*) e faixas de incerteza
- **Sem `train_test_split` aleatório:** a avaliação usa **5 janelas expansivas consecutivas** de 252 dias úteis cada (`1.260` pregões fora da amostra entre 2022 e 2026). Todo escalonamento (`RobustScaler`), estimação econométrica e *early stopping* cronológico roda apenas dentro da janela de treino.
- **Faixas P10 a P90 adaptadas à volatilidade:** os quantis dos erros acumulados fora da amostra são escalados pela volatilidade exponencial **EWMA de 21 dias**, alargando a faixa automaticamente em períodos de choque e estreitando em períodos calmos. Em `D+1`, a cobertura medida fora da amostra foi de **80,0%** (igual à meta teórica de 80%).

---

## 3. Resultados fora da amostra (1.260 pregões, 2022 a 2026)

| Modelo | Família | RMSE (USD) | MAE (USD) | MAPE (%) | Acerto Direcional (%) | Theil's U (vs. Naive) | DP RMSE (Janelas) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM** *(Campeão)* | Boosting Tabular | **2,7447** | 1,7811 | 1,9728 | 49,96 | **0,9999** | **1,2540** |
| Naive (Random Walk) | Baseline | 2,7451 | 1,7781 | 1,9698 | 50,00* | 1,0000 | 1,2563 |
| Random Walk com Drift | Baseline | 2,7453 | **1,7778** | **1,9697** | **51,80** | 1,0001 | 1,2561 |
| MLP Sequencial Regularizado | Neural Regularizado | 2,7453 | 1,7830 | 1,9744 | 48,20 | 1,0001 | 1,2565 |
| Ridge-ARX | Estatístico / Econométrico | 2,7778 | 1,8212 | 2,0198 | 48,76 | 1,0119 | 1,2574 |
| ARIMA(2,1,1) | Estatístico / Econométrico | 2,7905 | 1,8300 | 2,0280 | 47,55 | 1,0165 | 1,2579 |

*\*Para o Naive (Random Walk), que prevê variação zero, reporta-se `50,0%` como referência neutra.*

---

## 4. Funcionalidades da aplicação Streamlit (`app.py`)

- **Alternância Claro / Escuro:** seletor de tema no topo da barra lateral sincronizado com todos os cartões e gráficos Plotly.
- **Previsão:** gráfico interativo do histórico + projeção de 1 a 15 dias úteis (`P50` do `LightGBM`, faixa `P10 a P90` e linha `Naive`), tabela dia a dia e botão de exportação em CSV.
- **Comparação de modelos:** tabela completa das 3 famílias vs. baselines, glossário de métricas, estabilidade do RMSE por ano (2022 a 2026), top 10 variáveis do `LightGBM` e inspeção Realizado vs. Previsto.
- **Simulador de risco e hedge:** simulação de choques imediatos no preço, multiplicador de volatilidade, volume exposto (mil barris/dia), câmbio R$/USD, risco de queda (Base menos P10) e chance de rompimento do piso ou teto de proteção.
- **Dados e limitações:** resumo da limpeza da base IpeaData, testes ADF/KPSS, limitações metodológicas, rotina de manutenção e metadados técnicos (`metadata.json`).

---

## 5. Limitações e rotina de manutenção

- **Eficiência de mercado (*Random Walk*):** o petróleo Brent tem alta liquidez global (`Theil's U = 0,9999`). O principal valor da ferramenta está em dimensionar a incerteza (`P10 a P90`) e simular risco financeiro, e não em prometer um valor exato para amanhã.
- **Variáveis externas ausentes:** a base do IpeaData contém apenas o histórico de preços. Cortes da OPEP+, estoques semanais dos EUA (EIA), índice do dólar (DXY), curva futura e eventos geopolíticos não entram nesta versão.
- **Monitoramento e retreinamento:**
  - Retreinar mensalmente com `python -m src.train` incorporando novas cotações do IpeaData.
  - Disparar recalibração se o RMSE móvel de 21 pregões passar de `1,15×` o erro do *Naive* ou se menos de `68%` das cotações reais caírem dentro da faixa `P10 a P90` (meta: `80%`).
  - Rastreabilidade completa via `models/v1/metadata.json` (data de corte, hiperparâmetros e hash SHA-256 do CSV).

---

## 6. Como executar localmente

**Pré-requisito:** Python `3.11+` (desenvolvido e testado em `Python 3.13.3`).

```powershell
# 1. Criar e ativar o ambiente virtual
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Instalar dependências
pip install -r requirements.txt

# 3. (Opcional) Reexecutar treino completo e gerar artefatos em models/v1/
python -m src.train

# 4. Rodar a suíte de testes (dados, anti-leakage, inferência e app Claro/Escuro)
pytest -v

# 5. Abrir a aplicação Streamlit localmente
streamlit run app.py
```

---

## 7. Como publicar no GitHub e no Streamlit Community Cloud

### Passo 1: Enviar para o GitHub
Crie um repositório vazio no GitHub e rode na pasta do projeto:

```powershell
git remote add origin https://github.com/<seu-usuario>/<nome-do-repositorio>.git
git push -u origin main
```

### Passo 2: Publicar no Streamlit Community Cloud
1. Acesse [share.streamlit.io](https://share.streamlit.io/) e faça login com sua conta do GitHub.
2. Clique em **Create app** > **Yup, I have an app**.
3. Selecione o repositório criado, a branch `main` e defina **Main file path** como `app.py`.
4. Clique em **Deploy**. Como os artefatos já estão salvos em `models/v1/` e as dependências em `requirements.txt` são leves, o aplicativo entra no ar em poucos segundos.
5. Depois do deploy, cole a URL gerada no topo deste `README.md` para incluir na entrega da Fase 4.
