"""Aplicacao Streamlit de previsao do petroleo Brent e gestao de risco.

POSTECH Data Analytics (Fase 4)
Consome artefatos versionados em `models/v1/` via `src.inference`.
"""

from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import DEFAULT_MODEL_VERSION, MODELS_DIR
from src.inference import (
    ModelBundle,
    forecast_multi_horizon,
    get_market_regime_snapshot,
    load_model_bundle,
    simulate_financial_impact,
)

# ---------------------------------------------------------------------------
# Configuracao da pagina e estilo minimalista
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Previsão do Petróleo Brent | POSTECH Fase 4",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)

MINIMAL_CSS = """
<style>
    .block-container {
        max-width: 1180px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    h1 {
        font-size: 1.85rem !important;
        font-weight: 700 !important;
        color: #0F172A !important;
        letter-spacing: -0.02em;
        margin-bottom: 0.2rem !important;
    }
    h2, h3 {
        color: #1E293B !important;
        font-weight: 600 !important;
        letter-spacing: -0.01em;
    }
    .subtitle-line {
        color: #64748B;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
    }
    [data-testid="stMetricLabel"] {
        color: #64748B;
        font-size: 0.82rem;
        font-weight: 500;
    }
    [data-testid="stMetricValue"] {
        color: #0F172A;
        font-size: 1.55rem;
        font-weight: 700;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.5rem;
        border-bottom: 1px solid #E2E8F0;
        margin-bottom: 1.2rem;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        padding: 0.6rem 0.2rem;
        font-weight: 500;
        color: #64748B;
    }
    .stTabs [aria-selected="true"] {
        color: #0F172A !important;
        font-weight: 600 !important;
    }
</style>
"""
st.markdown(MINIMAL_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Utilitarios
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Carregando modelo...")
def get_cached_bundle(version: str) -> ModelBundle:
    """Carrega os artefatos salvos uma unica vez por sessao."""
    return load_model_bundle(version=version, models_dir=MODELS_DIR)


def _fmt_br_date(iso_date: str) -> str:
    """Formata data YYYY-MM-DD para DD/MM/YYYY."""
    return pd.Timestamp(iso_date).strftime("%d/%m/%Y")


def _build_forecast_chart(
    history_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    show_events: bool = False,
) -> go.Figure:
    """Grafico limpo com historico, previsao P50, banda P10 a P90 e Naive."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=history_df["date"],
            y=history_df["price"],
            mode="lines",
            name="Histórico (USD/barril)",
            line={"color": "#1E293B", "width": 2.0},
            hovertemplate="<b>%{x|%d/%m/%Y}</b><br>Fechamento: USD %{y:.2f}<extra></extra>",
        )
    )

    last_hist_date = history_df["date"].iloc[-1]
    last_hist_price = float(history_df["price"].iloc[-1])

    fc_dates = pd.concat([pd.Series([last_hist_date]), forecast_df["date"]], ignore_index=True)
    p10_vals = [last_hist_price] + forecast_df["p10_usd"].tolist()
    p50_vals = [last_hist_price] + forecast_df["p50_usd"].tolist()
    p90_vals = [last_hist_price] + forecast_df["p90_usd"].tolist()
    naive_vals = [last_hist_price] + forecast_df["naive_usd"].tolist()

    fig.add_trace(
        go.Scatter(
            x=pd.concat([fc_dates, fc_dates[::-1]]),
            y=p90_vals + p10_vals[::-1],
            fill="toself",
            fillcolor="rgba(217, 119, 6, 0.14)",
            line={"color": "rgba(217, 119, 6, 0)"},
            hoverinfo="skip",
            name="Faixa de incerteza (P10 a P90)",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=fc_dates,
            y=naive_vals,
            mode="lines",
            name="Referência Naive (preço de hoje)",
            line={"color": "#94A3B8", "width": 1.5, "dash": "dot"},
            hovertemplate="<b>%{x|%d/%m/%Y}</b><br>Naive: USD %{y:.2f}<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=fc_dates,
            y=p50_vals,
            mode="lines+markers",
            name="Previsão base (P50)",
            line={"color": "#D97706", "width": 2.6},
            marker={"size": 5, "color": "#B45309"},
            hovertemplate="<b>%{x|%d/%m/%Y}</b><br>Previsão P50: USD %{y:.2f}<extra></extra>",
        )
    )

    if show_events:
        macro_events = [
            ("2008-07-03", "2008"),
            ("2014-11-27", "OPEP 2014"),
            ("2020-04-21", "COVID-19"),
            ("2022-03-08", "2022"),
            ("2026-10-30", "2026"),
        ]
        min_d, max_d = history_df["date"].min(), history_df["date"].max()
        for date_str, label in macro_events:
            ev_dt = pd.Timestamp(date_str)
            if min_d <= ev_dt <= max_d:
                fig.add_vline(x=ev_dt, line_width=1, line_dash="dot", line_color="#CBD5E1")
                fig.add_annotation(
                    x=ev_dt,
                    y=1.02,
                    yref="paper",
                    text=label,
                    showarrow=False,
                    font={"size": 10, "color": "#64748B"},
                )

    fig.update_layout(
        xaxis_title=None,
        yaxis_title="USD / barril",
        template="plotly_white",
        hovermode="x unified",
        height=430,
        margin={"l": 10, "r": 10, "t": 25, "b": 20},
        yaxis={"gridcolor": "#F1F5F9"},
        xaxis={"gridcolor": "#F8FAFC"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.03, "xanchor": "left", "x": 0},
    )
    return fig


def _build_simulator_chart(
    base_fc: pd.DataFrame,
    stress_fc: pd.DataFrame,
    hedge_floor: float,
    hedge_cap: float,
) -> go.Figure:
    """Compara previsao base e cenario simulado com piso e teto de hedge."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=pd.concat([stress_fc["date"], stress_fc["date"][::-1]]),
            y=stress_fc["p90_usd"].tolist() + stress_fc["p10_usd"].tolist()[::-1],
            fill="toself",
            fillcolor="rgba(185, 28, 28, 0.10)",
            line={"color": "rgba(185, 28, 28, 0)"},
            hoverinfo="skip",
            name="Faixa simulada (P10 a P90)",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=base_fc["date"],
            y=base_fc["p50_usd"],
            mode="lines",
            name="Base sem choque (P50)",
            line={"color": "#64748B", "width": 1.8, "dash": "dash"},
        )
    )

    fig.add_trace(
        go.Scatter(
            x=stress_fc["date"],
            y=stress_fc["p50_usd"],
            mode="lines+markers",
            name="Cenário simulado (P50)",
            line={"color": "#B91C1C", "width": 2.5},
            marker={"size": 5},
        )
    )

    fig.add_hline(
        y=hedge_floor,
        line_dash="dot",
        line_color="#0F766E",
        line_width=1.6,
        annotation_text=f"Piso: USD {hedge_floor:.2f}",
        annotation_position="bottom right",
    )
    fig.add_hline(
        y=hedge_cap,
        line_dash="dot",
        line_color="#D97706",
        line_width=1.6,
        annotation_text=f"Teto: USD {hedge_cap:.2f}",
        annotation_position="top right",
    )

    fig.update_layout(
        xaxis_title=None,
        yaxis_title="USD / barril",
        template="plotly_white",
        hovermode="x unified",
        height=390,
        margin={"l": 10, "r": 10, "t": 30, "b": 20},
        yaxis={"gridcolor": "#F1F5F9"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.03, "xanchor": "left", "x": 0},
    )
    return fig


# ---------------------------------------------------------------------------
# Aplicacao principal
# ---------------------------------------------------------------------------
def main() -> None:
    """Renderiza a aplicacao limpa e intuitiva."""
    try:
        bundle = get_cached_bundle(DEFAULT_MODEL_VERSION)
    except Exception as exc:
        st.error(f"Não foi possível carregar o modelo salvo (`models/{DEFAULT_MODEL_VERSION}`): {exc}")
        st.info("Rode `python -m src.train` no terminal para gerar os artefatos.")
        st.stop()

    regime = get_market_regime_snapshot(bundle)
    meta = bundle.metadata
    metrics = bundle.metrics
    max_horizon = int(meta["uncertainty_calibration"]["max_horizon"])

    # Barra lateral enxuta
    with st.sidebar:
        st.subheader("Configurações")
        horizon = st.slider(
            "Horizonte (dias úteis)",
            min_value=1,
            max_value=max_horizon,
            value=10,
            step=1,
            help="Quantidade de dias úteis (segunda a sexta) previstos à frente.",
        )
        window_choice = st.selectbox(
            "Histórico no gráfico",
            options=["3 Meses", "6 Meses", "1 Ano", "3 Anos", "Tudo (1987 a 2026)"],
            index=1,
        )
        show_macro_events = st.checkbox("Marcar crises históricas", value=False)

        st.divider()
        st.caption(
            f"**Modelo:** {meta['champion_model']}  \n"
            f"**Base IpeaData até:** {_fmt_br_date(meta['train_end_date'])}  \n"
            f"**Total analisado:** {meta['clean_observations']:,} pregões úteis".replace(",", ".")
        )

    # Cabecalho limpo (sem caixa escura pesada)
    st.title("Previsão do Preço do Petróleo Brent")
    st.markdown(
        f"<div class='subtitle-line'>"
        f"Base oficial IpeaData (USD/barril) &bull; Último fechamento em {_fmt_br_date(regime['last_date'])} "
        f"&bull; Modelo {meta['champion_model']}"
        f"</div>",
        unsafe_allow_html=True,
    )

    # Previsao base
    base_forecast = forecast_multi_horizon(bundle, horizon=horizon)
    d1_row = base_forecast.iloc[0]
    dh_row = base_forecast.iloc[-1]

    comp_df = pd.DataFrame(metrics["model_comparison"])
    champ_row = comp_df.loc[comp_df["model"] == meta["champion_model"]].iloc[0]

    # 4 metricas principais espacosas (muito mais limpo que 5 apertadas)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Preço atual (último fechamento)",
        f"USD {regime['spot_price_usd']:.2f}",
        f"{regime['daily_change_pct']:+.2f}% no dia",
    )
    c2.metric(
        "Próximo dia útil (D+1)",
        f"USD {d1_row['p50_usd']:.2f}",
        f"Faixa P10 a P90: {d1_row['p10_usd']:.2f} a {d1_row['p90_usd']:.2f}",
        delta_color="off",
    )
    label_h = "Em 1 dia útil (D+1)" if horizon == 1 else f"Em {horizon} dias úteis (D+{horizon})"
    c3.metric(
        label_h,
        f"USD {dh_row['p50_usd']:.2f}",
        f"Faixa P10 a P90: {dh_row['p10_usd']:.2f} a {dh_row['p90_usd']:.2f}",
        delta_color="off",
    )
    c4.metric(
        "Volatilidade atual (21d)",
        f"{regime['vol_annualized_pct']:.1f}% a.a.",
        regime["volatility_regime"],
        delta_color="off",
    )

    st.write("")

    # Abas minimalistas
    tab_forecast, tab_benchmark, tab_simulator, tab_governance = st.tabs(
        [
            "Previsão",
            "Comparação de modelos",
            "Simulador de risco e hedge",
            "Dados e limitações",
        ]
    )

    # -----------------------------------------------------------------------
    # ABA 1: Previsao (grafico direto, texto enxuto, tabela limpa)
    # -----------------------------------------------------------------------
    with tab_forecast:
        window_days_map = {
            "3 Meses": 63,
            "6 Meses": 126,
            "1 Ano": 252,
            "3 Anos": 756,
            "Tudo (1987 a 2026)": len(bundle.historical_series),
        }
        hist_slice = bundle.historical_series.tail(window_days_map[window_choice])

        st.plotly_chart(
            _build_forecast_chart(hist_slice, base_forecast, show_events=show_macro_events),
            width="stretch",
        )
        st.caption(
            f"Previsão central (P50) para {_fmt_br_date(dh_row['date'].strftime('%Y-%m-%d'))}: "
            f"USD {dh_row['p50_usd']:.2f}/barril ({dh_row['delta_vs_spot_pct']:+.2f}% frente a hoje). "
            f"A área sombreada mostra a faixa de 80% de cobertura (P10 a P90: USD {dh_row['p10_usd']:.2f} a USD {dh_row['p90_usd']:.2f}), "
            f"ajustada pela volatilidade recente do mercado."
        )

        st.write("")
        st.subheader("Tabela de previsões")
        display_fc = base_forecast[
            ["horizon_step", "date", "p10_usd", "p50_usd", "p90_usd", "naive_usd", "delta_vs_spot_pct"]
        ].copy()
        display_fc["horizon_step"] = display_fc["horizon_step"].apply(lambda x: f"D+{x}")
        display_fc["date"] = display_fc["date"].dt.strftime("%d/%m/%Y")
        display_fc = display_fc.rename(
            columns={
                "horizon_step": "Horizonte",
                "date": "Data útil",
                "p10_usd": "Cenário queda P10 (USD)",
                "p50_usd": "Previsão base P50 (USD)",
                "p90_usd": "Cenário alta P90 (USD)",
                "naive_usd": "Naive (USD)",
                "delta_vs_spot_pct": "Variação vs. hoje (%)",
            }
        )
        st.dataframe(display_fc, width="stretch", hide_index=True)

        csv_bytes = display_fc.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="Baixar CSV",
            data=csv_bytes,
            file_name=f"brent_previsao_{horizon}d.csv",
            mime="text/csv",
        )

    # -----------------------------------------------------------------------
    # ABA 2: Comparacao de modelos
    # -----------------------------------------------------------------------
    with tab_benchmark:
        wf_cfg = metrics["walk_forward_config"]
        st.write(
            f"Os modelos foram avaliados em **{wf_cfg['n_splits']} janelas anuais consecutivas** "
            f"({wf_cfg['total_oos_observations']:,} dias úteis de 2022 a 2026), sempre treinando no passado "
            f"para prever o ano seguinte (validação temporal *walk-forward*).".replace(",", ".")
        )

        bench_table = comp_df[
            ["model", "family", "rmse_usd", "mae_usd", "mape_pct", "directional_accuracy_pct", "theils_u"]
        ].rename(
            columns={
                "model": "Modelo",
                "family": "Família",
                "rmse_usd": "RMSE (USD)",
                "mae_usd": "MAE (USD)",
                "mape_pct": "MAPE (%)",
                "directional_accuracy_pct": "Acerto Direcional (%)",
                "theils_u": "Theil's U (vs. Naive)",
            }
        )
        st.dataframe(bench_table, width="stretch", hide_index=True)

        with st.expander("Entenda as métricas"):
            st.markdown(
                """
                - **RMSE (USD):** erro médio em dólares que penaliza mais erros grandes (menor é melhor).
                - **MAE (USD):** diferença média simples em dólares entre previsto e realizado.
                - **MAPE (%):** erro médio em percentual do preço.
                - **Acerto Direcional (%):** % de dias em que o modelo acertou se o preço sobe ou cai (`50%` é a referência neutra para o *Naive*).
                - **Theil's U:** RMSE do modelo dividido pelo RMSE do *Naive* (abaixo de `1,00` supera o *Naive*).
                """
            )

        st.write("")
        col_left, col_right = st.columns(2)
        with col_left:
            per_fold_df = pd.DataFrame(metrics["per_fold_metrics"])
            per_fold_df["fold_label"] = per_fold_df.apply(
                lambda r: f"Janela {r['fold_id']} ({r['test_start'][:4]}/{r['test_end'][:4]})", axis=1
            )
            fig_folds = go.Figure()
            for model_name, grp in per_fold_df.groupby("model", sort=False):
                is_champ = model_name == meta["champion_model"]
                is_naive = model_name == "Naive (Random Walk)"
                fig_folds.add_trace(
                    go.Scatter(
                        x=grp["fold_label"],
                        y=grp["rmse_usd"],
                        mode="lines+markers",
                        name=model_name,
                        line={
                            "width": 2.8 if is_champ else (2.0 if is_naive else 1.4),
                            "dash": "dot" if is_naive else "solid",
                        },
                    )
                )
            fig_folds.update_layout(
                title="RMSE por janela de teste (2022 a 2026)",
                yaxis_title="RMSE (USD/barril)",
                template="plotly_white",
                height=360,
                margin={"l": 10, "r": 10, "t": 40, "b": 20},
                legend={"orientation": "h", "y": -0.28, "x": 0},
            )
            st.plotly_chart(fig_folds, width="stretch")

        with col_right:
            fi_dict: dict[str, float] = metrics.get("feature_importance_gain", {})
            top_fi = pd.DataFrame(
                list(fi_dict.items())[:10], columns=["Variável", "Peso"]
            ).iloc[::-1]
            fig_fi = go.Figure(
                go.Bar(
                    x=top_fi["Peso"] * 100.0,
                    y=top_fi["Variável"],
                    orientation="h",
                    marker_color="#1E293B",
                )
            )
            fig_fi.update_layout(
                title="Top 10 variáveis mais usadas (LightGBM)",
                xaxis_title="Participação (%)",
                template="plotly_white",
                height=360,
                margin={"l": 10, "r": 10, "t": 40, "b": 20},
            )
            st.plotly_chart(fig_fi, width="stretch")

        with st.expander("Inspecionar gráfico Realizado vs. Previsto no backtest"):
            bt = bundle.backtest_predictions
            fold_options = ["Todos os 5 anos (2022 a 2026)"] + [
                f"Janela {f['fold_id']} ({_fmt_br_date(f['test_start'])} a {_fmt_br_date(f['test_end'])})"
                for f in metrics["fold_boundaries"]
            ]
            s1, s2 = st.columns(2)
            with s1:
                selected_fold = st.selectbox("Período:", options=fold_options)
            with s2:
                model_name_to_slug = {row["model"]: row["slug"] for row in metrics["model_comparison"]}
                selected_model = st.selectbox(
                    "Modelo:",
                    options=list(model_name_to_slug.keys()),
                    index=list(model_name_to_slug.keys()).index(meta["champion_model"]),
                )

            bt_view = bt if selected_fold == "Todos os 5 anos (2022 a 2026)" else bt.loc[
                bt["fold_id"] == int(selected_fold.split()[1])
            ]
            pred_col = f"pred_price_{model_name_to_slug[selected_model]}"
            fig_oos = go.Figure()
            fig_oos.add_trace(
                go.Scatter(
                    x=bt_view["target_date"],
                    y=bt_view["target_price"],
                    mode="lines",
                    name="Realizado",
                    line={"color": "#1E293B", "width": 1.8},
                )
            )
            fig_oos.add_trace(
                go.Scatter(
                    x=bt_view["target_date"],
                    y=bt_view[pred_col],
                    mode="lines",
                    name=f"Previsto D+1 ({selected_model})",
                    line={"color": "#D97706", "width": 1.5},
                )
            )
            fig_oos.update_layout(
                yaxis_title="USD / barril",
                template="plotly_white",
                hovermode="x unified",
                height=340,
                margin={"l": 10, "r": 10, "t": 25, "b": 20},
                legend={"orientation": "h", "y": 1.05, "x": 0},
            )
            st.plotly_chart(fig_oos, width="stretch")

    # -----------------------------------------------------------------------
    # ABA 3: Simulador de risco e hedge
    # -----------------------------------------------------------------------
    with tab_simulator:
        st.write(
            "Simule choques repentinos no preço ou na volatilidade e veja o impacto financeiro "
            "no horizonte escolhido frente aos seus limites de *hedge* (piso e teto)."
        )

        s1, s2, s3 = st.columns(3)
        with s1:
            shock_pct = st.slider(
                "Choque imediato no preço (%)",
                min_value=-25.0,
                max_value=35.0,
                value=0.0,
                step=1.0,
                help="Aplica uma alta ou queda imediata no preço de hoje antes da projeção.",
            )
            vol_mult = st.slider(
                "Multiplicador de volatilidade",
                min_value=0.7,
                max_value=2.0,
                value=1.0,
                step=0.1,
                help="1,0x mantém a volatilidade atual. Acima de 1,0x simula maior agitação.",
            )
        with s2:
            volume_kbbl = st.number_input(
                "Volume diário (mil barris/dia)",
                min_value=10.0,
                max_value=3000.0,
                value=250.0,
                step=25.0,
            )
            fx_brl = st.number_input(
                "Câmbio de referência (R$/USD)",
                min_value=3.0,
                max_value=9.0,
                value=5.60,
                step=0.10,
            )
        with s3:
            default_floor = round(regime["spot_price_usd"] * 0.88, 1)
            default_cap = round(regime["spot_price_usd"] * 1.12, 1)
            hedge_floor = st.number_input(
                "Piso de proteção (USD/barril)",
                min_value=20.0,
                max_value=200.0,
                value=float(default_floor),
                step=1.0,
            )
            hedge_cap = st.number_input(
                "Teto de orçamento (USD/barril)",
                min_value=25.0,
                max_value=250.0,
                value=float(default_cap),
                step=1.0,
            )

        if hedge_floor >= hedge_cap:
            st.warning("O piso de proteção deve ser menor que o teto de orçamento.")
        else:
            stress_fc = forecast_multi_horizon(
                bundle,
                horizon=horizon,
                price_shock_pct=shock_pct,
                volatility_multiplier=vol_mult,
            )
            impact = simulate_financial_impact(
                forecast_df=stress_fc,
                volume_kbbl_day=volume_kbbl,
                fx_usd_brl=fx_brl,
                hedge_floor_usd=hedge_floor,
                hedge_cap_usd=hedge_cap,
            )

            st.write("")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                f"Exposição base ({horizon}d)",
                f"USD {impact['revenue_p50_usd_mm']:.1f} MM",
                f"R$ {impact['revenue_p50_brl_mm']:.1f} MM",
                delta_color="off",
            )
            m2.metric(
                "Risco de queda (Base menos P10)",
                f"USD {impact['downside_at_risk_usd_mm']:.1f} MM",
                f"R$ {impact['downside_at_risk_brl_mm']:.1f} MM",
                delta_color="off",
            )
            m3.metric(
                f"Chance abaixo do piso (D+{horizon})",
                f"{impact['prob_terminal_below_floor_pct']:.1f}%",
                f"{impact['days_p10_below_floor']} de {horizon} dias em P10",
                delta_color="off",
            )
            m4.metric(
                f"Chance acima do teto (D+{horizon})",
                f"{impact['prob_terminal_above_cap_pct']:.1f}%",
                f"{impact['days_p90_above_cap']} de {horizon} dias em P90",
                delta_color="off",
            )

            st.plotly_chart(
                _build_simulator_chart(base_forecast, stress_fc, hedge_floor, hedge_cap),
                width="stretch",
            )

            scenario_summary = pd.DataFrame(
                [
                    {
                        "Cenário": "P10 (Estresse de queda)",
                        f"Brent em D+{horizon} (USD)": impact["terminal_p10_usd"],
                        f"Total {horizon}d (USD MM)": impact["revenue_p10_usd_mm"],
                        f"Total {horizon}d (R$ MM)": impact["revenue_p10_brl_mm"],
                    },
                    {
                        "Cenário": "P50 (Base)",
                        f"Brent em D+{horizon} (USD)": impact["terminal_p50_usd"],
                        f"Total {horizon}d (USD MM)": impact["revenue_p50_usd_mm"],
                        f"Total {horizon}d (R$ MM)": impact["revenue_p50_brl_mm"],
                    },
                    {
                        "Cenário": "P90 (Estresse de alta)",
                        f"Brent em D+{horizon} (USD)": impact["terminal_p90_usd"],
                        f"Total {horizon}d (USD MM)": impact["revenue_p90_usd_mm"],
                        f"Total {horizon}d (R$ MM)": impact["revenue_p90_brl_mm"],
                    },
                ]
            )
            st.dataframe(scenario_summary, width="stretch", hide_index=True)

    # -----------------------------------------------------------------------
    # ABA 4: Dados, limitacoes e manutencao
    # -----------------------------------------------------------------------
    with tab_governance:
        dq = metrics["data_quality_report"]
        stat = metrics["stationarity_tests"]

        g1, g2 = st.columns(2)
        with g1:
            st.subheader("Limpeza da base IpeaData")
            st.markdown(
                f"""
                - **Base bruta:** `{dq['raw_rows']:,}` linhas ({_fmt_br_date(dq['raw_start_date'])} a {_fmt_br_date(dq['raw_end_date'])}).
                - **Descartados no início:** `{dq['leading_nan_count']}` registros vazios antes de {_fmt_br_date(dq['first_valid_date'])}.
                - **Feriados sem pregão:** `{dq['mid_series_weekday_nan_count']}` dias úteis removidos sem preenchimento artificial.
                - **Anomalia de fins de semana (2002 a 2018):** `{dq['weekend_valid_rows_removed']:,}` linhas removidas (**{dq['weekend_lag4_duplicate_rate'] * 100:.1f}%** repetiam o preço de 4 dias antes).
                - **Série final:** `{dq['clean_rows']:,}` pregões úteis reais.
                """.replace(",", ".")
            )

        with g2:
            st.subheader("Testes de estacionariedade (ADF e KPSS)")
            stat_df = pd.DataFrame(
                [
                    {
                        "Série": "Preço Brent (USD)",
                        "ADF p-valor": stat["price_level"]["adf_pvalue"],
                        "KPSS p-valor": stat["price_level"]["kpss_pvalue"],
                        "Diagnóstico": "Não estacionária",
                    },
                    {
                        "Série": "Log-retorno diário",
                        "ADF p-valor": stat["log_return"]["adf_pvalue"],
                        "KPSS p-valor": stat["log_return"]["kpss_pvalue"],
                        "Diagnóstico": "Estacionária",
                    },
                ]
            )
            st.dataframe(stat_df, width="stretch", hide_index=True)
            st.caption("Por isso o modelo prevê a variação diária e depois reconstrói o preço em dólares.")

        st.divider()
        st.subheader("Limitações e rotina de atualização")
        st.markdown(
            f"""
            - **Eficiência do mercado (*Random Walk*):** o petróleo Brent tem alta liquidez global (`Theil's U = {float(champ_row['theils_u']):.4f}`). O valor do aplicativo está nas faixas de incerteza calibradas (P10 a P90) e no simulador de *hedge*, não em prometer um preço exato para amanhã.
            - **Variáveis externas ausentes:** a base do IpeaData traz apenas o preço histórico. Decisões da OPEP+, estoques dos EUA, dólar (DXY) e eventos geopolíticos não entram no cálculo.
            - **Manutenção e monitoramento:** retreinar mensalmente com `python -m src.train` e recalibrar antes caso o RMSE móvel de 21 pregões supere `1,15×` o *Naive* ou a cobertura da faixa P10 a P90 caia abaixo de `68%` (meta: `80%`).
            """
        )

        with st.expander("Detalhes técnicos do modelo salvo (metadata.json)"):
            st.code(json.dumps(meta, indent=2, ensure_ascii=False), language="json")


if __name__ == "__main__":
    main()
