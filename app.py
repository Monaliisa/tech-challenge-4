"""Aplicacao Streamlit de previsao do petroleo Brent e suporte a decisao.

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
# Configuracao da pagina e estilo visual
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Brent Spot Intelligence | Previsão & Gestão de Risco",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .hero-banner {
        background: linear-gradient(125deg, #0B1F3A 0%, #153A63 60%, #1D4E7A 100%);
        color: #FFFFFF;
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        margin-bottom: 1.2rem;
        border-left: 6px solid #D97706;
        box-shadow: 0 4px 16px rgba(11, 31, 58, 0.12);
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0 0 0.25rem 0;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        color: #D7E3F0;
        margin: 0;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        box-shadow: 0 1px 4px rgba(15, 44, 76, 0.05);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        font-weight: 600;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0F2C4C;
        line-height: 1.15;
    }
    .kpi-delta {
        font-size: 0.84rem;
        margin-top: 0.35rem;
        color: #475569;
    }
    .callout-box {
        background: #FFFFFF;
        border-left: 4px solid #0F2C4C;
        border-top: 1px solid #E2E8F0;
        border-right: 1px solid #E2E8F0;
        border-bottom: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin: 0.75rem 0 1rem 0;
        line-height: 1.55;
    }
    .callout-warn {
        border-left-color: #D97706;
        background: #FFFBEB;
    }
    .guide-strip {
        background: #F1F5F9;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.85rem;
        font-size: 0.88rem;
        color: #334155;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #EEF2F7;
        border-radius: 8px 8px 0 0;
        padding: 0.55rem 1.1rem;
        font-weight: 600;
        color: #334155;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0F2C4C !important;
        color: #FFFFFF !important;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Utilitarios de formatacao e carregamento em cache
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Carregando modelo e dados salvos...")
def get_cached_bundle(version: str) -> ModelBundle:
    """Carrega os artefatos do modelo uma unica vez por sessao."""
    return load_model_bundle(version=version, models_dir=MODELS_DIR)


def _fmt_br_date(iso_date: str) -> str:
    """Converte data YYYY-MM-DD para DD/MM/YYYY."""
    return pd.Timestamp(iso_date).strftime("%d/%m/%Y")


def _render_kpi_card(label: str, value: str, delta: str, accent: str = "#0F2C4C") -> None:
    """Renderiza um cartao de indicador estilizado."""
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 3px solid {accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta">{delta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _build_forecast_chart(
    history_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    show_events: bool = False,
    title: str = "Histórico do Petróleo Brent e Previsão para os Próximos Dias Úteis",
) -> go.Figure:
    """Constroi grafico Plotly com historico, previsao P50, faixas de risco e Naive."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=history_df["date"],
            y=history_df["price"],
            mode="lines",
            name="Preço histórico (USD/barril)",
            line={"color": "#1E3A5F", "width": 2.0},
            hovertemplate="<b>%{x|%d/%m/%Y}</b><br>Fechamento: USD %{y:.2f}/barril<extra></extra>",
        )
    )

    last_hist_date = history_df["date"].iloc[-1]
    last_hist_price = float(history_df["price"].iloc[-1])

    fc_dates = pd.concat([pd.Series([last_hist_date]), forecast_df["date"]], ignore_index=True)
    p10_vals = [last_hist_price] + forecast_df["p10_usd"].tolist()
    p25_vals = [last_hist_price] + forecast_df["p25_usd"].tolist()
    p50_vals = [last_hist_price] + forecast_df["p50_usd"].tolist()
    p75_vals = [last_hist_price] + forecast_df["p75_usd"].tolist()
    p90_vals = [last_hist_price] + forecast_df["p90_usd"].tolist()
    naive_vals = [last_hist_price] + forecast_df["naive_usd"].tolist()

    fig.add_trace(
        go.Scatter(
            x=pd.concat([fc_dates, fc_dates[::-1]]),
            y=p90_vals + p10_vals[::-1],
            fill="toself",
            fillcolor="rgba(217, 119, 6, 0.16)",
            line={"color": "rgba(217, 119, 6, 0)"},
            hoverinfo="skip",
            name="Faixa P10 a P90 (80% de cobertura)",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=pd.concat([fc_dates, fc_dates[::-1]]),
            y=p75_vals + p25_vals[::-1],
            fill="toself",
            fillcolor="rgba(217, 119, 6, 0.30)",
            line={"color": "rgba(217, 119, 6, 0)"},
            hoverinfo="skip",
            name="Faixa central P25 a P75 (50% de cobertura)",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=fc_dates,
            y=naive_vals,
            mode="lines",
            name="Referência Naive (preço parado em hoje)",
            line={"color": "#64748B", "width": 1.6, "dash": "dot"},
            hovertemplate="<b>%{x|%d/%m/%Y}</b><br>Naive: USD %{y:.2f}/barril<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=fc_dates,
            y=p50_vals,
            mode="lines+markers",
            name="Previsão base (P50)",
            line={"color": "#D97706", "width": 2.8},
            marker={"size": 6, "color": "#B45309"},
            hovertemplate="<b>%{x|%d/%m/%Y}</b><br>Previsão base (P50): USD %{y:.2f}/barril<extra></extra>",
        )
    )

    if show_events:
        macro_events = [
            ("2008-07-03", "Pico 2008"),
            ("2014-11-27", "Choque OPEP 2014"),
            ("2020-04-21", "COVID-19"),
            ("2022-03-08", "Guerra Ucrânia"),
            ("2026-10-30", "Choque 2026"),
        ]
        min_d, max_d = history_df["date"].min(), history_df["date"].max()
        for date_str, label in macro_events:
            ev_dt = pd.Timestamp(date_str)
            if min_d <= ev_dt <= max_d:
                fig.add_vline(x=ev_dt, line_width=1, line_dash="dash", line_color="#94A3B8")
                fig.add_annotation(
                    x=ev_dt,
                    y=1.02,
                    yref="paper",
                    text=label,
                    showarrow=False,
                    font={"size": 10, "color": "#475569"},
                )

    fig.update_layout(
        title={"text": title, "font": {"size": 16, "color": "#0F2C4C"}},
        xaxis_title="Data (dias úteis)",
        yaxis_title="Preço Brent FOB (USD / barril)",
        template="plotly_white",
        hovermode="x unified",
        height=470,
        margin={"l": 20, "r": 20, "t": 55, "b": 35},
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.24, "xanchor": "center", "x": 0.5},
    )
    return fig


def _build_simulator_chart(
    base_fc: pd.DataFrame,
    stress_fc: pd.DataFrame,
    hedge_floor: float,
    hedge_cap: float,
) -> go.Figure:
    """Compara trajetoria base vs. cenario simulado junto aos limites de hedge."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=pd.concat([stress_fc["date"], stress_fc["date"][::-1]]),
            y=stress_fc["p90_usd"].tolist() + stress_fc["p10_usd"].tolist()[::-1],
            fill="toself",
            fillcolor="rgba(185, 28, 28, 0.14)",
            line={"color": "rgba(185, 28, 28, 0)"},
            hoverinfo="skip",
            name="Faixa P10 a P90 (cenário simulado)",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=base_fc["date"],
            y=base_fc["p50_usd"],
            mode="lines+markers",
            name="Previsão base sem choque (P50)",
            line={"color": "#0F2C4C", "width": 2.2, "dash": "dash"},
            marker={"size": 5},
        )
    )

    fig.add_trace(
        go.Scatter(
            x=stress_fc["date"],
            y=stress_fc["p50_usd"],
            mode="lines+markers",
            name="Previsão simulada com choque (P50)",
            line={"color": "#B91C1C", "width": 2.8},
            marker={"size": 6},
        )
    )

    fig.add_hline(
        y=hedge_floor,
        line_dash="dot",
        line_color="#0F766E",
        line_width=2,
        annotation_text=f"Piso de proteção: USD {hedge_floor:.2f}",
        annotation_position="bottom right",
    )
    fig.add_hline(
        y=hedge_cap,
        line_dash="dot",
        line_color="#D97706",
        line_width=2,
        annotation_text=f"Teto de orçamento: USD {hedge_cap:.2f}",
        annotation_position="top right",
    )

    fig.update_layout(
        title={"text": "Cenário Simulado vs. Faixa de Proteção (Hedge)", "font": {"size": 16, "color": "#0F2C4C"}},
        xaxis_title="Data (dias úteis)",
        yaxis_title="Preço Brent Projetado (USD / barril)",
        template="plotly_white",
        hovermode="x unified",
        height=430,
        margin={"l": 20, "r": 20, "t": 50, "b": 35},
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.25, "xanchor": "center", "x": 0.5},
    )
    return fig


# ---------------------------------------------------------------------------
# Aplicacao principal
# ---------------------------------------------------------------------------
def main() -> None:
    """Renderiza a aplicacao Streamlit."""
    try:
        bundle = get_cached_bundle(DEFAULT_MODEL_VERSION)
    except Exception as exc:
        st.error(
            f"Não foi possível carregar os arquivos do modelo em `models/{DEFAULT_MODEL_VERSION}`. "
            f"Detalhes: {exc}"
        )
        st.info("Rode `python -m src.train` no terminal para gerar os arquivos do modelo.")
        st.stop()

    regime = get_market_regime_snapshot(bundle)
    meta = bundle.metadata
    metrics = bundle.metrics
    max_horizon = int(meta["uncertainty_calibration"]["max_horizon"])

    # Barra lateral com controles simples e explicados
    with st.sidebar:
        st.markdown("### Controles da Previsão")
        horizon = st.slider(
            "Quantos dias úteis prever à frente?",
            min_value=1,
            max_value=max_horizon,
            value=10,
            step=1,
            help=(
                "Define o horizonte D+H contado apenas em dias úteis (segunda a sexta). "
                "Ex.: 10 dias úteis equivalem a cerca de duas semanas de pregão."
            ),
        )
        window_choice = st.selectbox(
            "Período histórico exibido no gráfico",
            options=["3 Meses", "6 Meses", "1 Ano", "3 Anos", "Série Completa (1987 a 2026)"],
            index=2,
            help="Altera apenas o zoom do histórico no gráfico. Não muda a previsão.",
        )
        show_macro_events = st.checkbox(
            "Marcar grandes crises no gráfico",
            value=True,
            help="Exibe linhas verticais em eventos marcantes (2008, OPEP 2014, COVID-19, 2022 e 2026).",
        )

        st.divider()
        st.markdown("### Resumo do Modelo no Ar")
        st.caption(
            f"**Modelo escolhido:** {meta['champion_model']}  \n"
            f"**Família:** {meta['champion_family']}  \n"
            f"**Última cotação na base:** {_fmt_br_date(meta['train_end_date'])}  \n"
            f"**Base histórica:** {meta['clean_observations']:,} dias úteis".replace(",", ".")
        )

    # Cabecalho
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">Brent Spot Intelligence: Previsão do Petróleo e Gestão de Risco</div>
            <div class="hero-subtitle">
                Dados oficiais do IpeaData (EIA366_PBRENT366) &bull; Histórico limpo de {_fmt_br_date(meta['train_start_date'])}
                a {_fmt_br_date(meta['train_end_date'])} ({meta['clean_observations']:,} pregões úteis) &bull;
                Previsão com faixas de incerteza calibradas
            </div>
        </div>
        """.replace(",", "."),
        unsafe_allow_html=True,
    )

    # Gera previsao base para o horizonte escolhido
    base_forecast = forecast_multi_horizon(bundle, horizon=horizon)
    d1_row = base_forecast.iloc[0]
    dh_row = base_forecast.iloc[-1]

    comp_df = pd.DataFrame(metrics["model_comparison"])
    champ_row = comp_df.loc[comp_df["model"] == meta["champion_model"]].iloc[0]
    naive_row = comp_df.loc[comp_df["model"] == "Naive (Random Walk)"].iloc[0]

    # Cartoes de resumo no topo
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        sign_d = "+" if regime["daily_change_pct"] >= 0 else ""
        _render_kpi_card(
            "Preço atual (Último fechamento)",
            f"USD {regime['spot_price_usd']:.2f}",
            f"{sign_d}{regime['daily_change_pct']:.2f}% no dia &bull; {_fmt_br_date(regime['last_date'])}",
            accent="#0F2C4C",
        )
    with k2:
        sign_1 = "+" if d1_row["delta_vs_spot_pct"] >= 0 else ""
        _render_kpi_card(
            "Próximo dia útil (D+1)",
            f"USD {d1_row['p50_usd']:.2f}",
            f"{sign_1}{d1_row['delta_vs_spot_pct']:.2f}% vs. hoje &bull; Faixa P10 a P90: {d1_row['p10_usd']:.2f} a {d1_row['p90_usd']:.2f}",
            accent="#D97706",
        )
    with k3:
        sign_h = "+" if dh_row["delta_vs_spot_pct"] >= 0 else ""
        label_h = "Em 1 dia útil (D+1)" if horizon == 1 else f"Em {horizon} dias úteis (D+{horizon})"
        _render_kpi_card(
            label_h,
            f"USD {dh_row['p50_usd']:.2f}",
            f"{sign_h}{dh_row['delta_vs_spot_pct']:.2f}% vs. hoje &bull; Faixa P10 a P90: {dh_row['p10_usd']:.2f} a {dh_row['p90_usd']:.2f}",
            accent="#B45309",
        )
    with k4:
        vol_accent = "#B91C1C" if "Estresse" in regime["volatility_regime"] or "Alta" in regime["volatility_regime"] else "#0F766E"
        _render_kpi_card(
            "Oscilação atual (Volatilidade 21d)",
            f"{regime['vol_annualized_pct']:.1f}% a.a.",
            f"Momento do mercado: <b>{regime['volatility_regime']}</b>",
            accent=vol_accent,
        )
    with k5:
        u_val = float(champ_row["theils_u"])
        u_accent = "#0F766E" if u_val <= 1.0 else "#D97706"
        _render_kpi_card(
            "Erro médio fora da amostra (RMSE)",
            f"USD {champ_row['rmse_usd']:.3f}",
            f"Naive: USD {naive_row['rmse_usd']:.3f} &bull; Theil's U: <b>{u_val:.4f}</b>",
            accent=u_accent,
        )

    st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)

    # 4 abas principais
    tab_forecast, tab_benchmark, tab_simulator, tab_governance = st.tabs(
        [
            "📈 Previsão & Cenários",
            "🧪 Comparação de Modelos",
            "🎛️ Simulador de Risco & Hedge",
            "🛡️ Dados, Limitações & Manutenção",
        ]
    )

    # -----------------------------------------------------------------------
    # ABA 1: Previsao e Cenarios
    # -----------------------------------------------------------------------
    with tab_forecast:
        st.markdown(
            """
            <div class="guide-strip">
                <b>Como ler este gráfico:</b> a linha laranja (<b>P50</b>) mostra a previsão central do modelo.
                A área sombreada (<b>P10 a P90</b>) indica a faixa onde cerca de 80% das cotações tendem a cair,
                ficando mais larga quando o mercado está agitado e mais estreita em dias calmos.
                A linha pontilhada (<b>Naive</b>) mostra a referência mais simples: assumir que o preço continua parado no valor de hoje.
            </div>
            """,
            unsafe_allow_html=True,
        )

        window_days_map = {
            "3 Meses": 63,
            "6 Meses": 126,
            "1 Ano": 252,
            "3 Anos": 756,
            "Série Completa (1987 a 2026)": len(bundle.historical_series),
        }
        hist_slice = bundle.historical_series.tail(window_days_map[window_choice])

        fig_fc = _build_forecast_chart(
            history_df=hist_slice,
            forecast_df=base_forecast,
            show_events=show_macro_events,
        )
        st.plotly_chart(fig_fc, width="stretch")

        spread_h = float(dh_row["band_width_usd"])
        drift_dir = "levemente de alta" if dh_row["delta_vs_spot_pct"] > 0.3 else (
            "levemente de queda" if dh_row["delta_vs_spot_pct"] < -0.3 else "estável (lateral)"
        )
        callout_cls = (
            "callout-box callout-warn"
            if "Estresse" in regime["volatility_regime"] or "Alta" in regime["volatility_regime"]
            else "callout-box"
        )
        st.markdown(
            f"""
            <div class="{callout_cls}">
                <b>Resumo para tomada de decisão ({horizon} dias úteis à frente):</b><br>
                A projeção central (P50) aponta trajetória <b>{drift_dir}</b>, saindo de
                <b>USD {regime['spot_price_usd']:.2f}</b> hoje para <b>USD {dh_row['p50_usd']:.2f}/barril</b>
                ({dh_row['delta_vs_spot_pct']:+.2f}%) em {_fmt_br_date(dh_row['date'].strftime('%Y-%m-%d'))}.
                Como o mercado está em regime de <b>{regime['volatility_regime']}</b> ({regime['vol_annualized_pct']:.1f}% ao ano),
                a faixa de incerteza P10 a P90 chega a <b>USD {spread_h:.2f}/barril</b> de largura
                (indo de <b>USD {dh_row['p10_usd']:.2f}</b> em queda forte até <b>USD {dh_row['p90_usd']:.2f}</b> em alta forte).
                Em momentos de grande oscilação, vale usar toda a faixa P10 a P90 para planejar caixa e limites de proteção (<i>hedge</i>),
                em vez de olhar apenas para o valor central.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("Tabela Dia a Dia das Previsões")
        display_fc = base_forecast.copy()
        display_fc["date"] = display_fc["date"].dt.strftime("%d/%m/%Y")
        display_fc["horizon_step"] = display_fc["horizon_step"].apply(lambda x: f"D+{x}")
        display_fc = display_fc.rename(
            columns={
                "horizon_step": "Horizonte",
                "date": "Data útil",
                "p10_usd": "Cenário de queda P10 (USD)",
                "p25_usd": "Faixa inferior P25 (USD)",
                "p50_usd": "Previsão base P50 (USD)",
                "p75_usd": "Faixa superior P75 (USD)",
                "p90_usd": "Cenário de alta P90 (USD)",
                "naive_usd": "Preço parado Naive (USD)",
                "delta_vs_spot_pct": "Variação vs. hoje (%)",
                "band_width_usd": "Largura P90 menos P10 (USD)",
            }
        )
        st.dataframe(display_fc, width="stretch", hide_index=True)

        csv_bytes = display_fc.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="⬇️ Baixar tabela de previsões (CSV)",
            data=csv_bytes,
            file_name=f"brent_previsao_{horizon}d.csv",
            mime="text/csv",
        )

    # -----------------------------------------------------------------------
    # ABA 2: Validacao Walk-Forward e Comparacao de Modelos
    # -----------------------------------------------------------------------
    with tab_benchmark:
        wf_cfg = metrics["walk_forward_config"]
        st.markdown(
            f"""
            Para testar os modelos de forma realista (sem misturar datas futuras no treino), usamos
            **validação temporal *walk-forward*** em **{wf_cfg['n_splits']} janelas anuais consecutivas**
            ({wf_cfg['test_size_trading_days']} dias úteis cada, somando **{wf_cfg['total_oos_observations']:,} pregões fora da amostra entre 2022 e 2026**).
            Em cada janela, os modelos treinaram apenas com o passado e foram avaliados no ano seguinte.
            """.replace(",", ".")
        )

        st.subheader("Comparação Geral: 3 Famílias de Modelos vs. Referências Simples")
        bench_table = comp_df[
            [
                "model",
                "family",
                "rmse_usd",
                "mae_usd",
                "mape_pct",
                "directional_accuracy_pct",
                "theils_u",
                "rmse_std_across_folds",
            ]
        ].rename(
            columns={
                "model": "Modelo",
                "family": "Família",
                "rmse_usd": "RMSE (USD)",
                "mae_usd": "MAE (USD)",
                "mape_pct": "MAPE (%)",
                "directional_accuracy_pct": "Acerto Direcional (%)",
                "theils_u": "Theil's U (vs. Naive)",
                "rmse_std_across_folds": "Variação do RMSE entre anos",
            }
        )
        st.dataframe(
            bench_table.style.highlight_min(
                subset=["RMSE (USD)", "MAE (USD)", "MAPE (%)", "Theil's U (vs. Naive)"], color="#DCFCE7"
            ).highlight_max(subset=["Acerto Direcional (%)"], color="#DBEAFE"),
            width="stretch",
            hide_index=True,
        )

        with st.expander("O que significa cada métrica da tabela? (clique para abrir)"):
            st.markdown(
                """
                - **RMSE (USD):** erro médio em dólares por barril que pesa mais quando há erros grandes. Quanto menor, melhor.
                - **MAE (USD):** diferença média simples (em dólares) entre o preço previsto e o preço real.
                - **MAPE (%):** erro médio em percentual do preço do barril.
                - **Acerto Direcional (%):** percentual de dias em que o modelo acertou se o preço iria subir ou cair. Como o *Naive* prevê variação zero, usa-se `50,0%` como referência neutra.
                - **Theil's U (vs. Naive):** divide o RMSE do modelo pelo RMSE do *Naive*. Abaixo de `1,00` significa que o modelo superou a regra de repetir o preço de ontem.
                """
            )

        col_left, col_right = st.columns(2)
        with col_left:
            per_fold_df = pd.DataFrame(metrics["per_fold_metrics"])
            per_fold_df["fold_label"] = per_fold_df.apply(
                lambda r: f"Janela {r['fold_id']}<br>({r['test_start'][:4]} a {r['test_end'][:4]})", axis=1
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
                            "width": 3.0 if is_champ else (2.2 if is_naive else 1.6),
                            "dash": "dot" if is_naive else "solid",
                        },
                    )
                )
            fig_folds.update_layout(
                title="Erro (RMSE) em Cada Ano Testado (2022 a 2026)",
                yaxis_title="RMSE fora da amostra (USD/barril)",
                template="plotly_white",
                height=390,
                legend={"orientation": "h", "y": -0.32, "x": 0.5, "xanchor": "center"},
                margin={"l": 15, "r": 15, "t": 45, "b": 40},
            )
            st.plotly_chart(fig_folds, width="stretch")

        with col_right:
            fi_dict: dict[str, float] = metrics.get("feature_importance_gain", {})
            top_fi = pd.DataFrame(
                list(fi_dict.items())[:12], columns=["Variável", "Importância Relativa"]
            ).iloc[::-1]
            fig_fi = go.Figure(
                go.Bar(
                    x=top_fi["Importância Relativa"] * 100.0,
                    y=top_fi["Variável"],
                    orientation="h",
                    marker_color="#153A63",
                    hovertemplate="<b>%{y}</b><br>Peso relativo: %{x:.2f}%<extra></extra>",
                )
            )
            fig_fi.update_layout(
                title="Top 12 Variáveis Mais Usadas pelo Modelo Campeão (LightGBM)",
                xaxis_title="Participação nas decisões das árvores (%)",
                template="plotly_white",
                height=390,
                margin={"l": 15, "r": 15, "t": 45, "b": 40},
            )
            st.plotly_chart(fig_fi, width="stretch")

        st.subheader("Inspeção Visual: Preço Real vs. Previsão no Backtest")
        bt = bundle.backtest_predictions
        fold_options = ["Todos os 5 anos (2022 a 2026)"] + [
            f"Janela {f['fold_id']} ({_fmt_br_date(f['test_start'])} a {_fmt_br_date(f['test_end'])})"
            for f in metrics["fold_boundaries"]
        ]
        sel_col1, sel_col2 = st.columns([1, 1])
        with sel_col1:
            selected_fold = st.selectbox("Escolher período de teste:", options=fold_options)
        with sel_col2:
            model_name_to_slug = {row["model"]: row["slug"] for row in metrics["model_comparison"]}
            selected_model = st.selectbox(
                "Escolher modelo para visualizar:",
                options=list(model_name_to_slug.keys()),
                index=list(model_name_to_slug.keys()).index(meta["champion_model"]),
            )

        bt_view = bt.copy()
        if selected_fold != "Todos os 5 anos (2022 a 2026)":
            fold_num = int(selected_fold.split()[1])
            bt_view = bt_view.loc[bt_view["fold_id"] == fold_num]

        pred_col = f"pred_price_{model_name_to_slug[selected_model]}"
        fig_oos = go.Figure()
        fig_oos.add_trace(
            go.Scatter(
                x=bt_view["target_date"],
                y=bt_view["target_price"],
                mode="lines",
                name="Preço real (USD/barril)",
                line={"color": "#0F2C4C", "width": 2.0},
            )
        )
        fig_oos.add_trace(
            go.Scatter(
                x=bt_view["target_date"],
                y=bt_view[pred_col],
                mode="lines",
                name=f"Previsto D+1 ({selected_model})",
                line={"color": "#D97706", "width": 1.6, "dash": "solid"},
            )
        )
        fig_oos.update_layout(
            title=f"Comparação Dia a Dia (1 pregão à frente): {selected_model}",
            xaxis_title="Data",
            yaxis_title="Preço Brent (USD/barril)",
            template="plotly_white",
            hovermode="x unified",
            height=380,
            margin={"l": 15, "r": 15, "t": 45, "b": 30},
            legend={"orientation": "h", "y": -0.22, "x": 0.5, "xanchor": "center"},
        )
        st.plotly_chart(fig_oos, width="stretch")

    # -----------------------------------------------------------------------
    # ABA 3: Simulador de Sensibilidade e Hedge
    # -----------------------------------------------------------------------
    with tab_simulator:
        st.markdown(
            """
            <div class="guide-strip">
                <b>Para que serve este simulador:</b> teste cenários hipotéticos de choque no preço do barril
                (como uma decisão da OPEP+ ou crise geopolítica) e veja o impacto estimado na receita em dólares e reais,
                além da chance de o preço romper seus limites de proteção financeira (<b>piso</b> e <b>teto de hedge</b>).
            </div>
            """,
            unsafe_allow_html=True,
        )

        s_col1, s_col2, s_col3 = st.columns(3)
        with s_col1:
            shock_pct = st.slider(
                "Choque imediato no preço de hoje (%)",
                min_value=-25.0,
                max_value=35.0,
                value=0.0,
                step=1.0,
                help="Simula uma alta ou queda súbita no preço atual antes de projetar os próximos dias.",
            )
            vol_mult = st.slider(
                "Nível de nervosismo do mercado (multiplicador de volatilidade)",
                min_value=0.7,
                max_value=2.0,
                value=1.0,
                step=0.1,
                help="1,0x mantém a volatilidade atual. Acima de 1,0x simula um mercado ainda mais agitado.",
            )
        with s_col2:
            volume_kbbl = st.number_input(
                "Volume exposto (mil barris por dia útil)",
                min_value=10.0,
                max_value=3000.0,
                value=250.0,
                step=25.0,
                help="Quantidade de petróleo produzida ou comprada por dia útil exposta ao preço Brent.",
            )
            fx_brl = st.number_input(
                "Cotação do dólar usada na conversão (R$/USD)",
                min_value=3.0,
                max_value=9.0,
                value=5.60,
                step=0.10,
                help="Taxa de câmbio usada para converter os valores estimados de dólares para reais.",
            )
        with s_col3:
            default_floor = round(regime["spot_price_usd"] * 0.88, 1)
            default_cap = round(regime["spot_price_usd"] * 1.12, 1)
            hedge_floor = st.number_input(
                "Piso de proteção / Hedge mínimo (USD/barril)",
                min_value=20.0,
                max_value=200.0,
                value=float(default_floor),
                step=1.0,
                help="Preço mínimo desejado para proteger a receita contra quedas fortes.",
            )
            hedge_cap = st.number_input(
                "Teto de orçamento / Hedge máximo (USD/barril)",
                min_value=25.0,
                max_value=250.0,
                value=float(default_cap),
                step=1.0,
                help="Preço máximo previsto em orçamento ou limite superior de compra.",
            )

        if hedge_floor >= hedge_cap:
            st.warning("O Piso de proteção precisa ser menor que o Teto de orçamento. Ajuste os valores acima.")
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

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                _render_kpi_card(
                    f"Valor estimado base ({horizon} dias)",
                    f"USD {impact['revenue_p50_usd_mm']:.1f} MM",
                    f"R$ {impact['revenue_p50_brl_mm']:.1f} MM &bull; {impact['total_volume_kbbl']:,.0f} mil barris".replace(",", "."),
                    accent="#0F2C4C",
                )
            with m2:
                _render_kpi_card(
                    "Risco de queda (Base menos P10)",
                    f"USD {impact['downside_at_risk_usd_mm']:.1f} MM",
                    f"R$ {impact['downside_at_risk_brl_mm']:.1f} MM se ocorrer cenário de queda forte",
                    accent="#B91C1C",
                )
            with m3:
                _render_kpi_card(
                    f"Chance de cair abaixo do piso (D+{horizon})",
                    f"{impact['prob_terminal_below_floor_pct']:.1f}%",
                    f"Faixa P10 fica abaixo do piso em {impact['days_p10_below_floor']} de {horizon} dias",
                    accent="#0F766E",
                )
            with m4:
                _render_kpi_card(
                    f"Chance de passar do teto (D+{horizon})",
                    f"{impact['prob_terminal_above_cap_pct']:.1f}%",
                    f"Faixa P90 passa do teto em {impact['days_p90_above_cap']} de {horizon} dias",
                    accent="#D97706",
                )

            st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)
            st.plotly_chart(
                _build_simulator_chart(base_forecast, stress_fc, hedge_floor, hedge_cap),
                width="stretch",
            )

            scenario_summary = pd.DataFrame(
                [
                    {
                        "Cenário": "P10 (Estresse de queda)",
                        f"Preço em D+{horizon} (USD/barril)": impact["terminal_p10_usd"],
                        f"Total em {horizon} dias (USD milhões)": impact["revenue_p10_usd_mm"],
                        f"Total em {horizon} dias (R$ milhões)": impact["revenue_p10_brl_mm"],
                    },
                    {
                        "Cenário": "P50 (Cenário base)",
                        f"Preço em D+{horizon} (USD/barril)": impact["terminal_p50_usd"],
                        f"Total em {horizon} dias (USD milhões)": impact["revenue_p50_usd_mm"],
                        f"Total em {horizon} dias (R$ milhões)": impact["revenue_p50_brl_mm"],
                    },
                    {
                        "Cenário": "P90 (Estresse de alta)",
                        f"Preço em D+{horizon} (USD/barril)": impact["terminal_p90_usd"],
                        f"Total em {horizon} dias (USD milhões)": impact["revenue_p90_usd_mm"],
                        f"Total em {horizon} dias (R$ milhões)": impact["revenue_p90_brl_mm"],
                    },
                ]
            )
            st.dataframe(scenario_summary, width="stretch", hide_index=True)

    # -----------------------------------------------------------------------
    # ABA 4: Dados, Limitacoes e Manutencao
    # -----------------------------------------------------------------------
    with tab_governance:
        dq = metrics["data_quality_report"]
        stat = metrics["stationarity_tests"]

        g1, g2 = st.columns(2)
        with g1:
            st.subheader("O que encontramos na base do IpeaData")
            st.markdown(
                f"""
                - **Arquivo original:** `{dq['source_file']}` (`{dq['raw_rows']:,}` linhas de {_fmt_br_date(dq['raw_start_date'])} a {_fmt_br_date(dq['raw_end_date'])}, originalmente em ordem invertida).
                - **Início sem cotação:** `{dq['leading_nan_count']}` linhas vazias anteriores a {_fmt_br_date(dq['first_valid_date'])} foram descartadas.
                - **Feriados sem pregão:** `{dq['mid_series_weekday_nan_count']}` dias úteis vazios removidos sem preencher com valores artificiais.
                - **Anomalia de fins de semana (2002 a 2018):** `{dq['weekend_valid_rows_removed']:,}` cotações em sábados e domingos removidas, pois **{dq['weekend_lag4_duplicate_rate'] * 100:.1f}%** repetiam exatamente o preço de 4 dias antes.
                - **Base final usada no treino:** `{dq['clean_rows']:,}` pregões úteis reais ({_fmt_br_date(dq['clean_start_date'])} a {_fmt_br_date(dq['clean_end_date'])}).
                """.replace(",", ".")
            )

        with g2:
            st.subheader("Por que prever variação diária? (Testes ADF e KPSS)")
            stat_df = pd.DataFrame(
                [
                    {
                        "Série testada": stat["price_level"]["series"],
                        "ADF p-valor": stat["price_level"]["adf_pvalue"],
                        "KPSS p-valor": stat["price_level"]["kpss_pvalue"],
                        "Resultado": "Não estacionária (muda de patamar)",
                    },
                    {
                        "Série testada": stat["log_return"]["series"],
                        "ADF p-valor": stat["log_return"]["adf_pvalue"],
                        "KPSS p-valor": stat["log_return"]["kpss_pvalue"],
                        "Resultado": "Estacionária (comportamento estável)",
                    },
                ]
            )
            st.dataframe(stat_df, width="stretch", hide_index=True)
            st.caption(
                "Como o preço em dólar muda muito de patamar ao longo das décadas, o modelo prevê a variação diária "
                "(log-retorno) e depois reconstrói o preço em dólares, evitando previsões negativas ou distorcidas."
            )

        st.divider()
        st.subheader("Limitações e Como Manter o Modelo Atualizado")
        r1, r2, r3 = st.columns(3)
        with r1:
            st.markdown(
                """
                **1. Mercado muito eficiente (*Random Walk*)**
                - O petróleo Brent tem alta liquidez global: o fechamento de hoje já incorpora quase toda a informação pública disponível.
                - Por isso, o maior valor do aplicativo é mostrar **faixas de risco calibradas (P10 a P90)** para orçamento e *hedge*, e não prometer um preço exato para amanhã.
                """
            )
        with r2:
            st.markdown(
                """
                **2. Variáveis externas fora da base**
                - O arquivo do IpeaData traz apenas o histórico do preço do Brent.
                - Eventos externos como cortes da OPEP+, estoques semanais dos EUA, índice do dólar (DXY) e tensões geopolíticas não entram no cálculo e podem gerar saltos bruscos.
                """
            )
        with r3:
            st.markdown(
                """
                **3. Rotina de manutenção (MLOps)**
                - **Retreinamento mensal:** rodar `python -m src.train` com a base atualizada do IpeaData.
                - **Alertas de queda de qualidade:** recalibrar o modelo se o erro RMSE dos últimos 21 pregões passar de `1,15×` o *Naive*, ou se menos de `68%` das cotações reais caírem dentro da faixa `P10 a P90` (meta: `80%`).
                - **Rastreabilidade:** os arquivos salvos em `models/` registram data de corte, parâmetros e hash SHA-256 da base original.
                """
            )

        with st.expander("Ver detalhes técnicos completos do modelo salvo (metadata.json)"):
            st.code(json.dumps(meta, indent=2, ensure_ascii=False), language="json")


if __name__ == "__main__":
    main()
