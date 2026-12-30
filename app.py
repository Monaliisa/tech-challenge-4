"""Executive Decision-Support Dashboard for Brent Crude Oil Price Forecasting.

POSTECH Data Analytics - Phase 4
Consumes versioned artifacts from `models/v1/` via `src.inference` (strict train/serve separation).
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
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
# Page configuration & institutional styling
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
        letter-spacing: 0.05em;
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
    }
    .callout-warn {
        border-left-color: #D97706;
        background: #FFFBEB;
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
# Cached artifact loader
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Carregando artefatos versionados do modelo...")
def get_cached_bundle(version: str) -> ModelBundle:
    """Load versioned model artifacts once per session."""
    return load_model_bundle(version=version, models_dir=MODELS_DIR)


def _render_kpi_card(label: str, value: str, delta: str, accent: str = "#0F2C4C") -> None:
    """Render a clean styled KPI card."""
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
    title: str = "Série Histórica do Petróleo Brent & Projeção Multi-Horizonte",
) -> go.Figure:
    """Build interactive Plotly chart with history, P50 forecast, uncertainty bands, and Naive line."""
    fig = go.Figure()

    # Historical price curve
    fig.add_trace(
        go.Scatter(
            x=history_df["date"],
            y=history_df["price"],
            mode="lines",
            name="Histórico Brent Spot (USD/bbl)",
            line={"color": "#1E3A5F", "width": 2.0},
            hovertemplate="<b>%{x|%d/%m/%Y}</b><br>Spot: USD %{y:.2f}/bbl<extra></extra>",
        )
    )

    last_hist_date = history_df["date"].iloc[-1]
    last_hist_price = float(history_df["price"].iloc[-1])

    # Anchor forecast bands to the latest observed quote for visual continuity
    fc_dates = pd.concat([pd.Series([last_hist_date]), forecast_df["date"]], ignore_index=True)
    p10_vals = [last_hist_price] + forecast_df["p10_usd"].tolist()
    p25_vals = [last_hist_price] + forecast_df["p25_usd"].tolist()
    p50_vals = [last_hist_price] + forecast_df["p50_usd"].tolist()
    p75_vals = [last_hist_price] + forecast_df["p75_usd"].tolist()
    p90_vals = [last_hist_price] + forecast_df["p90_usd"].tolist()
    naive_vals = [last_hist_price] + forecast_df["naive_usd"].tolist()

    # Outer band P10-P90 (80% empirical OOS interval)
    fig.add_trace(
        go.Scatter(
            x=pd.concat([fc_dates, fc_dates[::-1]]),
            y=p90_vals + p10_vals[::-1],
            fill="toself",
            fillcolor="rgba(217, 119, 6, 0.16)",
            line={"color": "rgba(217, 119, 6, 0)"},
            hoverinfo="skip",
            name="Banda P10–P90 (Estresse / Otimista)",
        )
    )

    # Inner band P25-P75 (50% interquartile band)
    fig.add_trace(
        go.Scatter(
            x=pd.concat([fc_dates, fc_dates[::-1]]),
            y=p75_vals + p25_vals[::-1],
            fill="toself",
            fillcolor="rgba(217, 119, 6, 0.30)",
            line={"color": "rgba(217, 119, 6, 0)"},
            hoverinfo="skip",
            name="Banda P25–P75 (Intervalo Central)",
        )
    )

    # Naive Random Walk reference
    fig.add_trace(
        go.Scatter(
            x=fc_dates,
            y=naive_vals,
            mode="lines",
            name="Referência Naive (Random Walk)",
            line={"color": "#64748B", "width": 1.6, "dash": "dot"},
            hovertemplate="<b>%{x|%d/%m/%Y}</b><br>Naive: USD %{y:.2f}/bbl<extra></extra>",
        )
    )

    # P50 point forecast
    fig.add_trace(
        go.Scatter(
            x=fc_dates,
            y=p50_vals,
            mode="lines+markers",
            name="Previsão Base (P50)",
            line={"color": "#D97706", "width": 2.8},
            marker={"size": 6, "color": "#B45309"},
            hovertemplate="<b>%{x|%d/%m/%Y}</b><br>Previsão P50: USD %{y:.2f}/bbl<extra></extra>",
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
        xaxis_title="Data (pregões úteis)",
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
    """Compare baseline vs. stress-tested trajectories alongside hedge trigger levels."""
    fig = go.Figure()

    # Stress outer band
    fig.add_trace(
        go.Scatter(
            x=pd.concat([stress_fc["date"], stress_fc["date"][::-1]]),
            y=stress_fc["p90_usd"].tolist() + stress_fc["p10_usd"].tolist()[::-1],
            fill="toself",
            fillcolor="rgba(185, 28, 28, 0.14)",
            line={"color": "rgba(185, 28, 28, 0)"},
            hoverinfo="skip",
            name="Banda P10–P90 (Cenário Simulado)",
        )
    )

    # Baseline P50
    fig.add_trace(
        go.Scatter(
            x=base_fc["date"],
            y=base_fc["p50_usd"],
            mode="lines+markers",
            name="Trajetória Base (P50 sem choque)",
            line={"color": "#0F2C4C", "width": 2.2, "dash": "dash"},
            marker={"size": 5},
        )
    )

    # Simulated P50
    fig.add_trace(
        go.Scatter(
            x=stress_fc["date"],
            y=stress_fc["p50_usd"],
            mode="lines+markers",
            name="Trajetória Simulada (P50 com estresse)",
            line={"color": "#B91C1C", "width": 2.8},
            marker={"size": 6},
        )
    )

    fig.add_hline(
        y=hedge_floor,
        line_dash="dot",
        line_color="#0F766E",
        line_width=2,
        annotation_text=f"Piso de Hedge: USD {hedge_floor:.2f}",
        annotation_position="bottom right",
    )
    fig.add_hline(
        y=hedge_cap,
        line_dash="dot",
        line_color="#D97706",
        line_width=2,
        annotation_text=f"Teto / Orçamento: USD {hedge_cap:.2f}",
        annotation_position="top right",
    )

    fig.update_layout(
        title={"text": "Simulação de Choques vs. Faixa de Proteção (Hedge)", "font": {"size": 16, "color": "#0F2C4C"}},
        xaxis_title="Data (pregões úteis)",
        yaxis_title="Preço Brent Projetado (USD / barril)",
        template="plotly_white",
        hovermode="x unified",
        height=430,
        margin={"l": 20, "r": 20, "t": 50, "b": 35},
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.25, "xanchor": "center", "x": 0.5},
    )
    return fig


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------
def main() -> None:
    """Render the executive Streamlit application."""
    try:
        bundle = get_cached_bundle(DEFAULT_MODEL_VERSION)
    except Exception as exc:
        st.error(
            f"Falha ao carregar artefatos do modelo (`models/{DEFAULT_MODEL_VERSION}`). "
            f"Detalhes: {exc}"
        )
        st.info("Execute `python -m src.train` no ambiente virtual para gerar os artefatos versionados.")
        st.stop()

    regime = get_market_regime_snapshot(bundle)
    meta = bundle.metadata
    metrics = bundle.metrics
    max_horizon = int(meta["uncertainty_calibration"]["max_horizon"])

    # Sidebar controls
    with st.sidebar:
        st.markdown("### Painel de Controle")
        horizon = st.slider(
            "Horizonte de previsão (dias úteis)",
            min_value=1,
            max_value=max_horizon,
            value=10,
            step=1,
            help="Projeção recursiva de 1 a 15 pregões úteis com bandas calibradas fora da amostra.",
        )
        window_choice = st.selectbox(
            "Janela histórica no gráfico",
            options=["3 Meses", "6 Meses", "1 Ano", "3 Anos", "Série Completa (1987–2026)"],
            index=2,
        )
        show_macro_events = st.checkbox("Exibir marcos históricos no gráfico", value=True)

        st.divider()
        st.markdown("### Artefato em Produção")
        st.caption(
            f"**Versão:** `{bundle.version}`  \n"
            f"**Modelo campeão:** {meta['champion_model']}  \n"
            f"**Família:** {meta['champion_family']}  \n"
            f"**Corte dos dados:** {meta['train_end_date']}  \n"
            f"**Treinado em (UTC):** {meta['trained_at_utc']}"
        )

    # Header banner
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">Brent Spot Intelligence — Modelo Preditivo & Suporte à Decisão</div>
            <div class="hero-subtitle">
                Base oficial IpeaData (EIA366_PBRENT366) &bull; Série saneada de {meta['train_start_date']} a {meta['train_end_date']}
                ({meta['clean_observations']:,} pregões úteis) &bull; Validação Walk-Forward em 5 regimes
            </div>
        </div>
        """.replace(",", "."),
        unsafe_allow_html=True,
    )

    # Run base multi-horizon forecast
    base_forecast = forecast_multi_horizon(bundle, horizon=horizon)
    d1_row = base_forecast.iloc[0]
    dh_row = base_forecast.iloc[-1]

    comp_df = pd.DataFrame(metrics["model_comparison"])
    champ_row = comp_df.loc[comp_df["model"] == meta["champion_model"]].iloc[0]
    naive_row = comp_df.loc[comp_df["model"] == "Naive (Random Walk)"].iloc[0]

    # Top KPI strip
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        sign_d = "+" if regime["daily_change_pct"] >= 0 else ""
        _render_kpi_card(
            "Brent Spot (Último pregão)",
            f"USD {regime['spot_price_usd']:.2f}",
            f"{sign_d}{regime['daily_change_pct']:.2f}% no dia &bull; {regime['last_date']}",
            accent="#0F2C4C",
        )
    with k2:
        sign_1 = "+" if d1_row["delta_vs_spot_pct"] >= 0 else ""
        _render_kpi_card(
            "Previsão D+1 (P50)",
            f"USD {d1_row['p50_usd']:.2f}",
            f"{sign_1}{d1_row['delta_vs_spot_pct']:.2f}% vs. spot &bull; P10–P90: {d1_row['p10_usd']:.2f}–{d1_row['p90_usd']:.2f}",
            accent="#D97706",
        )
    with k3:
        sign_h = "+" if dh_row["delta_vs_spot_pct"] >= 0 else ""
        _render_kpi_card(
            f"Previsão D+{horizon} (P50)",
            f"USD {dh_row['p50_usd']:.2f}",
            f"{sign_h}{dh_row['delta_vs_spot_pct']:.2f}% &bull; Faixa P10–P90: {dh_row['p10_usd']:.2f}–{dh_row['p90_usd']:.2f}",
            accent="#B45309",
        )
    with k4:
        vol_accent = "#B91C1C" if "Estresse" in regime["volatility_regime"] or "Alta" in regime["volatility_regime"] else "#0F766E"
        _render_kpi_card(
            "Volatilidade 21d (Anual.)",
            f"{regime['vol_annualized_pct']:.1f}%",
            f"Regime atual: <b>{regime['volatility_regime']}</b>",
            accent=vol_accent,
        )
    with k5:
        u_val = float(champ_row["theils_u"])
        u_accent = "#0F766E" if u_val <= 1.0 else "#D97706"
        _render_kpi_card(
            "RMSE OOS vs. Naive",
            f"USD {champ_row['rmse_usd']:.3f}",
            f"Naive: USD {naive_row['rmse_usd']:.3f} &bull; Theil's U: <b>{u_val:.4f}</b>",
            accent=u_accent,
        )

    st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)

    # Tabs
    tab_forecast, tab_benchmark, tab_simulator, tab_governance = st.tabs(
        [
            "📈 Projeção Executiva & Cenários",
            "🧪 Validação Walk-Forward & Benchmark",
            "🎛️ Simulador de Sensibilidade & Hedge",
            "🛡️ Governança, Limitações & MLOps",
        ]
    )

    # -----------------------------------------------------------------------
    # TAB 1: Executive Forecast & Uncertainty Scenarios
    # -----------------------------------------------------------------------
    with tab_forecast:
        window_days_map = {
            "3 Meses": 63,
            "6 Meses": 126,
            "1 Ano": 252,
            "3 Anos": 756,
            "Série Completa (1987–2026)": len(bundle.historical_series),
        }
        hist_slice = bundle.historical_series.tail(window_days_map[window_choice])

        fig_fc = _build_forecast_chart(
            history_df=hist_slice,
            forecast_df=base_forecast,
            show_events=show_macro_events,
        )
        st.plotly_chart(fig_fc, width="stretch")

        # Automated executive briefing
        spread_h = float(dh_row["band_width_usd"])
        drift_dir = "levemente altista" if dh_row["delta_vs_spot_pct"] > 0.3 else (
            "levemente baixista" if dh_row["delta_vs_spot_pct"] < -0.3 else "neutra / lateral"
        )
        callout_cls = "callout-box callout-warn" if "Estresse" in regime["volatility_regime"] or "Alta" in regime["volatility_regime"] else "callout-box"
        st.markdown(
            f"""
            <div class="{callout_cls}">
                <b>Leitura Executiva ({horizon} dias úteis):</b>
                A trajetória central (P50) indica postura <b>{drift_dir}</b> até
                <b>USD {dh_row['p50_usd']:.2f}/bbl</b> ({dh_row['delta_vs_spot_pct']:+.2f}% frente ao spot de USD {regime['spot_price_usd']:.2f}).
                Sob o regime atual de <b>{regime['volatility_regime']}</b> ({regime['vol_annualized_pct']:.1f}% a.a.),
                a amplitude de risco P10–P90 atinge <b>USD {spread_h:.2f}/bbl</b> em D+{horizon}
                (USD {dh_row['p10_usd']:.2f} em estresse baixista até USD {dh_row['p90_usd']:.2f} em choque altista).
                Em regimes de alta dispersão, recomenda-se calibrar limites de <i>hedge</i> pelo intervalo P10–P90
                em vez de apoiar decisões apenas na estimativa pontual.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("Tabela de Projeções por Pregão Útil")
        display_fc = base_forecast.copy()
        display_fc["date"] = display_fc["date"].dt.strftime("%d/%m/%Y")
        display_fc = display_fc.rename(
            columns={
                "horizon_step": "D+h",
                "date": "Data Útil",
                "p10_usd": "P10 Estresse (USD)",
                "p25_usd": "P25 (USD)",
                "p50_usd": "P50 Base (USD)",
                "p75_usd": "P75 (USD)",
                "p90_usd": "P90 Otimista (USD)",
                "naive_usd": "Naive RW (USD)",
                "delta_vs_spot_pct": "Δ P50 vs. Spot (%)",
                "band_width_usd": "Amplitude P90–P10 (USD)",
            }
        )
        st.dataframe(display_fc, width="stretch", hide_index=True)

        csv_bytes = display_fc.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="⬇️ Exportar projeção (CSV)",
            data=csv_bytes,
            file_name=f"brent_forecast_{bundle.version}_{horizon}d.csv",
            mime="text/csv",
        )

    # -----------------------------------------------------------------------
    # TAB 2: Walk-Forward Validation & Multi-Family Benchmarks
    # -----------------------------------------------------------------------
    with tab_benchmark:
        wf_cfg = metrics["walk_forward_config"]
        st.markdown(
            f"""
            **Protocolo de Validação Temporal:** `{wf_cfg['mode'].upper()} WALK-FORWARD` com
            **{wf_cfg['n_splits']} folds consecutivos** de **{wf_cfg['test_size_trading_days']} pregões úteis** cada
            (**{wf_cfg['total_oos_observations']:,} observações fora da amostra** cobrindo múltiplos ciclos de 2022 a 2026).
            Todo escalonamento (`RobustScaler`), estimação econométrica e *early stopping* foram executados
            **estritamente dentro da janela de treino** de cada fold — zero vazamento futuro.
            """.replace(",", ".")
        )

        # Model comparison table
        st.subheader("Comparativo Consolidado — 3 Famílias vs. Baselines Ingênuos")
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
                "rmse_std_across_folds": "DP RMSE (Folds)",
            }
        )
        st.dataframe(
            bench_table.style.highlight_min(subset=["RMSE (USD)", "MAE (USD)", "MAPE (%)", "Theil's U (vs. Naive)"], color="#DCFCE7")
            .highlight_max(subset=["Acerto Direcional (%)"], color="#DBEAFE"),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "Nota metodológica: Theil's U = RMSE_modelo / RMSE_Naive (< 1,00 indica superação do Random Walk em erro quadrático). "
            "Para o Naive (Random Walk), que não faz apostas direcionais (taxa de sinal ativo = 0%), reporta-se 50,0% como referência neutra."
        )

        col_left, col_right = st.columns(2)
        with col_left:
            per_fold_df = pd.DataFrame(metrics["per_fold_metrics"])
            per_fold_df["fold_label"] = per_fold_df.apply(
                lambda r: f"Fold {r['fold_id']}<br>({r['test_start'][:4]}–{r['test_end'][:4]})", axis=1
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
                title="Estabilidade do RMSE por Regime Temporal (Walk-Forward)",
                yaxis_title="RMSE Out-of-Sample (USD/bbl)",
                template="plotly_white",
                height=390,
                legend={"orientation": "h", "y": -0.32, "x": 0.5, "xanchor": "center"},
                margin={"l": 15, "r": 15, "t": 45, "b": 40},
            )
            st.plotly_chart(fig_folds, width="stretch")

        with col_right:
            fi_dict: dict[str, float] = metrics.get("feature_importance_gain", {})
            top_fi = pd.DataFrame(
                list(fi_dict.items())[:12], columns=["Feature", "Importância Relativa"]
            ).iloc[::-1]
            fig_fi = go.Figure(
                go.Bar(
                    x=top_fi["Importância Relativa"] * 100.0,
                    y=top_fi["Feature"],
                    orientation="h",
                    marker_color="#153A63",
                    hovertemplate="<b>%{y}</b><br>Ganho relativo: %{x:.2f}%<extra></extra>",
                )
            )
            fig_fi.update_layout(
                title="Top 12 Atributos Causais (Ganho Relativo — LightGBM)",
                xaxis_title="Participação no Ganho (%)",
                template="plotly_white",
                height=390,
                margin={"l": 15, "r": 15, "t": 45, "b": 40},
            )
            st.plotly_chart(fig_fi, width="stretch")

        # OOS Backtest interactive inspection
        st.subheader("Auditoria Out-of-Sample: Realizado vs. Previsto (Walk-Forward)")
        bt = bundle.backtest_predictions
        fold_options = ["Todos os Folds (2022–2026)"] + [
            f"Fold {f['fold_id']} ({f['test_start']} a {f['test_end']})" for f in metrics["fold_boundaries"]
        ]
        sel_col1, sel_col2 = st.columns([1, 1])
        with sel_col1:
            selected_fold = st.selectbox("Filtrar janela OOS:", options=fold_options)
        with sel_col2:
            model_name_to_slug = {row["model"]: row["slug"] for row in metrics["model_comparison"]}
            selected_model = st.selectbox(
                "Modelo para inspeção:",
                options=list(model_name_to_slug.keys()),
                index=list(model_name_to_slug.keys()).index(meta["champion_model"]),
            )

        bt_view = bt.copy()
        if selected_fold != "Todos os Folds (2022–2026)":
            fold_num = int(selected_fold.split()[1])
            bt_view = bt_view.loc[bt_view["fold_id"] == fold_num]

        pred_col = f"pred_price_{model_name_to_slug[selected_model]}"
        fig_oos = go.Figure()
        fig_oos.add_trace(
            go.Scatter(
                x=bt_view["target_date"],
                y=bt_view["target_price"],
                mode="lines",
                name="Realizado (USD/bbl)",
                line={"color": "#0F2C4C", "width": 2.0},
            )
        )
        fig_oos.add_trace(
            go.Scatter(
                x=bt_view["target_date"],
                y=bt_view[pred_col],
                mode="lines",
                name=f"Previsto D+1 — {selected_model}",
                line={"color": "#D97706", "width": 1.6, "dash": "solid"},
            )
        )
        fig_oos.update_layout(
            title=f"Backtest OOS (1 passo à frente): {selected_model}",
            xaxis_title="Data alvo",
            yaxis_title="Preço Brent (USD/bbl)",
            template="plotly_white",
            hovermode="x unified",
            height=380,
            margin={"l": 15, "r": 15, "t": 45, "b": 30},
            legend={"orientation": "h", "y": -0.22, "x": 0.5, "xanchor": "center"},
        )
        st.plotly_chart(fig_oos, width="stretch")

    # -----------------------------------------------------------------------
    # TAB 3: Sensitivity & Executive Financial Simulator
    # -----------------------------------------------------------------------
    with tab_simulator:
        st.markdown(
            "Simule choques exógenos imediatos (ex.: decisão extraordinária da OPEP+, escalada geopolítica ou "
            "desaceleração global) e traduza a trajetória projetada em exposição financeira e gatilhos de *hedge*."
        )

        s_col1, s_col2, s_col3 = st.columns(3)
        with s_col1:
            shock_pct = st.slider(
                "Choque imediato no preço spot (%)",
                min_value=-25.0,
                max_value=35.0,
                value=0.0,
                step=1.0,
            )
            vol_mult = st.slider(
                "Multiplicador de regime de volatilidade",
                min_value=0.7,
                max_value=2.0,
                value=1.0,
                step=0.1,
            )
        with s_col2:
            volume_kbbl = st.number_input(
                "Volume exposto (mil barris / dia útil)",
                min_value=10.0,
                max_value=3000.0,
                value=250.0,
                step=25.0,
            )
            fx_brl = st.number_input(
                "Taxa de câmbio de referência (USD/BRL)",
                min_value=3.0,
                max_value=9.0,
                value=5.60,
                step=0.10,
            )
        with s_col3:
            default_floor = round(regime["spot_price_usd"] * 0.88, 1)
            default_cap = round(regime["spot_price_usd"] * 1.12, 1)
            hedge_floor = st.number_input(
                "Piso de Hedge / Proteção de Receita (USD/bbl)",
                min_value=20.0,
                max_value=200.0,
                value=float(default_floor),
                step=1.0,
            )
            hedge_cap = st.number_input(
                "Teto de Hedge / Orçamento de Compra (USD/bbl)",
                min_value=25.0,
                max_value=250.0,
                value=float(default_cap),
                step=1.0,
            )

        if hedge_floor >= hedge_cap:
            st.warning("O Piso de Hedge deve ser menor que o Teto. Ajuste os limites para simular corretamente.")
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
                    f"Exposição Base P50 ({horizon}d)",
                    f"USD {impact['revenue_p50_usd_mm']:.1f} MM",
                    f"R$ {impact['revenue_p50_brl_mm']:.1f} MM &bull; {impact['total_volume_kbbl']:,.0f} kbbl".replace(",", "."),
                    accent="#0F2C4C",
                )
            with m2:
                _render_kpi_card(
                    "Downside-at-Risk (P50 − P10)",
                    f"USD {impact['downside_at_risk_usd_mm']:.1f} MM",
                    f"R$ {impact['downside_at_risk_brl_mm']:.1f} MM em estresse baixista",
                    accent="#B91C1C",
                )
            with m3:
                _render_kpi_card(
                    f"Prob. < Piso em D+{horizon}",
                    f"{impact['prob_terminal_below_floor_pct']:.1f}%",
                    f"P10 rompe piso em {impact['days_p10_below_floor']} de {horizon} pregões",
                    accent="#0F766E",
                )
            with m4:
                _render_kpi_card(
                    f"Prob. > Teto em D+{horizon}",
                    f"{impact['prob_terminal_above_cap_pct']:.1f}%",
                    f"P90 rompe teto em {impact['days_p90_above_cap']} de {horizon} pregões",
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
                        "Cenário": "P10 — Estresse Baixista",
                        f"Brent D+{horizon} (USD/bbl)": impact["terminal_p10_usd"],
                        f"Exposição {horizon}d (USD MM)": impact["revenue_p10_usd_mm"],
                        f"Exposição {horizon}d (BRL MM)": impact["revenue_p10_brl_mm"],
                    },
                    {
                        "Cenário": "P50 — Cenário Base",
                        f"Brent D+{horizon} (USD/bbl)": impact["terminal_p50_usd"],
                        f"Exposição {horizon}d (USD MM)": impact["revenue_p50_usd_mm"],
                        f"Exposição {horizon}d (BRL MM)": impact["revenue_p50_brl_mm"],
                    },
                    {
                        "Cenário": "P90 — Estresse Altista",
                        f"Brent D+{horizon} (USD/bbl)": impact["terminal_p90_usd"],
                        f"Exposição {horizon}d (USD MM)": impact["revenue_p90_usd_mm"],
                        f"Exposição {horizon}d (BRL MM)": impact["revenue_p90_brl_mm"],
                    },
                ]
            )
            st.dataframe(scenario_summary, width="stretch", hide_index=True)

    # -----------------------------------------------------------------------
    # TAB 4: Governance, Data Audit, Limitations & MLOps
    # -----------------------------------------------------------------------
    with tab_governance:
        dq = metrics["data_quality_report"]
        stat = metrics["stationarity_tests"]

        g1, g2 = st.columns(2)
        with g1:
            st.subheader("Auditoria da Base IpeaData")
            st.markdown(
                f"""
                - **Arquivo fonte:** `{dq['source_file']}` (SHA-256: `{dq['sha256'][:16]}...`)
                - **Registros brutos:** `{dq['raw_rows']:,}` ({dq['raw_start_date']} a {dq['raw_end_date']}, originalmente em ordem decrescente com UTF-8 BOM)
                - **`NaN`s iniciais descartados (pré-início EIA):** `{dq['leading_nan_count']}` (antes de `{dq['first_valid_date']}`)
                - **`NaN`s em feriados úteis:** `{dq['mid_series_weekday_nan_count']}` (removidos sem interpolação para evitar preços artificiais)
                - **Anomalia de fins de semana (2002–2018):** `{dq['weekend_valid_rows_removed']:,}` linhas em sábados/domingos removidas — auditoria programática confirmou **{dq['weekend_lag4_duplicate_rate'] * 100:.1f}%** de duplicação defasada de 4 dias na fonte IpeaData.
                - **Série final saneada:** `{dq['clean_rows']:,}` pregões úteis autênticos (`{dq['clean_start_date']}` a `{dq['clean_end_date']}`).
                """.replace(",", ".")
            )

        with g2:
            st.subheader("Testes Formais de Estacionariedade (ADF & KPSS)")
            stat_df = pd.DataFrame(
                [
                    {
                        "Série": stat["price_level"]["series"],
                        "ADF Stat": stat["price_level"]["adf_statistic"],
                        "ADF p-valor": stat["price_level"]["adf_pvalue"],
                        "KPSS Stat": stat["price_level"]["kpss_statistic"],
                        "KPSS p-valor": stat["price_level"]["kpss_pvalue"],
                        "Diagnóstico": stat["price_level"]["verdict"],
                    },
                    {
                        "Série": stat["log_return"]["series"],
                        "ADF Stat": stat["log_return"]["adf_statistic"],
                        "ADF p-valor": stat["log_return"]["adf_pvalue"],
                        "KPSS Stat": stat["log_return"]["kpss_statistic"],
                        "KPSS p-valor": stat["log_return"]["kpss_pvalue"],
                        "Diagnóstico": stat["log_return"]["verdict"],
                    },
                ]
            )
            st.dataframe(stat_df, width="stretch", hide_index=True)
            st.caption(
                "Por ser integrada de ordem 1 — I(1) — a modelagem ocorre sobre log-retornos estacionários "
                "com reconstrução multiplicativa P_hat(t+1) = P(t)·exp(r_hat), evitando extrapolação inválida em árvores."
            )

        st.divider()
        st.subheader("Limitações Metodológicas, Riscos & Política de MLOps")
        r1, r2, r3 = st.columns(3)
        with r1:
            st.markdown(
                """
                **1. Hipótese de Eficiência & Random Walk**
                - O petróleo Brent é negociado globalmente com altíssima liquidez (ICE Futures).
                - Em horizontes diários univariados, superar o *Random Walk* de forma sustentada é estruturalmente difícil; ganhos pequenos em RMSE ou acurácia direcional não eliminam o ruído intrínseco.
                - **Uso adequado:** gestão de faixas de risco (P10–P90), orçamento e testes de estresse — nunca como sinal autônomo de *trading* especulativo.
                """
            )
        with r2:
            st.markdown(
                """
                **2. Choques Exógenos & Não Estacionariedade**
                - A base IpeaData é estritamente univariada: não incorpora variáveis exógenas em tempo real (cortes da OPEP+, estoques semanais EIA, curva futura *contango/backwardation*, índice DXY e risco geopolítico).
                - Mudanças estruturais de regime (*concept drift*) podem invalidar relações aprendidas em períodos calmos.
                - As bandas adaptativas via volatilidade EWMA mitigam subestimação de risco, mas não antecipam saltos descontínuos (*jumps*).
                """
            )
        with r3:
            st.markdown(
                """
                **3. Monitoramento & Gatilhos de Retreinamento**
                - **Cadência padrão:** retreinamento mensal (`python -m src.train --version vN`) incorporando novos pregões do IpeaData.
                - **Gatilho de drift de erro:** se o RMSE móvel de 21 pregões superar `1,15 × RMSE_Naive` ou se a cobertura empírica da banda P10–P90 cair abaixo de `68%` (meta: `80%`), acionar recalibração imediata.
                - **Rastreabilidade:** cada versão persiste `champion_model.joblib`, `metrics.json`, `metadata.json` (com SHA-256 dos dados) e `feature_window.parquet`.
                """
            )

        with st.expander("Inspecionar metadados completos do artefato (metadata.json)"):
            st.code(json.dumps(meta, indent=2, ensure_ascii=False), language="json")


if __name__ == "__main__":
    main()
