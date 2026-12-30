"""Multi-family Brent forecasting models with strict leak-free fitting and calibration."""

from __future__ import annotations

import copy
import warnings
from abc import ABC, abstractmethod
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from statsmodels.tsa.arima.model import ARIMA

from src.config import RANDOM_SEED

MAX_DAILY_LOG_RETURN_CLIP = 0.08  # Guardrail (~8% single-day predicted drift cap)


class BaseBrentForecaster(ABC):
    """Unified interface for all Brent log-return forecasting models."""

    name: str
    family: str
    description: str

    @abstractmethod
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        train_returns_series: pd.Series | None = None,
    ) -> BaseBrentForecaster:
        """Fit model strictly on training data."""

    @abstractmethod
    def predict_return(
        self,
        X: pd.DataFrame,
        history_returns: pd.Series | None = None,
    ) -> np.ndarray:
        """Predict next-trading-day log-return(s) aligned with rows of X."""

    def get_hyperparameters(self) -> dict[str, Any]:
        """Return model hyperparameters for metadata auditing."""
        return {}


class NaiveRandomWalkForecaster(BaseBrentForecaster):
    """Naive Random Walk baseline: E[r_{t+1}] = 0 => P_hat_{t+1} = P_t."""

    def __init__(self) -> None:
        self.name = "Naive (Random Walk)"
        self.family = "Baseline"
        self.description = "Passeio aleatório sem deriva: previsão igual à última cotação observada."

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        train_returns_series: pd.Series | None = None,
    ) -> NaiveRandomWalkForecaster:
        return self

    def predict_return(
        self,
        X: pd.DataFrame,
        history_returns: pd.Series | None = None,
    ) -> np.ndarray:
        return np.zeros(len(X), dtype=float)


class DriftBaselineForecaster(BaseBrentForecaster):
    """Expanding-mean log-return drift baseline (Random Walk with Drift)."""

    def __init__(self) -> None:
        self.name = "Random Walk com Drift"
        self.family = "Baseline"
        self.description = "Passeio aleatório com taxa média histórica de retorno estimada no treino."
        self.drift_: float = 0.0

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        train_returns_series: pd.Series | None = None,
    ) -> DriftBaselineForecaster:
        self.drift_ = float(np.mean(y_train))
        return self

    def predict_return(
        self,
        X: pd.DataFrame,
        history_returns: pd.Series | None = None,
    ) -> np.ndarray:
        return np.full(len(X), self.drift_, dtype=float)

    def get_hyperparameters(self) -> dict[str, Any]:
        return {"estimated_drift": round(self.drift_, 6)}


class EconometricARIMAForecaster(BaseBrentForecaster):
    """Classical univariate ARIMA(p, 0, q) on log-returns (equiv. ARIMA(p,1,q) on log-price).

    Parameters are estimated exclusively on the training fold. Out-of-sample 1-step-ahead
    predictions filter causally through the frozen Kalman state-space representation via
    `results.apply(..., refit=False)`, ensuring zero parameter leakage.
    """

    def __init__(self, order: tuple[int, int, int] = (2, 0, 1)) -> None:
        self.order = order
        self.name = f"ARIMA({order[0]},1,{order[2]}) [Econométrico]"
        self.family = "Estatístico / Econométrico"
        self.description = (
            f"Modelo econométrico clássico ARIMA({order[0]},1,{order[2]}) em log-preços "
            "(estimado via máxima verossimilhança nos log-retornos com filtro de Kalman causal)."
        )
        self.fitted_result_: Any = None
        self.train_tail_: np.ndarray = np.array([], dtype=float)

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        train_returns_series: pd.Series | None = None,
    ) -> EconometricARIMAForecaster:
        series = (
            train_returns_series.dropna().to_numpy(dtype=float)
            if train_returns_series is not None
            else y_train.dropna().to_numpy(dtype=float)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ARIMA(series, order=self.order, trend="c")
            self.fitted_result_ = model.fit()
        self.train_tail_ = series[-50:].copy()
        return self

    def predict_return(
        self,
        X: pd.DataFrame,
        history_returns: pd.Series | None = None,
    ) -> np.ndarray:
        if self.fitted_result_ is None:
            raise RuntimeError("EconometricARIMAForecaster não foi treinado antes da inferência.")

        # Batch walk-forward evaluation: `X["ret_1d"]` holds r_t observed at close t.
        # Applying frozen parameters to [train_tail, r_t...] yields 1-step forecast for r_{t+1}.
        if history_returns is not None and len(X) == 1:
            obs = history_returns.dropna().to_numpy(dtype=float)[-60:]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                filtered = self.fitted_result_.apply(obs, refit=False)
                pred = float(filtered.forecast(steps=1)[0])
            return np.array([np.clip(pred, -MAX_DAILY_LOG_RETURN_CLIP, MAX_DAILY_LOG_RETURN_CLIP)])

        if "ret_1d" not in X.columns:
            raise ValueError("Coluna 'ret_1d' obrigatória para predição causal do ARIMA.")

        eval_returns = X["ret_1d"].to_numpy(dtype=float)
        combined = np.concatenate([self.train_tail_, eval_returns])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            filtered = self.fitted_result_.apply(combined, refit=False)
            # fittedvalues[k] is E[r_k | r_{0..k-1}]. For row i predicting r_{t+1}, we want
            # the 1-step forecast conditioned on combined[: len(train_tail) + i + 1].
            # Shift by appending a dummy step or calling forecast for the last step:
            preds_in = filtered.fittedvalues[len(self.train_tail_) + 1 :]
            last_pred = float(filtered.forecast(steps=1)[0])
        preds = np.concatenate([preds_in, np.array([last_pred])])
        return np.clip(preds, -MAX_DAILY_LOG_RETURN_CLIP, MAX_DAILY_LOG_RETURN_CLIP)

    def get_hyperparameters(self) -> dict[str, Any]:
        params = {"order_on_log_returns": list(self.order), "equivalent_log_price_order": [self.order[0], 1, self.order[2]]}
        if self.fitted_result_ is not None:
            params["aic"] = round(float(self.fitted_result_.aic), 2)
        return params


class EconometricRidgeARXForecaster(BaseBrentForecaster):
    """Regularized linear econometric ARX model (Ridge regression over causal lags & vol)."""

    def __init__(self, alpha: float = 1500.0) -> None:
        self.alpha = alpha
        self.name = "Ridge-ARX [Econométrico Regularizado]"
        self.family = "Estatístico / Econométrico"
        self.description = (
            "Modelo linear autoregressivo multivariado com penalização L2 (Ridge) e "
            "escalonamento robusto ajustado exclusivamente dentro de cada janela de treino."
        )
        self.pipeline_: Pipeline | None = None
        self.feature_names_: list[str] = []

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        train_returns_series: pd.Series | None = None,
    ) -> EconometricRidgeARXForecaster:
        self.feature_names_ = list(X_train.columns)
        self.pipeline_ = Pipeline(
            steps=[
                ("scaler", RobustScaler()),
                ("ridge", Ridge(alpha=self.alpha, random_state=RANDOM_SEED)),
            ]
        )
        self.pipeline_.fit(X_train, y_train)
        return self

    def predict_return(
        self,
        X: pd.DataFrame,
        history_returns: pd.Series | None = None,
    ) -> np.ndarray:
        if self.pipeline_ is None:
            raise RuntimeError("EconometricRidgeARXForecaster não foi treinado.")
        preds = self.pipeline_.predict(X[self.feature_names_])
        return np.clip(preds, -MAX_DAILY_LOG_RETURN_CLIP, MAX_DAILY_LOG_RETURN_CLIP)

    def get_hyperparameters(self) -> dict[str, Any]:
        return {"alpha": self.alpha, "scaler": "RobustScaler"}


class LightGBMForecaster(BaseBrentForecaster):
    """Regularized Gradient Boosting (LightGBM) with chronological inner early stopping."""

    def __init__(
        self,
        n_estimators: int = 400,
        learning_rate: float = 0.015,
        max_depth: int = 3,
        num_leaves: int = 7,
        min_child_samples: int = 100,
        reg_alpha: float = 1.5,
        reg_lambda: float = 15.0,
        subsample: float = 0.8,
        colsample_bytree: float = 0.7,
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state

        self.name = "LightGBM [Boosting Tabular]"
        self.family = "Boosting Tabular"
        self.description = (
            "Gradient Boosting regularizado em árvores rasas sobre features temporais causais "
            "com early stopping estritamente cronológico."
        )
        self.model_: lgb.LGBMRegressor | None = None
        self.best_iteration_: int = n_estimators
        self.feature_names_: list[str] = []

    def _base_params(self, n_estimators: int) -> dict[str, Any]:
        return {
            "objective": "regression",
            "n_estimators": n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "num_leaves": self.num_leaves,
            "min_child_samples": self.min_child_samples,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "subsample": self.subsample,
            "subsample_freq": 1,
            "colsample_bytree": self.colsample_bytree,
            "random_state": self.random_state,
            "n_jobs": 1,
            "verbose": -1,
        }

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        train_returns_series: pd.Series | None = None,
    ) -> LightGBMForecaster:
        self.feature_names_ = list(X_train.columns)
        split_idx = int(len(X_train) * 0.85)
        X_sub, y_sub = X_train.iloc[:split_idx], y_train.iloc[:split_idx]
        X_val, y_val = X_train.iloc[split_idx:], y_train.iloc[split_idx:]

        probe = lgb.LGBMRegressor(**self._base_params(self.n_estimators))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            probe.fit(
                X_sub,
                y_sub,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
            )
        best_iter = int(probe.best_iteration_ or 30)
        self.best_iteration_ = max(15, min(best_iter, self.n_estimators))

        # Refit on full training fold using the chronologically selected iteration count
        self.model_ = lgb.LGBMRegressor(**self._base_params(self.best_iteration_))
        self.model_.fit(X_train, y_train)
        return self

    def predict_return(
        self,
        X: pd.DataFrame,
        history_returns: pd.Series | None = None,
    ) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("LightGBMForecaster não foi treinado.")
        preds = self.model_.predict(X[self.feature_names_])
        return np.clip(preds, -MAX_DAILY_LOG_RETURN_CLIP, MAX_DAILY_LOG_RETURN_CLIP)

    def get_feature_importance(self) -> dict[str, float]:
        """Return normalized gain-based feature importances."""
        if self.model_ is None:
            return {}
        raw_imp = self.model_.booster_.feature_importance(importance_type="gain")
        total = float(np.sum(raw_imp)) or 1.0
        return {
            feat: round(float(val / total), 5)
            for feat, val in sorted(
                zip(self.feature_names_, raw_imp), key=lambda item: item[1], reverse=True
            )
        }

    def get_hyperparameters(self) -> dict[str, Any]:
        return {
            "selected_n_estimators": self.best_iteration_,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "num_leaves": self.num_leaves,
            "min_child_samples": self.min_child_samples,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
        }


class NeuralMLPForecaster(BaseBrentForecaster):
    """Regularized sequential-window MLP with strict chronological early stopping.

    Unlike scikit-learn's built-in `early_stopping=True` (which uses a random validation
    split), this implementation performs epoch-by-epoch validation on the trailing 15%
    of the training fold in chronological order and restores the best weights.
    """

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] = (32, 16),
        alpha: float = 8.0,
        learning_rate_init: float = 1e-3,
        max_epochs: int = 120,
        patience: int = 12,
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.max_epochs = max_epochs
        self.patience = patience
        self.random_state = random_state

        self.name = "MLP Sequencial Regularizado [Neural]"
        self.family = "Neural / Sequencial Regularizado"
        self.description = (
            "Rede neural densa sobre janela temporal de lags/volatilidade com penalização L2 "
            "forte, RobustScaler por fold e early stopping estritamente cronológico."
        )
        self.scaler_: RobustScaler | None = None
        self.mlp_: MLPRegressor | None = None
        self.best_epoch_: int = 0
        self.feature_names_: list[str] = []

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        train_returns_series: pd.Series | None = None,
    ) -> NeuralMLPForecaster:
        self.feature_names_ = list(X_train.columns)
        split_idx = int(len(X_train) * 0.85)

        scaler = RobustScaler()
        X_sub_scaled = np.clip(scaler.fit_transform(X_train.iloc[:split_idx]), -8.0, 8.0)
        X_val_scaled = np.clip(scaler.transform(X_train.iloc[split_idx:]), -8.0, 8.0)
        y_sub = y_train.iloc[:split_idx].to_numpy(dtype=float)
        y_val = y_train.iloc[split_idx:].to_numpy(dtype=float)

        mlp = MLPRegressor(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation="relu",
            solver="adam",
            alpha=self.alpha,
            batch_size=128,
            learning_rate_init=self.learning_rate_init,
            max_iter=1,
            warm_start=True,
            shuffle=False,
            random_state=self.random_state,
        )

        best_val_mse = float("inf")
        best_state: tuple[list[np.ndarray], list[np.ndarray]] | None = None
        best_epoch = 1
        no_improve = 0

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for epoch in range(1, self.max_epochs + 1):
                mlp.fit(X_sub_scaled, y_sub)
                val_preds = mlp.predict(X_val_scaled)
                val_mse = float(np.mean((val_preds - y_val) ** 2))
                if val_mse < best_val_mse - 1e-9:
                    best_val_mse = val_mse
                    best_epoch = epoch
                    best_state = (copy.deepcopy(mlp.coefs_), copy.deepcopy(mlp.intercepts_))
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= self.patience:
                        break

        if best_state is not None:
            mlp.coefs_, mlp.intercepts_ = best_state

        self.scaler_ = scaler
        self.mlp_ = mlp
        self.best_epoch_ = best_epoch
        return self

    def predict_return(
        self,
        X: pd.DataFrame,
        history_returns: pd.Series | None = None,
    ) -> np.ndarray:
        if self.scaler_ is None or self.mlp_ is None:
            raise RuntimeError("NeuralMLPForecaster não foi treinado.")
        X_scaled = np.clip(self.scaler_.transform(X[self.feature_names_]), -8.0, 8.0)
        preds = self.mlp_.predict(X_scaled)
        return np.clip(preds, -MAX_DAILY_LOG_RETURN_CLIP, MAX_DAILY_LOG_RETURN_CLIP)

    def get_hyperparameters(self) -> dict[str, Any]:
        return {
            "hidden_layer_sizes": list(self.hidden_layer_sizes),
            "alpha_l2": self.alpha,
            "learning_rate_init": self.learning_rate_init,
            "selected_epoch": self.best_epoch_,
            "early_stopping": "chronological_15pct_tail",
        }


def build_candidate_models() -> list[BaseBrentForecaster]:
    """Instantiate the full benchmark suite: 2 baselines + 3 distinct model families."""
    return [
        NaiveRandomWalkForecaster(),
        DriftBaselineForecaster(),
        EconometricARIMAForecaster(order=(2, 0, 1)),
        EconometricRidgeARXForecaster(alpha=1500.0),
        LightGBMForecaster(),
        NeuralMLPForecaster(),
    ]


def calibrate_horizon_uncertainty(
    backtest_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    champion_col: str,
    max_horizon: int = 15,
) -> dict[str, Any]:
    """Calibrate heteroskedasticity-aware empirical quantiles (P10..P90) per horizon OOS.

    Uses out-of-sample walk-forward origins to compute multi-step cumulative log-return
    errors standardized by each origin's causal 21-day EWMA volatility. At inference time,
    bands scale dynamically with current market volatility and widen naturally with horizon h.
    """
    price_map = clean_df.set_index("date")["price"].sort_index()
    dates_index = price_map.index.to_numpy()
    date_to_pos = {dt: idx for idx, dt in enumerate(dates_index)}

    oos = backtest_df.sort_values("date").reset_index(drop=True)
    origin_dates = pd.to_datetime(oos["date"])
    pred_1d_ret = oos[champion_col].to_numpy(dtype=float)
    vol_21 = np.maximum(oos["ewma_vol_21d"].to_numpy(dtype=float), 0.005)

    quantiles_by_horizon: dict[str, dict[str, float]] = {}
    coverage_p10_p90_h1: float = 80.0

    for h in range(1, max_horizon + 1):
        z_residuals: list[float] = []
        for idx, dt in enumerate(origin_dates):
            pos = date_to_pos.get(np.datetime64(dt))
            if pos is None or pos + h >= len(dates_index):
                continue
            p_origin = float(price_map.iloc[pos])
            p_future = float(price_map.iloc[pos + h])
            actual_cum_ret = float(np.log(p_future / p_origin))
            # Expected cumulative drift decays gently over horizon h (mean-reverting AR drift)
            expected_cum_ret = float(pred_1d_ret[idx]) * (1.0 - 0.85**h) / (1.0 - 0.85)
            z = (actual_cum_ret - expected_cum_ret) / float(vol_21[idx])
            z_residuals.append(z)

        arr = np.asarray(z_residuals, dtype=float)
        q10, q25, q50, q75, q90 = np.quantile(arr, [0.10, 0.25, 0.50, 0.75, 0.90])
        quantiles_by_horizon[str(h)] = {
            "q10": round(float(q10), 4),
            "q25": round(float(q25), 4),
            "q50": round(float(q50), 4),
            "q75": round(float(q75), 4),
            "q90": round(float(q90), 4),
            "n_samples": int(len(arr)),
        }
        if h == 1 and len(arr) > 0:
            inside = (arr >= q10) & (arr <= q90)
            coverage_p10_p90_h1 = round(float(np.mean(inside) * 100.0), 2)

    return {
        "method": "empirical_oos_volatility_scaled_quantiles",
        "max_horizon": max_horizon,
        "oos_h1_p10_p90_coverage_pct": coverage_p10_p90_h1,
        "quantiles_by_horizon": quantiles_by_horizon,
    }
