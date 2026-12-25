"""Walk-forward LightGBM strategy for daily OHLCV data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


TRADING_DAYS = 252
REQUIRED_COLUMNS = ["date", "open", "high", "low", "close", "volume"]
FEATURE_COLUMNS = [
    "return_1",
    "return_5",
    "return_10",
    "return_20",
    "return_60",
    "volatility_5",
    "volatility_20",
    "volatility_60",
    "volume_change_1",
    "volume_ratio_20",
    "volume_ratio_60",
    "intraday_range",
    "close_open_return",
    "close_sma_20",
    "close_sma_50",
    "rsi_14",
]


def validate_ohlcv(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize and validate a daily OHLCV frame."""
    data = data.copy()
    data.columns = data.columns.str.strip().str.lower()
    missing = set(REQUIRED_COLUMNS) - set(data.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")

    data = data[REQUIRED_COLUMNS].copy()
    data["date"] = pd.to_datetime(data["date"], errors="raise")
    if data["date"].isna().any():
        raise ValueError("Dates cannot be empty")
    for column in REQUIRED_COLUMNS[1:]:
        data[column] = pd.to_numeric(data[column], errors="raise")
    data = data.sort_values("date").reset_index(drop=True)

    if data.empty:
        raise ValueError("CSV contains no price rows")
    if data["date"].duplicated().any():
        raise ValueError("CSV contains duplicate dates")
    if not np.isfinite(data[REQUIRED_COLUMNS[1:]].to_numpy(dtype=float)).all():
        raise ValueError("OHLCV values must all be finite numbers")
    if (data[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")
    if (data["volume"] < 0).any():
        raise ValueError("Volume cannot be negative")
    if (data["high"] < data[["open", "low", "close"]].max(axis=1)).any():
        raise ValueError("High must be at least open, low, and close")
    if (data["low"] > data[["open", "high", "close"]].min(axis=1)).any():
        raise ValueError("Low must be at most open, high, and close")
    return data


def load_ohlcv(path: str | Path) -> pd.DataFrame:
    """Load a CSV with date, open, high, low, close, and volume columns."""
    return validate_ohlcv(pd.read_csv(path))


def make_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Build close-of-day features and a next-open-to-open training target.

    The signal is formed after close t, entered at open t+1, and exited at
    open t+2. This avoids assuming that a signal using close t can trade at
    that same close.
    """
    data = validate_ohlcv(data)
    close_returns = data["close"].pct_change(fill_method=None)
    features = pd.DataFrame(index=data.index)
    for period in (1, 5, 10, 20, 60):
        features[f"return_{period}"] = data["close"].pct_change(
            period, fill_method=None
        )
    for period in (5, 20, 60):
        features[f"volatility_{period}"] = close_returns.rolling(period).std(ddof=0)

    volume_average_20 = data["volume"].rolling(20).mean()
    volume_average_60 = data["volume"].rolling(60).mean()
    features["volume_change_1"] = data["volume"].pct_change(fill_method=None)
    features["volume_ratio_20"] = data["volume"] / volume_average_20 - 1
    features["volume_ratio_60"] = data["volume"] / volume_average_60 - 1
    features["intraday_range"] = (data["high"] - data["low"]) / data["close"]
    features["close_open_return"] = data["close"] / data["open"] - 1
    features["close_sma_20"] = data["close"] / data["close"].rolling(20).mean() - 1
    features["close_sma_50"] = data["close"] / data["close"].rolling(50).mean() - 1

    price_change = data["close"].diff()
    average_gain = price_change.clip(lower=0).rolling(14).mean()
    average_loss = -price_change.clip(upper=0).rolling(14).mean()
    relative_strength = average_gain / average_loss
    rsi = 100 - 100 / (1 + relative_strength)
    rsi = rsi.mask((average_gain > 0) & (average_loss == 0), 100)
    features["rsi_14"] = rsi.mask((average_gain == 0) & (average_loss == 0), 50)

    result = pd.concat(
        [
            data[["date"]].rename(columns={"date": "signal_date"}),
            data["date"].shift(-1).rename("entry_date"),
            data["date"].shift(-2).rename("exit_date"),
            features,
            (data["open"].shift(-2) / data["open"].shift(-1) - 1).rename(
                "forward_return"
            ),
        ],
        axis=1,
    )
    result[FEATURE_COLUMNS + ["forward_return"]] = result[
        FEATURE_COLUMNS + ["forward_return"]
    ].replace([np.inf, -np.inf], np.nan)
    return result.dropna().reset_index(drop=True)


def _validate_backtest_parameters(
    threshold: float,
    cost_bps: float,
    target_volatility: float,
    max_leverage: float,
    risk_free_rate: float,
) -> None:
    values = [threshold, cost_bps, target_volatility, max_leverage, risk_free_rate]
    if not np.isfinite(values).all():
        raise ValueError("Backtest parameters must all be finite")
    if cost_bps < 0:
        raise ValueError("cost_bps cannot be negative")
    if target_volatility <= 0:
        raise ValueError("target_volatility must be greater than zero")
    if max_leverage <= 0:
        raise ValueError("max_leverage must be greater than zero")
    if risk_free_rate <= -1:
        raise ValueError("risk_free_rate must be greater than -1")


def evaluate_strategy(
    forward_returns: pd.Series,
    predictions: np.ndarray,
    realized_volatility: pd.Series,
    threshold: float = 0.0,
    cost_bps: float = 5.0,
    target_volatility: float = 0.15,
    max_leverage: float = 1.0,
    risk_free_rate: float = 0.0,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Size long/flat positions, charge turnover costs, and summarize results."""
    _validate_backtest_parameters(
        threshold, cost_bps, target_volatility, max_leverage, risk_free_rate
    )
    if (
        len(forward_returns) == 0
        or len(forward_returns) != len(predictions)
        or len(forward_returns) != len(realized_volatility)
    ):
        raise ValueError("Returns, predictions, and volatility need equal nonzero lengths")
    if (
        not np.isfinite(forward_returns.to_numpy()).all()
        or not np.isfinite(predictions).all()
        or not np.isfinite(realized_volatility.to_numpy()).all()
        or (realized_volatility < 0).any()
    ):
        raise ValueError("Returns and predictions must be finite; volatility cannot be negative")

    predicted = pd.Series(predictions, index=forward_returns.index, dtype=float)
    volatility = realized_volatility.astype(float)
    annualized_volatility = volatility * np.sqrt(TRADING_DAYS)
    raw_exposure = target_volatility / annualized_volatility.replace(0, np.nan)
    raw_exposure = raw_exposure.fillna(max_leverage).clip(upper=max_leverage)
    position = raw_exposure.where(predicted > threshold, 0.0)
    turnover = position.diff().abs()
    turnover.iloc[0] = abs(position.iloc[0])
    transaction_cost = turnover * (cost_bps / 10_000)
    strategy_returns = position * forward_returns - transaction_cost
    if (strategy_returns <= -1).any():
        raise ValueError(
            "A test-period loss would wipe out the portfolio; reduce max_leverage "
            "or review the input data and trading-cost assumptions"
        )
    benchmark_returns = forward_returns.copy()
    strategy_equity = (1 + strategy_returns).cumprod()
    benchmark_equity = (1 + benchmark_returns).cumprod()
    running_peak = np.maximum.accumulate(
        np.concatenate(([1.0], strategy_equity.to_numpy()))
    )[1:]
    drawdown = strategy_equity.to_numpy() / running_peak - 1

    risk_free_daily = (1 + risk_free_rate) ** (1 / TRADING_DAYS) - 1
    excess_returns = strategy_returns - risk_free_daily
    periods = len(strategy_returns)
    daily_volatility = strategy_returns.std(ddof=1) if periods > 1 else 0.0
    downside_deviation = np.sqrt(np.square(excess_returns.clip(upper=0)).mean())
    strategy_total_return = float(strategy_equity.iloc[-1] - 1)
    benchmark_total_return = float(benchmark_equity.iloc[-1] - 1)
    annualized_return = (
        float(strategy_equity.iloc[-1] ** (TRADING_DAYS / periods) - 1)
        if strategy_equity.iloc[-1] > 0
        else float("nan")
    )
    benchmark_annualized_return = (
        float(benchmark_equity.iloc[-1] ** (TRADING_DAYS / periods) - 1)
        if benchmark_equity.iloc[-1] > 0
        else float("nan")
    )
    max_drawdown = float(np.min(drawdown))

    results = pd.DataFrame(
        {
            "forward_return": forward_returns,
            "prediction": predicted,
            "realized_volatility": volatility,
            "position": position,
            "turnover": turnover,
            "transaction_cost": transaction_cost,
            "strategy_return": strategy_returns,
            "benchmark_return": benchmark_returns,
            "strategy_equity": strategy_equity,
            "benchmark_equity": benchmark_equity,
        }
    )
    metrics = {
        "strategy_total_return": strategy_total_return,
        "strategy_annualized_return": annualized_return,
        "benchmark_total_return": benchmark_total_return,
        "benchmark_annualized_return": benchmark_annualized_return,
        "annualized_volatility": float(daily_volatility * np.sqrt(TRADING_DAYS)),
        "annualized_sharpe": (
            float(excess_returns.mean() / daily_volatility * np.sqrt(TRADING_DAYS))
            if daily_volatility > 0
            else 0.0
        ),
        "annualized_sortino": (
            float(excess_returns.mean() / downside_deviation * np.sqrt(TRADING_DAYS))
            if downside_deviation > 0
            else 0.0
        ),
        "max_drawdown": max_drawdown,
        "calmar_ratio": (
            float(annualized_return / abs(max_drawdown))
            if max_drawdown < 0 and np.isfinite(annualized_return)
            else 0.0
        ),
        "average_exposure": float(position.mean()),
        "time_in_market": float((position > 0).mean()),
        "total_turnover": float(turnover.sum()),
        "entry_count": float(((position > 0) & (position.shift(fill_value=0) == 0)).sum()),
        "test_periods": float(periods),
    }
    return results, metrics


def run_backtest(
    data: pd.DataFrame,
    threshold: float = 0.0,
    cost_bps: float = 5.0,
    target_volatility: float = 0.15,
    max_leverage: float = 1.0,
    min_train_size: int = 252,
    refit_every: int = 20,
    risk_free_rate: float = 0.0,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run expanding-window walk-forward predictions with purged target overlap."""
    _validate_backtest_parameters(
        threshold, cost_bps, target_volatility, max_leverage, risk_free_rate
    )
    if min_train_size < 40:
        raise ValueError("min_train_size must be at least 40")
    if refit_every < 1:
        raise ValueError("refit_every must be at least 1")

    dataset = make_dataset(data)
    first_test_index = min_train_size + 1
    if len(dataset) <= first_test_index:
        raise ValueError(
            f"Need more data: found {len(dataset)} usable rows, "
            f"but min_train_size={min_train_size} requires at least "
            f"{first_test_index + 1}"
        )

    test_predictions = np.empty(len(dataset) - first_test_index, dtype=float)
    feature_importances = np.zeros(len(FEATURE_COLUMNS), dtype=float)
    fit_count = 0
    for start in range(first_test_index, len(dataset), refit_every):
        stop = min(start + refit_every, len(dataset))
        # The immediately preceding row's target exits after this signal;
        # all earlier training targets have matured by the first test close.
        train = dataset.iloc[: start - 1]
        test = dataset.iloc[start:stop]
        model = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=20,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=1,
            verbosity=-1,
        )
        model.fit(train[FEATURE_COLUMNS], train["forward_return"])
        offset = start - first_test_index
        test_predictions[offset : offset + len(test)] = model.predict(
            test[FEATURE_COLUMNS]
        )
        importance = model.feature_importances_.astype(float)
        if importance.sum() > 0:
            feature_importances += importance / importance.sum()
        fit_count += 1

    test = dataset.iloc[first_test_index:].reset_index(drop=True)
    results, metrics = evaluate_strategy(
        test["forward_return"],
        test_predictions,
        test["volatility_20"],
        threshold=threshold,
        cost_bps=cost_bps,
        target_volatility=target_volatility,
        max_leverage=max_leverage,
        risk_free_rate=risk_free_rate,
    )
    results.insert(0, "signal_date", test["signal_date"])
    results.insert(1, "entry_date", test["entry_date"])
    results.insert(2, "exit_date", test["exit_date"])
    metrics["model_refits"] = float(fit_count)
    for column, importance in zip(FEATURE_COLUMNS, feature_importances / fit_count):
        metrics[f"feature_importance_{column}"] = float(importance)
    return results, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="OHLCV CSV file")
    parser.add_argument(
        "--output", type=Path, default=Path("backtest_results.csv"), help="Prediction CSV"
    )
    parser.add_argument(
        "--metrics-output",
        type=Path,
        help="Metrics JSON (default: same path as --output with .metrics.json suffix)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        help="Minimum predicted next-open-to-open return required to hold",
    )
    parser.add_argument(
        "--cost-bps",
        type=float,
        default=5.0,
        help="Transaction cost per unit of position turnover, in basis points",
    )
    parser.add_argument(
        "--target-volatility",
        type=float,
        default=0.15,
        help="Annualized volatility target used for position sizing",
    )
    parser.add_argument(
        "--max-leverage",
        type=float,
        default=1.0,
        help="Maximum absolute portfolio exposure",
    )
    parser.add_argument(
        "--min-train-size",
        type=int,
        default=252,
        help="Minimum number of mature observations before the first prediction",
    )
    parser.add_argument(
        "--refit-every",
        type=int,
        default=20,
        help="Number of out-of-sample observations between model refits",
    )
    parser.add_argument(
        "--risk-free-rate",
        type=float,
        default=0.0,
        help="Annualized risk-free rate used in Sharpe and Sortino ratios",
    )
    args = parser.parse_args()

    results, metrics = run_backtest(
        load_ohlcv(args.csv),
        threshold=args.threshold,
        cost_bps=args.cost_bps,
        target_volatility=args.target_volatility,
        max_leverage=args.max_leverage,
        min_train_size=args.min_train_size,
        refit_every=args.refit_every,
        risk_free_rate=args.risk_free_rate,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    metrics_output = args.metrics_output or args.output.with_suffix(".metrics.json")
    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    metrics_output.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    for name, value in metrics.items():
        if name.startswith("feature_importance_"):
            continue
        if name == "test_periods" or name == "model_refits":
            print(f"{name}: {int(value)}")
        else:
            print(f"{name}: {value:.4f}")
    print(f"Saved predictions to {args.output}")
    print(f"Saved metrics to {metrics_output}")


if __name__ == "__main__":
    main()
