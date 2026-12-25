"""A small, long-only LightGBM strategy for daily OHLCV data."""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "return_1",
    "return_5",
    "return_10",
    "return_20",
    "volatility_5",
    "volatility_20",
    "volume_change_1",
    "volume_ratio_20",
    "intraday_range",
    "close_open_return",
]
REQUIRED_COLUMNS = ["date", "open", "high", "low", "close", "volume"]


def load_ohlcv(path: str | Path) -> pd.DataFrame:
    """Load and validate a CSV with date, open, high, low, close, and volume."""
    data = pd.read_csv(path)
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


def make_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Build features known at close t and the close-to-close return for t+1."""
    close_returns = data["close"].pct_change()
    features = pd.DataFrame(index=data.index)
    for period in (1, 5, 10, 20):
        features[f"return_{period}"] = data["close"].pct_change(period)
    features["volatility_5"] = close_returns.rolling(5).std()
    features["volatility_20"] = close_returns.rolling(20).std()
    features["volume_change_1"] = data["volume"].pct_change()
    features["volume_ratio_20"] = (
        data["volume"] / data["volume"].rolling(20).mean() - 1
    )
    features["intraday_range"] = (data["high"] - data["low"]) / data["close"]
    features["close_open_return"] = data["close"] / data["open"] - 1
    features["forward_return"] = data["close"].shift(-1) / data["close"] - 1
    features = features.replace([np.inf, -np.inf], np.nan)
    return (
        pd.concat([data[["date"]], features], axis=1)
        .dropna()
        .reset_index(drop=True)
    )


def evaluate_strategy(
    forward_returns: pd.Series,
    predictions: np.ndarray,
    threshold: float,
    cost_rate: float,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Convert forecasts into long/flat positions and calculate simple metrics."""
    if len(forward_returns) == 0 or len(forward_returns) != len(predictions):
        raise ValueError("Returns and predictions must have the same nonzero length")
    if not np.isfinite(forward_returns.to_numpy()).all() or not np.isfinite(predictions).all():
        raise ValueError("Returns and predictions must be finite")
    if not np.isfinite(threshold) or not np.isfinite(cost_rate) or cost_rate < 0:
        raise ValueError("Threshold and cost_rate must be finite; cost_rate cannot be negative")
    positions = pd.Series((predictions > threshold).astype(float), index=forward_returns.index)
    turnover = positions.diff().abs()
    if not positions.empty:
        turnover.iloc[0] = positions.iloc[0]
    net_returns = positions * forward_returns - turnover * cost_rate
    equity = (1 + net_returns).cumprod()
    drawdown = equity / equity.cummax() - 1
    daily_volatility = net_returns.std(ddof=0)

    results = pd.DataFrame(
        {
            "forward_return": forward_returns,
            "prediction": predictions,
            "position": positions,
            "strategy_return": net_returns,
            "equity": equity,
        }
    )
    metrics = {
        "strategy_total_return": float(equity.iloc[-1] - 1),
        "buy_and_hold_return": float((1 + forward_returns).prod() - 1),
        "annualized_sharpe": (
            float(net_returns.mean() / daily_volatility * np.sqrt(252))
            if daily_volatility > 0
            else 0.0
        ),
        "max_drawdown": float(drawdown.min()),
        "test_periods": float(len(net_returns)),
    }
    return results, metrics


def run_backtest(
    data: pd.DataFrame,
    threshold: float = 0.0,
    cost_bps: float = 5.0,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Fit on the earlier 70% of observations and evaluate on the later 30%."""
    if not np.isfinite(cost_bps) or cost_bps < 0:
        raise ValueError("cost_bps must be finite and cannot be negative")
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    dataset = make_dataset(data)
    split = int(len(dataset) * 0.7)
    if split < 40 or len(dataset) - split < 10:
        raise ValueError("Need at least 50 usable observations for train/test evaluation")

    train = dataset.iloc[:split]
    test = dataset.iloc[split:]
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
    predictions = model.predict(test[FEATURE_COLUMNS])
    results, metrics = evaluate_strategy(
        test["forward_return"].reset_index(drop=True),
        predictions,
        threshold,
        cost_bps / 10_000,
    )
    results.insert(0, "date", test["date"].to_numpy())
    return results, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="OHLCV CSV file")
    parser.add_argument("--output", type=Path, default=Path("backtest_results.csv"))
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        help="Minimum predicted next-period return required to hold the asset",
    )
    parser.add_argument(
        "--cost-bps",
        type=float,
        default=5.0,
        help="Transaction cost per unit of position turnover, in basis points",
    )
    args = parser.parse_args()

    results, metrics = run_backtest(load_ohlcv(args.csv), args.threshold, args.cost_bps)
    results.to_csv(args.output, index=False)
    for name, value in metrics.items():
        if name == "test_periods":
            print(f"{name}: {int(value)}")
        else:
            print(f"{name}: {value:.4f}")
    print(f"Saved test-period predictions to {args.output}")


if __name__ == "__main__":
    main()
