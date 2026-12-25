import unittest

import numpy as np
import pandas as pd

from strategy import evaluate_strategy, load_ohlcv, make_dataset, run_backtest


def sample_ohlcv(rows: int = 80) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=rows, freq="D")
    close = 100 * np.cumprod(1 + 0.001 + 0.01 * np.sin(np.arange(rows)))
    return pd.DataFrame(
        {
            "date": dates,
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 1000 + np.arange(rows),
        }
    )


class StrategyTests(unittest.TestCase):
    def test_features_use_current_candle_and_label_next_return(self):
        data = sample_ohlcv()
        dataset = make_dataset(data)
        first = dataset.iloc[0]
        source_index = data.index[data["date"] == first["date"]][0]
        expected = data["close"].iloc[source_index + 1] / data["close"].iloc[source_index] - 1
        self.assertAlmostEqual(first["forward_return"], expected)
        self.assertAlmostEqual(
            first["intraday_range"],
            (data["high"].iloc[source_index] - data["low"].iloc[source_index])
            / data["close"].iloc[source_index],
        )
        self.assertEqual(dataset.iloc[-1]["date"], data.iloc[-2]["date"])

    def test_long_flat_strategy_charges_entry_and_exit_costs(self):
        returns = pd.Series([0.02, -0.01, 0.03])
        predictions = np.array([0.1, -0.1, 0.1])
        result, metrics = evaluate_strategy(returns, predictions, 0.0, 0.001)
        self.assertEqual(result["position"].tolist(), [1.0, 0.0, 1.0])
        self.assertAlmostEqual(result["strategy_return"].iloc[0], 0.019)
        self.assertAlmostEqual(result["strategy_return"].iloc[1], -0.001)
        self.assertAlmostEqual(result["strategy_return"].iloc[2], 0.029)
        self.assertEqual(metrics["test_periods"], 3.0)

    def test_csv_loader_rejects_duplicate_dates(self):
        frame = sample_ohlcv(3)
        frame.loc[2, "date"] = frame.loc[1, "date"]
        with self.assertRaisesRegex(ValueError, "duplicate dates"):
            load_ohlcv_csv(frame)

    def test_backtest_keeps_test_period_in_chronological_order(self):
        results, metrics = run_backtest(sample_ohlcv(140))
        self.assertGreaterEqual(len(results), 10)
        self.assertTrue(results["date"].is_monotonic_increasing)
        self.assertEqual(metrics["test_periods"], float(len(results)))


def load_ohlcv_csv(frame: pd.DataFrame) -> pd.DataFrame:
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile(mode="w", suffix=".csv", encoding="utf-8") as file:
        frame.to_csv(file.name, index=False)
        return load_ohlcv(file.name)


if __name__ == "__main__":
    unittest.main()
