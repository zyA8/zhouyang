import unittest

import numpy as np
import pandas as pd

from strategy import (
    FEATURE_COLUMNS,
    evaluate_strategy,
    load_ohlcv,
    make_dataset,
    run_backtest,
)


def sample_ohlcv(rows: int = 180) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=rows, freq="D")
    close = 100 * np.cumprod(1 + 0.001 + 0.01 * np.sin(np.arange(rows)))
    return pd.DataFrame(
        {
            "date": dates,
            "open": close * (1 + 0.002 * np.sin(np.arange(rows) / 3)),
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 1000 + np.arange(rows),
        }
    )


class StrategyTests(unittest.TestCase):
    def test_features_use_signal_close_and_target_next_open_to_open(self):
        data = sample_ohlcv()
        dataset = make_dataset(data)
        first = dataset.iloc[0]
        source_index = data.index[data["date"] == first["signal_date"]][0]
        expected = (
            data["open"].iloc[source_index + 2] / data["open"].iloc[source_index + 1] - 1
        )
        self.assertAlmostEqual(first["forward_return"], expected)
        self.assertAlmostEqual(
            first["intraday_range"],
            (data["high"].iloc[source_index] - data["low"].iloc[source_index])
            / data["close"].iloc[source_index],
        )
        self.assertEqual(first["entry_date"], data.iloc[source_index + 1]["date"])
        self.assertEqual(first["exit_date"], data.iloc[source_index + 2]["date"])
        self.assertEqual(len(FEATURE_COLUMNS), 16)

    def test_future_candles_do_not_change_past_signal_features(self):
        data = sample_ohlcv()
        original = make_dataset(data).set_index("signal_date")
        changed = data.copy()
        changed.loc[100:, ["open", "high", "low", "close"]] *= 1.5
        revised = make_dataset(changed).set_index("signal_date")
        signal_date = data.loc[90, "date"]
        np.testing.assert_allclose(
            original.loc[signal_date, FEATURE_COLUMNS].to_numpy(dtype=float),
            revised.loc[signal_date, FEATURE_COLUMNS].to_numpy(dtype=float),
        )

    def test_sizing_is_capped_and_entry_exit_costs_are_charged(self):
        returns = pd.Series([0.02, -0.01, 0.03])
        predictions = np.array([0.1, -0.1, 0.1])
        volatility = pd.Series([0.1, 0.1, 0.1])
        result, metrics = evaluate_strategy(
            returns,
            predictions,
            volatility,
            threshold=0.0,
            cost_bps=10,
            target_volatility=10,
            max_leverage=1.0,
        )
        self.assertEqual(result["position"].tolist(), [1.0, 0.0, 1.0])
        self.assertAlmostEqual(result["strategy_return"].iloc[0], 0.019)
        self.assertAlmostEqual(result["strategy_return"].iloc[1], -0.001)
        self.assertAlmostEqual(result["strategy_return"].iloc[2], 0.029)
        self.assertAlmostEqual(metrics["total_turnover"], 3.0)
        self.assertEqual(metrics["test_periods"], 3.0)

    def test_leverage_that_wipes_out_capital_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "wipe out the portfolio"):
            evaluate_strategy(
                pd.Series([-0.5]),
                np.array([0.1]),
                pd.Series([0.05 / np.sqrt(252)]),
                target_volatility=0.15,
                max_leverage=3.0,
                cost_bps=0.0,
            )

    def test_single_period_metrics_remain_json_finite(self):
        _, metrics = evaluate_strategy(
            pd.Series([0.01]),
            np.array([0.1]),
            pd.Series([0.1]),
        )
        self.assertEqual(metrics["annualized_volatility"], 0.0)
        self.assertTrue(np.isfinite(list(metrics.values())).all())

    def test_csv_loader_rejects_duplicate_dates(self):
        frame = sample_ohlcv(3)
        frame.loc[2, "date"] = frame.loc[1, "date"]
        with self.assertRaisesRegex(ValueError, "duplicate dates"):
            load_ohlcv_csv(frame)

    def test_backtest_is_walk_forward_and_keeps_date_alignment(self):
        results, metrics = run_backtest(
            sample_ohlcv(),
            min_train_size=40,
            refit_every=10,
        )
        self.assertGreaterEqual(len(results), 10)
        self.assertTrue(results["signal_date"].is_monotonic_increasing)
        self.assertTrue((results["signal_date"] < results["entry_date"]).all())
        self.assertTrue((results["entry_date"] < results["exit_date"]).all())
        self.assertTrue(results["position"].between(0, 1).all())
        self.assertEqual(metrics["test_periods"], float(len(results)))
        self.assertGreater(metrics["model_refits"], 1)
        self.assertAlmostEqual(
            sum(metrics[f"feature_importance_{name}"] for name in FEATURE_COLUMNS),
            1.0,
        )

    def test_backtest_rejects_insufficient_history(self):
        with self.assertRaisesRegex(ValueError, "Need more data"):
            run_backtest(sample_ohlcv(100), min_train_size=60)


def load_ohlcv_csv(frame: pd.DataFrame) -> pd.DataFrame:
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile(mode="w", suffix=".csv", encoding="utf-8") as file:
        frame.to_csv(file.name, index=False)
        return load_ohlcv(file.name)


if __name__ == "__main__":
    unittest.main()
