# LightGBM 量化策略示例

一个基于 LightGBM 的简单日频、多头/空仓策略。程序使用 OHLCV 数据构造收益率、波动率、成交量变化等特征，预测下一交易日收盘到收盘收益；按时间顺序以前 70% 数据训练、后 30% 测试，并对持仓变化计入交易成本。

## 运行

```bash
python -m pip install -r requirements.txt
python strategy.py prices.csv --cost-bps 5 --threshold 0 --output backtest_results.csv
```

输入 CSV 必须包含 `date,open,high,low,close,volume` 列。`date` 为可解析的日期；价格必须大于 0，成交量不能为负。输出文件包含测试区间日期、实际下一期收益、预测收益、仓位、策略收益和净值；终端会打印策略累计收益、买入持有收益、年化 Sharpe 和最大回撤。

`--threshold` 是开仓预测收益阈值；`--cost-bps` 是仓位每变化 1 单位所收取的单边成本基点。示例使用固定时间切分，并非滚动训练；请避免将其结果当成实盘收益预期。它未涵盖滑点、涨跌停、停牌、借贷成本或复杂执行限制，不构成投资建议。

运行测试：

```bash
python -m unittest discover -s tests
```