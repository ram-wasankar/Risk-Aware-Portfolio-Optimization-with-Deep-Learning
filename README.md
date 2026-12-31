# Risk-Aware Portfolio Optimization with Deep Learning

This study compares XGBoost, an LSTM, and a small Transformer on the same allocation problem. Each model forecasts five-day returns and volatility for six synthetic assets. CVXPY uses those forecasts to choose portfolio weights under limits on concentration, turnover, and modeled tail loss.

## Walk-forward results

The recorded run uses one seeded synthetic market, three folds, 48 rebalances, and 240 out-of-sample trading days. Training samples whose five-day labels overlap the test boundary are excluded. All strategies rebalance on the same dates and pay 5 basis points (0.05%) per dollar traded. The CVaR label refers to conditional value at risk, the modeled tail-loss measure used in allocation.

| Strategy | Net return over 240 trading days | Annualized net Sharpe | Max drawdown |
| --- | ---: | ---: | ---: |
| Equal weight | 0.85% | 0.148 | -5.94% |
| XGBoost + CVaR | 3.37% | 0.688 | -3.01% |
| LSTM + CVaR | 2.50% | 0.558 | -4.10% |
| Transformer + CVaR | 4.65% | 0.984 | -2.99% |

The Transformer had the highest net Sharpe (0.984) and beat equal weight by 3.80 percentage points in net return over 240 trading days. With XGBoost forecasts held fixed, removing the CVaR terms increased maximum drawdown from 3.01% to 5.62%. Raising trading costs from 0 to 20 basis points reduced XGBoost net Sharpe from 0.912 to 0.574. The [results](results/RESULTS.md) report the full ablations and cost assumptions. Comparisons across markets or seeds would require additional runs.

To compare model performance, use the three CVaR rows. Comparing any of them with equal weight changes both the forecast input and the allocation rule.

## Run it

The recorded run used Python 3.12 and CPU PyTorch. From the repository root:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

### Verify the recorded artifacts

To check the recorded returns, constraints, and tracking records before regenerating any files:

```sh
python -m unittest discover -s tests -p 'test_artifacts.py' -v
```

### Reproduce the full run

To compare runs, save a copy of `results/` and any existing `mlruns/` directory before starting training.

```sh
python -m src.run
python -m src.report
python -m unittest discover -s tests -v
```

`src.run` saves metrics, forecasts, and weights under `results/` and writes local MLflow records to `mlruns/`.

### Refresh only the report

Copy any edited `results/RESULTS.md` or `results/overview.svg` files elsewhere before refreshing.

After installing dependencies, run `python -m src.report` to skip model training.

- Reads `results/metrics.json` and `results/daily_returns.csv`
- Rewrites `results/overview.svg` and `results/RESULTS.md`

### Reference files

- [Methods](METHODS.md) covers feature timing, train/test boundaries, and execution accounting.
- [Optimizer](src/optimize.py) shows the objective and constraints.
- [Daily net returns](results/daily_returns.csv), [forecasts](results/forecasts.csv), and [weight traces](results/weights.json) contain the observations behind the table.
- [Recorded metrics](results/metrics.json), [MLflow export](results/tracking_export.json), and [test verification](results/verification.json) document the run.
