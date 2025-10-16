# Deep Learning Crypto Trading Strategy

This project implements a deep learning-driven trading workflow that consumes Coinbase public market data,
aggregates it into 4-hour candles, trains an LSTM neural network to forecast the next candle's return,
and ranks cryptocurrencies by their risk-adjusted performance. Risk management heuristics (Sharpe ratio,
position sizing, drawdown) are built into the evaluation pipeline.

## Features

- Downloads Coinbase Exchange candles and aggregates them into 4-hour bars.
- Adds technical indicators (returns, momentum, RSI, volatility) as model features.
- Trains a PyTorch LSTM on sliding windows of historical features to predict the next-period return.
- Backtests the predictive signal and computes Sharpe ratio, average return, volatility, and drawdown.
- Applies simple risk management via volatility targeting to recommend position sizes.
- Ranks multiple assets to highlight the most attractive crypto based on Sharpe ratio.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Note:** The script contacts Coinbase's public REST API. Ensure outbound network access is permitted.

## Usage

```bash
python main.py --products BTC-USD ETH-USD SOL-USD --start 2023-01-01T00:00:00+00:00 --end 2024-01-01T00:00:00+00:00 --epochs 25 --window 36
```

Arguments:

- `--products`: One or more Coinbase product identifiers (default: `BTC-USD ETH-USD`).
- `--start` / `--end`: ISO8601 timestamps (UTC) delimiting the historical sample.
- `--epochs`: Training epochs for the LSTM model (default: 20).
- `--window`: Number of 4-hour bars used in each training sequence (default: 24).
- `--risk-budget`: Fraction of equity risked per trade (default: 0.01).
- `--max-leverage`: Cap for the suggested position sizing multiplier (default: 1.0).
- `--output`: Optional CSV path for saving the ranked results.

Example output:

```
     product  predicted_return  asset_volatility  allocation  mean_return  signal_volatility  sharpe  max_drawdown  total_return
0     BTC-USD          0.002345          0.035612    0.281051     0.000512           0.012345   1.23     -0.154321      0.213456
1     ETH-USD          0.001876          0.042118    0.237429     0.000401           0.013876   0.97     -0.198765      0.156789
```

The table is sorted by Sharpe ratio to highlight the best-performing asset. The `allocation` column is a
volatility-targeted position suggestion derived from the most recent predicted return and volatility.

## Project Structure

- `main.py`: Command-line entry point to run the end-to-end strategy.
- `src/portfolio/data.py`: Coinbase data ingestion and feature engineering utilities.
- `src/portfolio/model.py`: PyTorch-based LSTM forecaster implementation.
- `src/portfolio/risk.py`: Risk management helpers (Sharpe ratio, drawdown, position sizing).
- `src/portfolio/strategy.py`: Orchestrates the pipeline across multiple assets.

## Disclaimer

This repository is for educational purposes only. Trading cryptocurrencies involves substantial risk. Past
performance does not guarantee future results.
