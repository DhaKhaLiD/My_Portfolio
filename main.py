"""Entry point for training and evaluating the Coinbase deep learning trading strategy."""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd

from portfolio.strategy import CryptoDeepLearningStrategy, StrategyConfig
from portfolio.model import TrainingConfig
from portfolio.risk import PositionSizing


def parse_args() -> argparse.Namespace:
    now = dt.datetime.now(dt.timezone.utc)
    parser = argparse.ArgumentParser(description="Train an LSTM to predict 4h Coinbase candles")
    parser.add_argument("--products", nargs="+", default=None, help="Coinbase product ids to evaluate")
    parser.add_argument("--start", type=str, default=(now - dt.timedelta(days=180)).isoformat(), help="Start date in ISO format (UTC)")
    parser.add_argument("--end", type=str, default=now.isoformat(), help="End date in ISO format (UTC)")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs")
    parser.add_argument("--window", type=int, default=24, help="Number of 4h bars in each training sequence")
    parser.add_argument("--risk-budget", type=float, default=0.01, dest="risk_budget", help="Risk budget per trade")
    parser.add_argument("--max-leverage", type=float, default=1.0, dest="max_leverage", help="Maximum leverage for position sizing")
    parser.add_argument("--output", type=Path, help="Optional path to save the resulting rankings as CSV")
    return parser.parse_args()


def run_strategy(args: argparse.Namespace) -> pd.DataFrame:
    start = dt.datetime.fromisoformat(args.start)
    end = dt.datetime.fromisoformat(args.end)
    training = TrainingConfig(epochs=args.epochs, window=args.window)
    position_sizing = PositionSizing(risk_budget=args.risk_budget, max_leverage=args.max_leverage)
    products = list(args.products) if args.products else ["BTC-USD", "ETH-USD"]
    config = StrategyConfig(products=products, start=start, end=end, training=training, position_sizing=position_sizing)
    strategy = CryptoDeepLearningStrategy(config)
    return strategy.run()


def main() -> None:
    args = parse_args()
    df = run_strategy(args)
    pd.options.display.float_format = "{:.6f}".format
    print(df)
    if args.output:
        df.to_csv(args.output, index=False)
        print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
