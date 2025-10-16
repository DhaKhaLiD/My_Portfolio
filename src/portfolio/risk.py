"""Risk management utilities for evaluating crypto trading strategies."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

FOUR_HOURS_PER_YEAR = 6 * 365


def sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    excess = returns - risk_free_rate / FOUR_HOURS_PER_YEAR
    if excess.std(ddof=0) == 0:
        return 0.0
    return (excess.mean() / excess.std(ddof=0)) * np.sqrt(FOUR_HOURS_PER_YEAR)


def max_drawdown(equity_curve: pd.Series) -> float:
    running_max = equity_curve.cummax()
    drawdown = equity_curve / running_max - 1.0
    return float(drawdown.min())


@dataclass
class PositionSizing:
    risk_budget: float = 0.01  # 1% of equity per trade
    max_leverage: float = 1.0

    def size(self, predicted_return: float, predicted_volatility: float) -> float:
        if predicted_volatility <= 0:
            return 0.0
        raw_size = self.risk_budget / predicted_volatility
        allocation = np.clip(raw_size, -self.max_leverage, self.max_leverage)
        return float(allocation * np.sign(predicted_return))


def expected_portfolio_metrics(predictions: pd.Series, realized: pd.Series) -> Dict[str, float]:
    aligned = realized.loc[predictions.index]
    signal_returns = predictions.shift(1).fillna(0) * aligned
    equity = (1 + signal_returns).cumprod()
    return {
        "mean_return": float(signal_returns.mean()),
        "signal_volatility": float(signal_returns.std(ddof=0)),
        "sharpe": sharpe_ratio(signal_returns),
        "max_drawdown": max_drawdown(equity),
        "total_return": float(equity.iloc[-1] - 1) if not equity.empty else 0.0,
    }
