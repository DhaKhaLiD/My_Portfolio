"""Portfolio package for the Coinbase deep learning trading strategy."""

from . import data
from .model import DeepLearningForecaster, TrainingConfig
from .risk import PositionSizing, expected_portfolio_metrics, max_drawdown, sharpe_ratio
from .strategy import CryptoDeepLearningStrategy, StrategyConfig

__all__ = [
    "data",
    "DeepLearningForecaster",
    "TrainingConfig",
    "PositionSizing",
    "expected_portfolio_metrics",
    "max_drawdown",
    "sharpe_ratio",
    "CryptoDeepLearningStrategy",
    "StrategyConfig",
]
