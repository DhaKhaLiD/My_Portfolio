"""High-level orchestration for the Coinbase deep learning trading strategy."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Dict, List

import pandas as pd

from . import data
from .model import DeepLearningForecaster, TrainingConfig
from .risk import PositionSizing, expected_portfolio_metrics


@dataclass
class StrategyConfig:
    products: List[str]
    start: dt.datetime
    end: dt.datetime
    training: TrainingConfig = TrainingConfig()
    position_sizing: PositionSizing = PositionSizing()


class CryptoDeepLearningStrategy:
    def __init__(self, config: StrategyConfig):
        self.config = config

    def _prepare_asset_frame(self, product_id: str) -> pd.DataFrame:
        candles = data.fetch_candles(product_id, self.config.start, self.config.end, granularity=3_600)
        four_hour = data.build_4h_candles(candles)
        enriched = data.add_technical_indicators(four_hour)
        enriched["future_return"] = enriched["return"].shift(-1)
        enriched.dropna(inplace=True)
        if len(enriched) <= self.config.training.window:
            raise ValueError("Not enough history after preprocessing to train the model")
        return enriched

    def evaluate_product(self, product_id: str) -> Dict[str, float | str]:
        frame = self._prepare_asset_frame(product_id)
        forecaster = DeepLearningForecaster(self.config.training)
        target_column = "future_return"
        forecaster.fit(frame, target_column=target_column)
        predictions = forecaster.backtest(frame, target_column=target_column)
        realized = frame[target_column].loc[predictions.index]
        metrics = expected_portfolio_metrics(predictions, realized)

        latest_features = frame[forecaster.feature_columns]
        next_return = forecaster.predict_next(latest_features)
        latest_volatility = float(frame["volatility"].iloc[-1])
        allocation = self.config.position_sizing.size(next_return, latest_volatility)

        return {
            "product": product_id,
            "predicted_return": next_return,
            "asset_volatility": latest_volatility,
            "allocation": allocation,
            **metrics,
        }

    def run(self) -> pd.DataFrame:
        rows = []
        for product in self.config.products:
            try:
                result = self.evaluate_product(product)
                rows.append(result)
            except Exception as exc:  # pragma: no cover - defensive
                rows.append({"product": product, "error": str(exc)})
        df = pd.DataFrame(rows)
        if "sharpe" in df.columns:
            df = df.sort_values(by="sharpe", ascending=False)
        return df.reset_index(drop=True)
