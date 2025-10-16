"""Deep learning model to predict future crypto returns."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


class SequenceDataset(Dataset):
    """Wraps a feature matrix into sequences for training."""

    def __init__(self, features: np.ndarray, targets: np.ndarray, window: int):
        if len(features) != len(targets):
            raise ValueError("Feature and target lengths must match")
        self.features = features.astype(np.float32)
        self.targets = targets.astype(np.float32)
        self.window = window

    def __len__(self) -> int:
        return max(0, len(self.features) - self.window)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.features[idx : idx + self.window]
        y = self.targets[idx + self.window]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)


class LSTMRegressor(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, dropout=dropout, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Linear(hidden_dim // 2, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.head(out).squeeze(-1)


@dataclass
class TrainingConfig:
    window: int = 24
    batch_size: int = 32
    epochs: int = 30
    learning_rate: float = 1e-3
    train_fraction: float = 0.8


class DeepLearningForecaster:
    """Train an LSTM to forecast the next 4-hour return."""

    def __init__(self, config: TrainingConfig | None = None):
        self.config = config or TrainingConfig()
        self.model: LSTMRegressor | None = None
        self.scaler: Dict[str, Tuple[float, float]] = {}
        self.feature_columns: list[str] = []

    def _normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        normalized = df.copy()
        for col in self.feature_columns:
            mean = normalized[col].mean()
            std = normalized[col].std(ddof=0)
            self.scaler[col] = (float(mean), float(std if std else 1.0))
            normalized[col] = (normalized[col] - mean) / (std if std else 1.0)
        return normalized

    def _apply_scaler(self, df: pd.DataFrame) -> pd.DataFrame:
        scaled = df.copy()
        for col, (mean, std) in self.scaler.items():
            scaled[col] = (scaled[col] - mean) / (std if std else 1.0)
        return scaled

    def fit(self, df: pd.DataFrame, target_column: str = "return") -> None:
        if len(df) <= self.config.window:
            raise ValueError("Not enough data to fit the model")
        self.feature_columns = [col for col in df.columns if col != target_column]
        normalized = self._normalize(df)

        features = normalized[self.feature_columns].to_numpy()
        targets = df[target_column].to_numpy()

        split = int(len(df) * self.config.train_fraction)
        if split <= self.config.window:
            split = self.config.window + 1
        train_dataset = SequenceDataset(features[:split], targets[:split], self.config.window)
        val_dataset = SequenceDataset(features[split - self.config.window :], targets[split - self.config.window :], self.config.window)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = LSTMRegressor(input_dim=features.shape[1]).to(device)

        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate)

        train_loader = DataLoader(train_dataset, batch_size=self.config.batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=self.config.batch_size, shuffle=False, drop_last=False)

        for epoch in range(self.config.epochs):
            self.model.train()
            train_loss = 0.0
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                optimizer.zero_grad()
                outputs = self.model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(batch_x)

            self.model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                    outputs = self.model(batch_x)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item() * len(batch_x)

            if (epoch + 1) % 5 == 0 or epoch == 0:
                train_loss /= max(len(train_loader.dataset), 1)
                val_loss /= max(len(val_loader.dataset), 1)
                print(f"Epoch {epoch+1}/{self.config.epochs} - train_loss: {train_loss:.6f} val_loss: {val_loss:.6f}")

    def predict_next(self, recent_df: pd.DataFrame) -> float:
        if self.model is None:
            raise RuntimeError("Model has not been trained")
        if len(recent_df) < self.config.window:
            raise ValueError("Not enough history to generate prediction")

        device = next(self.model.parameters()).device
        scaled = self._apply_scaler(recent_df[self.feature_columns])
        features = scaled.tail(self.config.window).to_numpy(dtype=np.float32)
        with torch.no_grad():
            tensor = torch.from_numpy(features).unsqueeze(0).to(device)
            prediction = self.model(tensor)
        return float(prediction.item())

    def backtest(self, df: pd.DataFrame, target_column: str = "return") -> pd.Series:
        if self.model is None:
            raise RuntimeError("Model has not been trained")

        scaled = self._apply_scaler(df[self.feature_columns])
        features = scaled.to_numpy(dtype=np.float32)
        predictions = []
        device = next(self.model.parameters()).device
        with torch.no_grad():
            for idx in range(self.config.window, len(df)):
                window_features = features[idx - self.config.window : idx]
                tensor = torch.from_numpy(window_features).unsqueeze(0).to(device)
                pred = self.model(tensor).item()
                predictions.append(pred)
        aligned = pd.Series(predictions, index=df.index[self.config.window :])
        return aligned
