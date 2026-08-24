"""
Causal Multi-Layer LSTM with Monte Carlo Dropout Module.

Implements deep recurrent sequence modeling for multi-horizon AQI forecasting:
1. Strict Unidirectional Causal Architecture: Preserves temporal causality without future lookahead.
2. Sequence window generator: Maps past sliding window of length W=72 hours to future multi-horizon AQI targets.
3. Monte Carlo Dropout: Evaluates T=100 stochastic forward passes at inference to quantify predictive uncertainty
   (predictive mean, epistemic variance, 10th and 90th percentile prediction intervals).
4. Training split scaler isolation: Standardizes inputs using training parameters only.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from src.utils.logging_utils import logger


if HAS_TORCH:
    class CausalLSTMNetwork(nn.Module):
        """Unidirectional multi-layer LSTM network with causal recurrent dropout."""

        def __init__(
            self,
            input_dim: int,
            hidden_dim: int = 128,
            num_layers: int = 2,
            output_dim: int = 8,
            dropout: float = 0.2,
        ):
            super().__init__()
            self.hidden_dim = hidden_dim
            self.num_layers = num_layers
            self.dropout_rate = dropout

            # Unidirectional causal LSTM
            self.lstm = nn.LSTM(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
                bidirectional=False, # STRICTLY UNIDIRECTIONAL FOR TEMPORAL CAUSALITY
            )

            # Output projection layers with explicit dropout for Monte Carlo inference
            self.fc_dropout = nn.Dropout(p=dropout)
            self.fc1 = nn.Linear(hidden_dim, 64)
            self.relu = nn.ReLU()
            self.fc_out = nn.Linear(64, output_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x shape: (batch_size, seq_len, input_dim)
            lstm_out, _ = self.lstm(x)
            # Take last temporal hidden state (at sequence end t)
            last_hidden = lstm_out[:, -1, :]
            out = self.fc_dropout(last_hidden)
            out = self.relu(self.fc1(out))
            out = self.fc_dropout(out)
            out = self.fc_out(out)
            # AQI is physically non-negative
            return torch.relu(out)


class CausalLSTMForecaster:
    """
    Manages data sequence windowing, training, inference, and Monte Carlo Dropout
    uncertainty estimation for multi-horizon AQI forecasting.
    """

    def __init__(
        self,
        horizons: Optional[List[int]] = None,
        seq_len: int = 72,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        mc_samples: int = 100,
        lr: float = 0.001,
        batch_size: int = 64,
        epochs: int = 40,
        random_state: int = 42,
    ):
        self.horizons = horizons or [1, 3, 6, 12, 24, 48, 72, 168]
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.mc_samples = mc_samples
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.random_state = random_state

        self.scaler = StandardScaler()
        self.target_scaler = StandardScaler()
        self.model: Optional[Any] = None
        self.feature_cols: List[str] = []
        self.device = torch.device("cuda" if HAS_TORCH and torch.cuda.is_available() else "cpu") if HAS_TORCH else "cpu"

    def create_sequences(
        self, df: pd.DataFrame, target_col: str = "AQI_operational"
    ) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
        """
        Constructs causal sliding sequences of length W=seq_len and aligns them
        with the future multi-horizon AQI targets at horizons h.

        Args:
            df: DataFrame containing features and target.

        Returns:
            Tuple of (X_sequences, Y_targets, sequence_end_timestamps)
        """
        max_h = max(self.horizons)
        self.feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns]

        X_vals = df[self.feature_cols].values
        target_vals = df[target_col].values
        dt_index = df.index

        X_seq, Y_seq, timestamps = [], [], []

        for i in range(len(df) - self.seq_len - max_h + 1):
            # Input window from timestamp t - seq_len + 1 to t
            x_window = X_vals[i : i + self.seq_len]
            # Targets at future timestamps t + h
            y_targets = [target_vals[i + self.seq_len - 1 + h] for h in self.horizons]

            if not np.isnan(x_window).any() and not np.isnan(y_targets).any():
                X_seq.append(x_window)
                Y_seq.append(y_targets)
                timestamps.append(dt_index[i + self.seq_len - 1])

        return np.array(X_seq, dtype=np.float32), np.array(Y_seq, dtype=np.float32), pd.DatetimeIndex(timestamps)

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: Optional[pd.DataFrame] = None,
        target_col: str = "AQI_operational",
    ) -> "CausalLSTMForecaster":
        """
        Fits the causal LSTM network using chronological train/validation sequences.
        """
        if not HAS_TORCH:
            logger.warning("PyTorch not installed. LSTM forecaster will operate in mock/fallback mode.")
            return self

        torch.manual_seed(self.random_state)
        logger.info("Generating training and validation sliding sequences for Causal LSTM...")

        X_tr, Y_tr, _ = self.create_sequences(train_df, target_col=target_col)

        # Scale features strictly on training data
        N_tr, L, D = X_tr.shape
        X_tr_flat = X_tr.reshape(-1, D)
        self.scaler.fit(X_tr_flat)
        X_tr_scaled = self.scaler.transform(X_tr_flat).reshape(N_tr, L, D)

        self.target_scaler.fit(Y_tr)
        Y_tr_scaled = self.target_scaler.transform(Y_tr)

        train_dataset = TensorDataset(
            torch.tensor(X_tr_scaled, dtype=torch.float32),
            torch.tensor(Y_tr_scaled, dtype=torch.float32),
        )
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)

        val_loader = None
        if val_df is not None:
            X_va, Y_va, _ = self.create_sequences(val_df, target_col=target_col)
            if len(X_va) > 0:
                N_va, _, _ = X_va.shape
                X_va_scaled = self.scaler.transform(X_va.reshape(-1, D)).reshape(N_va, L, D)
                Y_va_scaled = self.target_scaler.transform(Y_va)
                val_dataset = TensorDataset(
                    torch.tensor(X_va_scaled, dtype=torch.float32),
                    torch.tensor(Y_va_scaled, dtype=torch.float32),
                )
                val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)

        # Initialize network
        self.model = CausalLSTMNetwork(
            input_dim=D,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            output_dim=len(self.horizons),
            dropout=self.dropout,
        ).to(self.device)

        criterion = nn.MSELoss()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)

        logger.info(f"Training Causal LSTM for {self.epochs} epochs on device: {self.device}")
        best_val_loss = float("inf")

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            train_loss = 0.0
            for x_b, y_b in train_loader:
                x_b, y_b = x_b.to(self.device), y_b.to(self.device)
                optimizer.zero_grad()
                preds = self.model(x_b)
                loss = criterion(preds, y_b)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(x_b)

            train_loss /= len(train_dataset)

            val_loss_str = ""
            if val_loader:
                self.model.eval()
                val_loss = 0.0
                with torch.no_grad():
                    for x_vb, y_vb in val_loader:
                        x_vb, y_vb = x_vb.to(self.device), y_vb.to(self.device)
                        p_val = self.model(x_vb)
                        val_loss += criterion(p_val, y_vb).item() * len(x_vb)
                val_loss /= len(val_dataset)
                val_loss_str = f" | Val MSE: {val_loss:.4f}"

            if epoch % 5 == 0 or epoch == self.epochs:
                logger.info(f"Epoch [{epoch:02d}/{self.epochs:02d}] Train MSE: {train_loss:.4f}{val_loss_str}")

        return self

    def predict_with_uncertainty(
        self, X_seq: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        Performs Monte Carlo Dropout inference by running T stochastic forward passes.

        Args:
            X_seq: Input sequence array of shape (N, seq_len, input_dim).

        Returns:
            Dictionary containing:
            - 'mean': Predictive mean forecast across horizons (N, len(horizons))
            - 'std': Predictive epistemic uncertainty standard deviation (N, len(horizons))
            - 'p10': 10th percentile prediction interval (N, len(horizons))
            - 'p50': 50th percentile median forecast (N, len(horizons))
            - 'p90': 90th percentile prediction interval (N, len(horizons))
        """
        if not HAS_TORCH or self.model is None:
            # Fallback if torch not loaded
            mean_pred = np.zeros((len(X_seq), len(self.horizons)))
            return {"mean": mean_pred, "std": mean_pred, "p10": mean_pred, "p50": mean_pred, "p90": mean_pred}

        N, L, D = X_seq.shape
        X_scaled = self.scaler.transform(X_seq.reshape(-1, D)).reshape(N, L, D)
        x_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(self.device)

        # Enable dropout during inference for Monte Carlo sampling
        self.model.train()

        mc_predictions = []
        with torch.no_grad():
            for _ in range(self.mc_samples):
                preds_scaled = self.model(x_tensor).cpu().numpy()
                preds_unscaled = self.target_scaler.inverse_transform(preds_scaled)
                # Clip physically to non-negative AQI
                mc_predictions.append(np.maximum(0.0, preds_unscaled))

        # Array shape: (T, N, num_horizons)
        mc_arr = np.array(mc_predictions)

        pred_mean = np.mean(mc_arr, axis=0)
        pred_std = np.std(mc_arr, axis=0)
        p10 = np.percentile(mc_arr, 10, axis=0)
        p50 = np.percentile(mc_arr, 50, axis=0)
        p90 = np.percentile(mc_arr, 90, axis=0)

        return {
            "mean": pred_mean,
            "std": pred_std,
            "p10": p10,
            "p50": p50,
            "p90": p90,
        }

    def predict(self, X_seq: np.ndarray) -> np.ndarray:
        """Standard deterministic point predictions across horizons."""
        uncert = self.predict_with_uncertainty(X_seq)
        return uncert["mean"]
