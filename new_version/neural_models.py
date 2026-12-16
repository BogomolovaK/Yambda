import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(2)


class BaseForecaster(nn.Module):
    def __init__(self, predict_residual=True, sma_window=8):
        super().__init__()
        self.device = torch.device("cpu")
        self.predict_residual = predict_residual
        self.sma_window = sma_window
        self.to(self.device)

    def _compute_anchor(self, x):
        w = min(self.sma_window, x.size(1))
        return x[:, -w:, :].mean(dim=1)

    def _apply_output_head(self, raw_out, x):
        if self.predict_residual:
            anchor = self._compute_anchor(x)
            logits = torch.log(torch.clamp(anchor, min=1e-6)) + raw_out
            return F.softmax(logits, dim=-1)
        return F.softmax(raw_out, dim=-1)

    def fit(self, X, y, epochs=25, batch_size=32, lr=0.002,
            val_X=None, val_y=None, patience=None, seed=None):
        self.train()
        dataset = TensorDataset(X, y)

        g = torch.Generator()
        g.manual_seed((seed + 1) if seed is not None else 0)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=g)

        kl_loss_fn = nn.KLDivLoss(reduction="batchmean")
        l1_loss_fn = nn.L1Loss()

        optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3
        )

        train_losses, val_losses = [], []
        best_val = float("inf")
        best_state = None
        bad_epochs = 0

        val_X_dev = val_X.to(self.device) if val_X is not None else None
        val_y_dev = val_y.to(self.device) if val_y is not None else None

        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch_X, batch_y in loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                optimizer.zero_grad()
                probs = self(batch_X)
                log_probs = torch.log(torch.clamp(probs, min=1e-8))
                loss = 0.5 * kl_loss_fn(log_probs, batch_y) + 0.5 * l1_loss_fn(probs, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / max(1, len(loader))
            train_losses.append(avg_loss)
            scheduler.step(avg_loss)

            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"  Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.6f}")

            if val_X_dev is not None:
                self.eval()
                with torch.no_grad():
                    val_pred = self(val_X_dev)
                    val_log_probs = torch.log(torch.clamp(val_pred, min=1e-8))
                    val_loss = (
                        0.5 * kl_loss_fn(val_log_probs, val_y_dev).item()
                        + 0.5 * l1_loss_fn(val_pred, val_y_dev).item()
                    )
                self.train()
                val_losses.append(val_loss)

                if val_loss < best_val - 1e-5:
                    best_val = val_loss
                    bad_epochs = 0
                    best_state = copy.deepcopy(self.state_dict())
                else:
                    bad_epochs += 1
                    if patience is not None and bad_epochs >= patience:
                        print(f"  Early stopping at epoch {epoch + 1} (best val = {best_val:.6f})")
                        break

        if best_state is not None:
            self.load_state_dict(best_state)
            print(f"  Restored best weights (val_loss = {best_val:.6f})")

        return {"train": train_losses, "val": val_losses}

    def predict(self, X, batch_size=512):
        self.eval()
        preds = []
        with torch.no_grad():
            for start in range(0, len(X), batch_size):
                batch_X = X[start:start + batch_size].to(self.device)
                preds.append(self(batch_X).cpu().numpy())
        return np.vstack(preds) if preds else np.empty((0, 0), dtype=np.float32)


class LSTMForecaster(BaseForecaster):
    def __init__(self, input_dim, hidden_dim=48, num_layers=1, output_dim=20,
                 dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        out, _ = self.lstm(x)
        h = self.drop(self.norm(out[:, -1, :]))
        return self._apply_output_head(self.fc(h), x)


class GRUForecaster(BaseForecaster):
    def __init__(self, input_dim, hidden_dim=48, num_layers=1, output_dim=20,
                 dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        out, _ = self.gru(x)
        h = self.drop(self.norm(out[:, -1, :]))
        return self._apply_output_head(self.fc(h), x)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class TransformerForecaster(BaseForecaster):
    """Пересмотренная версия: 2 слоя, d_model=64, nhead=4, pre-norm, GELU,
    пулинг last+mean (вместо только mean)."""

    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2,
                 output_dim=20, dropout=0.1, dim_feedforward=None, **kwargs):
        super().__init__(**kwargs)
        if dim_feedforward is None:
            dim_feedforward = d_model * 4

        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers, norm=nn.LayerNorm(d_model)
        )
        self.fc = nn.Linear(d_model * 2, output_dim)

    def forward(self, x):
        h = self.embedding(x)
        h = self.pos_encoder(h)
        h = self.transformer_encoder(h)
        h_last = h[:, -1, :]
        h_mean = h.mean(dim=1)
        h_cat = torch.cat([h_last, h_mean], dim=-1)
        return self._apply_output_head(self.fc(h_cat), x)


class NBEATSBlock(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.backcast_fc = nn.Linear(hidden_dim, input_dim)
        self.forecast_fc = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        x_flat = x.reshape(x.size(0), -1)
        h = self.drop(self.relu(self.fc1(x_flat)))
        h = self.relu(self.fc2(h))
        return self.backcast_fc(h), self.forecast_fc(h)


class NBEATSForecaster(BaseForecaster):
    def __init__(self, input_dim, seq_len, hidden_dim=48, num_blocks=2,
                 output_dim=20, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.input_dim = input_dim
        flat_dim = seq_len * input_dim
        self.blocks = nn.ModuleList([
            NBEATSBlock(flat_dim, hidden_dim, output_dim) for _ in range(num_blocks)
        ])

    def forward(self, x):
        residual = x.reshape(x.size(0), -1)
        total_forecast = torch.zeros(
            x.size(0), self.blocks[0].forecast_fc.out_features, device=x.device
        )
        for block in self.blocks:
            backcast, forecast = block(
                residual.reshape(x.size(0), self.seq_len, self.input_dim)
            )
            residual = residual - backcast
            total_forecast = total_forecast + forecast
        return self._apply_output_head(total_forecast, x)