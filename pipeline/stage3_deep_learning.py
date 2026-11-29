"""
Stage 3: Deep Learning Core — CNN Feature Extractor + LSTM Temporal Predictor.

CNN: Learns optimal feature representations from RFM data, eliminating
     manual feature engineering debt. Trained to predict cluster assignments.
     Z = (X * W)(i) = Σ_m X(i+m)·W(m)

LSTM: Forecasts future system states before concept drift manifests.
      C_t = f_t ⊙ C_{t-1} + i_t ⊙ Ĉ_t
      Enables proactive rather than reactive adaptation.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from typing import List, Tuple, Optional


# ─── CNN Feature Extractor ───────────────────────────────────────────


class FeatureExtractorCNN(nn.Module):
    """
    1D CNN that learns compressed feature representations from RFM vectors.

    Input:  (batch, 1, 3)  — 1 channel, 3 RFM features
    Output: (batch, feature_dim) — learned feature map
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 16,
                 kernel_size: int = 2, n_clusters: int = 4):
        super().__init__()
        # Conv output length: 3 - kernel_size + 1 = 2 (with kernel_size=2)
        conv_output_len = 3 - kernel_size + 1
        self.feature_dim = out_channels * conv_output_len

        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size),
            nn.ReLU(),
        )

        # Classification head (used during training, removed for extraction)
        self.classifier = nn.Linear(self.feature_dim, n_clusters)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Forward through conv layers only. Returns feature map."""
        # x shape: (batch, 1, 3)
        h = self.conv(x)               # (batch, out_channels, conv_output_len)
        return h.view(h.size(0), -1)   # (batch, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Full forward pass with classification head (for training)."""
        features = self.extract_features(x)
        return self.classifier(features)


# ─── LSTM Temporal Predictor ─────────────────────────────────────────


class TemporalPredictorLSTM(nn.Module):
    """
    LSTM that predicts next-month RFM values from historical sequences.

    Input:  (batch, seq_len, 3) — sequence of monthly RFM vectors
    Output: (batch, 3) — predicted next-month RFM
    """

    def __init__(self, input_size: int = 3, hidden_size: int = 32,
                 num_layers: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, input_size)  # Predict 3 RFM values

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (batch, seq_len, 3)

        Returns
        -------
        predicted : (batch, 3) — predicted next timestep RFM values
        """
        lstm_out, _ = self.lstm(x)          # (batch, seq_len, hidden_size)
        last_hidden = lstm_out[:, -1, :]    # (batch, hidden_size)
        return self.fc(last_hidden)         # (batch, 3)


# ─── Deep Learning Core Orchestrator ─────────────────────────────────


class DeepLearningCore:
    """Orchestrates CNN feature extraction and LSTM temporal prediction."""

    def __init__(
        self,
        n_clusters: int = 4,
        cnn_out_channels: int = 16,
        cnn_kernel_size: int = 2,
        cnn_lr: float = 1e-3,
        cnn_epochs: int = 20,
        lstm_hidden_size: int = 32,
        lstm_num_layers: int = 1,
        lstm_lr: float = 1e-3,
        lstm_epochs: int = 30,
        device: str = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.n_clusters = n_clusters

        # CNN
        self.cnn = FeatureExtractorCNN(
            out_channels=cnn_out_channels,
            kernel_size=cnn_kernel_size,
            n_clusters=n_clusters,
        ).to(self.device)
        self.cnn_optimizer = torch.optim.Adam(self.cnn.parameters(), lr=cnn_lr)
        self.cnn_criterion = nn.CrossEntropyLoss()
        self.cnn_epochs = cnn_epochs

        # LSTM
        self.lstm = TemporalPredictorLSTM(
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
        ).to(self.device)
        self.lstm_optimizer = torch.optim.Adam(self.lstm.parameters(), lr=lstm_lr)
        self.lstm_criterion = nn.MSELoss()
        self.lstm_epochs = lstm_epochs

        # Track prediction accuracy for debt measurement
        self.last_lstm_mse = None

    def train_cnn(self, X: np.ndarray, labels: np.ndarray) -> float:
        """
        Train CNN to predict cluster labels from RFM features.

        Parameters
        ----------
        X : (N, 3) normalized RFM features
        labels : (N,) cluster assignments from Stage 2

        Returns
        -------
        Final training loss.
        """
        self.cnn.train()

        # Reshape for Conv1d: (N, 1, 3)
        X_tensor = torch.FloatTensor(X).unsqueeze(1).to(self.device)
        y_tensor = torch.LongTensor(labels).to(self.device)

        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=256, shuffle=True)

        final_loss = 0.0
        for epoch in range(self.cnn_epochs):
            epoch_loss = 0.0
            for batch_X, batch_y in loader:
                self.cnn_optimizer.zero_grad()
                logits = self.cnn(batch_X)
                loss = self.cnn_criterion(logits, batch_y)
                loss.backward()
                self.cnn_optimizer.step()
                epoch_loss += loss.item() * len(batch_X)
            final_loss = epoch_loss / len(dataset)

        return final_loss

    def get_cnn_features(self, X: np.ndarray) -> np.ndarray:
        """
        Extract learned features from CNN (no classification head).

        Parameters
        ----------
        X : (N, 3) normalized RFM features

        Returns
        -------
        features : (N, feature_dim) CNN-compressed features
        """
        self.cnn.eval()
        X_tensor = torch.FloatTensor(X).unsqueeze(1).to(self.device)

        with torch.no_grad():
            features = self.cnn.extract_features(X_tensor)

        return features.cpu().numpy()

    def train_lstm(self, sequences: List[np.ndarray]) -> float:
        """
        Train LSTM on customer RFM history sequences.

        Parameters
        ----------
        sequences : list of arrays, each shape (seq_len+1, 3)
            For each customer, a sequence of monthly RFM values.
            The last timestep is the prediction target.

        Returns
        -------
        Final training loss (MSE).
        """
        if not sequences:
            return 0.0

        self.lstm.train()

        # Split into input sequences and targets
        X_list, y_list = [], []
        for seq in sequences:
            X_list.append(seq[:-1])   # All but last as input
            y_list.append(seq[-1])    # Last as target

        X_tensor = torch.FloatTensor(np.array(X_list)).to(self.device)
        y_tensor = torch.FloatTensor(np.array(y_list)).to(self.device)

        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=128, shuffle=True)

        final_loss = 0.0
        for epoch in range(self.lstm_epochs):
            epoch_loss = 0.0
            for batch_X, batch_y in loader:
                self.lstm_optimizer.zero_grad()
                predictions = self.lstm(batch_X)
                loss = self.lstm_criterion(predictions, batch_y)
                loss.backward()
                self.lstm_optimizer.step()
                epoch_loss += loss.item() * len(batch_X)
            final_loss = epoch_loss / len(dataset)

        self.last_lstm_mse = final_loss
        return final_loss

    def get_lstm_predictions(
        self, sequences: List[np.ndarray]
    ) -> Tuple[np.ndarray, Optional[float]]:
        """
        Predict next-month RFM for customers with history.

        Parameters
        ----------
        sequences : list of arrays, each shape (seq_len, 3)

        Returns
        -------
        predictions : (N, 3) predicted next-month RFM values
        mse : float or None — MSE against actual if available
        """
        if not sequences:
            return np.empty((0, 3)), None

        self.lstm.eval()
        X_tensor = torch.FloatTensor(np.array(sequences)).to(self.device)

        with torch.no_grad():
            predictions = self.lstm(X_tensor)

        return predictions.cpu().numpy(), self.last_lstm_mse

    @property
    def cnn_feature_dim(self) -> int:
        """Dimensionality of CNN output features."""
        return self.cnn.feature_dim
