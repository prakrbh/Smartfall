"""
SmartFall GRU Model
===================
A GRU-based neural network for binary fall detection using
6-axis IMU sensor data (accelerometer + gyroscope).

Architecture:
    Input (batch, 6, 40) -> GRU (2 layers, 256 hidden) -> ReLU -> FC -> Output (2 classes)

The model expects input tensors of shape (batch_size, num_channels, window_size)
where:
    - num_channels = 6 (acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z)
    - window_size  = 40 (timesteps at 100Hz, i.e., 400ms sliding window)

Output is a tensor of shape (batch_size, 2) representing logits for
[non-fall, fall] classes.
"""

import torch
import torch.nn as nn


class GRUNet(nn.Module):
    """
    GRU-based network for fall detection classification.

    Parameters
    ----------
    input_dim : int
        Number of features per timestep (default: 40, the window size).
    hidden_dim : int
        Number of hidden units in each GRU layer (default: 256).
    output_dim : int
        Number of output classes (default: 2 — fall vs. non-fall).
    n_layers : int
        Number of stacked GRU layers (default: 2).
    device : str
        Device to place hidden state tensors on (default: "cpu").
    """

    def __init__(
        self,
        input_dim: int = 40,
        hidden_dim: int = 256,
        output_dim: int = 2,
        n_layers: int = 2,
        device: str = "cpu",
    ):
        super(GRUNet, self).__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.device = device

        # Multi-layer GRU with batch_first=True so input is (batch, seq, features)
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
        )
        self.relu = nn.ReLU()
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, num_channels, window_size).
            Channels are [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z].

        Returns
        -------
        torch.Tensor
            Logits of shape (batch_size, output_dim).
        """
        h0 = self._init_hidden(x)
        out, _ = self.gru(x, h0)
        # Take the output at the last timestep, apply ReLU, then classify
        out = self.fc(self.relu(out[:, -1]))
        return out

    def _init_hidden(self, x: torch.Tensor) -> torch.Tensor:
        """Initialize hidden state with zeros."""
        return torch.zeros(
            self.n_layers, x.size(0), self.hidden_dim, device=self.device
        )


def build_model(device: str = "cpu") -> GRUNet:
    """
    Factory function that returns a SmartFall GRU model with the
    default hyperparameters used in training.

    Parameters
    ----------
    device : str
        "cpu" or "cuda:0".

    Returns
    -------
    GRUNet
        Model moved to the specified device.
    """
    model = GRUNet(
        input_dim=40,
        hidden_dim=256,
        output_dim=2,
        n_layers=2,
        device=device,
    )
    return model.to(device)


def load_model(weights_path: str, device: str = "cpu") -> GRUNet:
    """
    Load a trained SmartFall model from a .pth weights file.

    Parameters
    ----------
    weights_path : str
        Path to the saved state_dict (.pth file).
    device : str
        Device to map the model to.

    Returns
    -------
    GRUNet
        Model with loaded weights, set to eval mode.
    """
    model = build_model(device)
    model.load_state_dict(
        torch.load(weights_path, map_location=device, weights_only=True)
    )
    model.eval()
    return model
