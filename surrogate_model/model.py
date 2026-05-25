import torch
import torch.nn as nn


class SurrogateMLP(nn.Module):
    """
    Feed-forward neural network that predicts aircraft movement
    in local metre coordinates.

    Input:
        onboard sensor features

    Output:
        [delta_north_m, delta_east_m, delta_alt_m]
    """

    def __init__(self, input_dim: int, output_dim: int = 3):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.05),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, output_dim),
        )

    def forward(self, x):
        return self.network(x)