import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from backend.checkers_logic import P1, P2, P1_KING, P2_KING

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x += residual
        return F.relu(x)

class CheckersNet(nn.Module):
    """
    Two-Headed Residual CNN per Professor Cho's methodology.
    """
    def __init__(self, num_res_blocks=4, channels=64, dropout_rate=0.2):
        super(CheckersNet, self).__init__()
        # Input: 5 channels (Red, White, Red_King, White_King, Turn)
        self.conv_in = nn.Conv2d(5, channels, kernel_size=3, padding=1, bias=False)
        self.bn_in = nn.BatchNorm2d(channels)
        
        self.res_blocks = nn.ModuleList([
            ResidualBlock(channels) for _ in range(num_res_blocks)
        ])
        
        self.flattened_size = channels * 8 * 8
        
        # Head 1: P(Red Win)
        self.head_red_win = nn.Sequential(
            nn.Linear(self.flattened_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        # Head 2: P(White Win)
        self.head_white_win = nn.Sequential(
            nn.Linear(self.flattened_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = F.relu(self.bn_in(self.conv_in(x)))
        for block in self.res_blocks:
            x = block(x)
            
        x = x.view(x.size(0), -1)
        p_red = self.head_red_win(x).squeeze(-1)
        p_white = self.head_white_win(x).squeeze(-1)
        
        return p_red, p_white

def encode_board(state):
    """
    Encode board state into 5-channel tensor [8, 8, 5] (absolute encoding).
    Format per professor:
        Channel 0: Red pieces (P1)
        Channel 1: White pieces (P2)
        Channel 2: Red kings (P1_KING)
        Channel 3: White kings (P2_KING)
        Channel 4: Turn indicator (1.0 for Red's turn, 0.0 for White's turn)
    """
    encoded = encode_board_np(state["board"], state.get("current_player", P1))
    return torch.from_numpy(encoded).unsqueeze(0)  # Add batch dimension


_PIECE_CODES = np.array([P1, P2, P1_KING, P2_KING]).reshape(4, 1, 1)


def encode_board_np(board, current_player):
    """Vectorized version of encode_board: returns a (5, 8, 8) float32 array."""
    b = np.asarray(board, dtype=np.int8)
    encoded = np.empty((5, 8, 8), dtype=np.float32)
    # Channels 0-3: one plane per piece type (P1, P2, P1_KING, P2_KING)
    encoded[:4] = (b[None, :, :] == _PIECE_CODES)
    # Channel 4: turn indicator
    encoded[4] = 1.0 if current_player == P1 else 0.0
    return encoded


def flip_colors(encoded):
    """
    Colour-swap symmetry used for data augmentation: rotate the board 180 degrees
    and swap Red/White planes. A position with Red to move becomes the mirror
    position with White to move, so the Red/White win labels swap too.
    Works on a (5, 8, 8) or (N, 5, 8, 8) array.
    """
    rot = encoded[..., ::-1, ::-1]
    out = np.empty_like(encoded)
    out[..., 0, :, :] = rot[..., 1, :, :]
    out[..., 1, :, :] = rot[..., 0, :, :]
    out[..., 2, :, :] = rot[..., 3, :, :]
    out[..., 3, :, :] = rot[..., 2, :, :]
    out[..., 4, :, :] = 1.0 - rot[..., 4, :, :]
    return out
