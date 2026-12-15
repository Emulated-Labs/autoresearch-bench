import math
import torch
from torch import nn
import torch.nn.functional as F

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.MultiheadAttention(16, 4, batch_first=True)
        self.norm1 = nn.LayerNorm(16)
        self.norm2 = nn.LayerNorm(16)
        self.fc1 = nn.Linear(16, 32)
        self.fc2 = nn.Linear(32, 16)

    def forward(self, x):
        y = self.norm1(x)
        x = x + self.attention(y, y, y, need_weights=False)[0]
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x)), approximate='none'))

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(8, 16, 3, padding=1)
        self.conv2 = nn.Conv1d(16, 16, 3, stride=2, padding=1)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.head = nn.Linear(16, 5)
        p = torch.arange(16, dtype=torch.float32)[:, None]
        f = torch.exp(-math.log(10000) * torch.arange(0, 16, 2, dtype=torch.float32) / 16)
        pe = torch.zeros(16, 16)
        pe[:, 0::2] = torch.sin(p*f)
        pe[:, 1::2] = torch.cos(p*f)
        self.register_buffer('position', pe, persistent=False)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = F.gelu(self.conv1(x), approximate='none')
        x = F.gelu(self.conv2(x), approximate='none').transpose(1, 2)
        x = x + self.position[:x.shape[1]]
        for block in self.blocks:
            x = block(x)
        return self.head(x.mean(dim=1))

# Verifier-side encoder definition.
