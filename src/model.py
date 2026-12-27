from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

class CatDogConvNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()


        def _block(c_in, c_out, k_size=3, padding=1):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=k_size, padding=padding, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2))
        self.block = nn.Sequential(
            _block(3, 16, 3, 1),# 112
            _block(16, 32, 3, 1),# 56
            _block(32, 64, 3, 1),# 28
            _block(64, 128, 3, 1),# 14
            _block(128, 256, 3, 1),# 7
        )# 256x7x7

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(2),# 256x2x2
            nn.Flatten(),
            # nn.Dropout(0.5),
            nn.Linear(1024, 64),
            nn.ReLU(),
            nn.Linear(64,1)
        )
    def forward(self,x):
        x = self.head(self.block(x))
        return x





