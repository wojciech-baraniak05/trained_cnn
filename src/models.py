from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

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
            nn.Sequential(nn.Flatten(), nn.Dropout(0.3)),
            # nn.Flatten(),
            # nn.Dropout(0.5),
            nn.Linear(1024, 64),
            nn.ReLU(),
            nn.Linear(64,1)
        )
    def forward(self,x):
        x = self.head(self.block(x))
        return x


class ResidualBlock(nn.Module):
    """ robi blok który dla kształtu B x C_in x W x H zwraca B x C_out x W x H """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int=3, stride: int = 1) -> None:
        super().__init__()
        padding = kernel_size //2
        self.block = nn.Sequential(# conv1 -> batchnorm1 -> relu -> conv2 -> batchnorm2
            nn.Conv2d(
            in_channels= in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride,
            bias=False 
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(
            in_channels= out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
            stride=1,
            bias=False), #conv2
            nn.BatchNorm2d(out_channels)
        )

        self.downsample = None
        if stride != 1 or out_channels != in_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(
                    in_channels= in_channels,
                    out_channels=out_channels,
                    kernel_size=1,
                    padding=0, # żeby przy jądrze=1 zachowany był wymiar
                    stride=stride,
                    bias=False
                    ),
                nn.BatchNorm2d(out_channels)
            )
    def forward(self, x: torch.Tensor):
        identity = self.downsample(x) if self.downsample else x
        return  F.relu(self.block(x) + identity)


class CatDogResNet(nn.Module):
    def __init__(self, blocks_per_stage: int = 2) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )  # B x 32 x 112 x 112

        layers = []
        in_ch = 32
        for out_ch in (32, 64, 128, 256):  # 56 -> 28 -> 14 -> 7
            layers.append(ResidualBlock(in_ch, out_ch, stride=2)) # dodanie zmniejszenia
            for _ in range(blocks_per_stage - 1):
                layers.append(ResidualBlock(out_ch, out_ch))# w tym samym wymiarze
            in_ch = out_ch
        self.stages = nn.Sequential(*layers)

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.stages(self.stem(x)))





class CatDogResNet2(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )  # B x 32 x 112 x 112


        self.stages = nn.Sequential(
            ResidualBlock(32,64,5),
            ResidualBlock(64,128,3, stride=2),# 56
            ResidualBlock(128,256,3),
            ResidualBlock(256,512,3, stride=2),# 28
            ResidualBlock(512,512,3) # 512x28x28
        )

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(3),# 512x3x3
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(512*9, 512),
            nn.ReLU(),
            nn.Linear(512,1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.stages(self.stem(x)))





