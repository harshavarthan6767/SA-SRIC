"""U-Net encoder-decoder for image-to-image translation."""
from __future__ import annotations

import torch
import torch.nn as nn
from .blocks import ConvBlock, ResidualBlock


class UNetIR2RGB(nn.Module):
    """U-Net with skip connections.

    Parameters
    ----------
    in_channels : int
        Number of input channels (1 for single-channel IR).
    out_channels : int
        Number of output channels (3 for RGB, 1 for IR, N for semantic logits).
    base : int
        Base channel count; doubled at each encoder level.
    output_activation : str or None
        'sigmoid', 'tanh', or None (raw logits).
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 3,
        base: int = 64,
        output_activation: str | None = "sigmoid",
    ):
        super().__init__()
        self.output_activation = output_activation

        # Encoder
        self.e1 = ConvBlock(in_channels, base)
        self.e2 = ConvBlock(base, base * 2)
        self.e3 = ConvBlock(base * 2, base * 4)
        self.e4 = ConvBlock(base * 4, base * 8)

        self.pool = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = nn.Sequential(
            ConvBlock(base * 8, base * 16),
            ResidualBlock(base * 16),
            ResidualBlock(base * 16),
        )

        # Decoder
        self.u4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.d4 = ConvBlock(base * 16, base * 8)
        self.u3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.d3 = ConvBlock(base * 8, base * 4)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.d2 = ConvBlock(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.d1 = ConvBlock(base * 2, base)

        self.out = nn.Conv2d(base, out_channels, 1)

    def _apply_output_activation(self, x: torch.Tensor) -> torch.Tensor:
        if self.output_activation == "sigmoid":
            return torch.sigmoid(x)
        elif self.output_activation == "tanh":
            return torch.tanh(x)
        elif self.output_activation is None:
            return x
        else:
            raise ValueError(
                f"Unsupported output_activation: {self.output_activation}"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        e4 = self.e4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.d4(torch.cat([self.u4(b), e4], dim=1))
        d3 = self.d3(torch.cat([self.u3(d4), e3], dim=1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], dim=1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], dim=1))
        return self._apply_output_activation(self.out(d1))


if __name__ == "__main__":
    model = UNetIR2RGB(in_channels=1, out_channels=3, base=64)
    x = torch.randn(1, 1, 256, 256)
    y = model(x)
    print(f"Input: {x.shape} -> Output: {y.shape}")
    assert y.shape == (1, 3, 256, 256), f"Expected (1,3,256,256), got {y.shape}"
    print("U-Net shape test passed.")
