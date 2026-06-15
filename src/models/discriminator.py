"""PatchGAN discriminator for conditional image translation."""
import torch
import torch.nn as nn


class PatchDiscriminator(nn.Module):
    """70x70 PatchGAN discriminator.

    Concatenates IR input and RGB image, then classifies each patch
    as real or fake.

    Parameters
    ----------
    in_channels : int
        Total input channels (e.g. 1 IR + 3 RGB = 4).
    base : int
        Base channel count.
    """

    def __init__(self, in_channels: int = 4, base: int = 64):
        super().__init__()

        def block(in_ch: int, out_ch: int, norm: bool = True):
            layers = [nn.Conv2d(in_ch, out_ch, 4, stride=2, padding=1)]
            if norm:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.net = nn.Sequential(
            *block(in_channels, base, norm=False),
            *block(base, base * 2),
            *block(base * 2, base * 4),
            nn.Conv2d(base * 4, base * 8, 4, stride=1, padding=1),
            nn.BatchNorm2d(base * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base * 8, 1, 4, stride=1, padding=1),
        )

    def forward(self, ir: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
        """Forward pass: concatenate IR and RGB, return patch predictions."""
        return self.net(torch.cat([ir, rgb], dim=1))


if __name__ == "__main__":
    D = PatchDiscriminator(in_channels=4, base=64)
    ir = torch.randn(1, 1, 256, 256)
    rgb = torch.randn(1, 3, 256, 256)
    out = D(ir, rgb)
    print(f"Discriminator output: {out.shape}")
    print("PatchDiscriminator test passed.")
