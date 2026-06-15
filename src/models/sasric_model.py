"""SA-SRIC: Semantic-Aware Super-Resolved IR Colorization model."""
from __future__ import annotations

import torch
import torch.nn as nn
from .unet import UNetIR2RGB


class SASRICModel(nn.Module):
    """Multi-head model: RGB generator + IR enhancer + semantic segmentation.

    Parameters
    ----------
    in_channels : int
        Input channels (1 for single-channel IR).
    base : int
        Base channel count for the main RGB generator U-Net.
    semantic_classes : int
        Number of semantic classes.
    """

    def __init__(
        self,
        in_channels: int = 1,
        base: int = 64,
        semantic_classes: int = 5,
    ):
        super().__init__()

        self.rgb_generator = UNetIR2RGB(
            in_channels=in_channels,
            out_channels=3,
            base=base,
            output_activation="sigmoid",
        )

        self.ir_enhancer = UNetIR2RGB(
            in_channels=in_channels,
            out_channels=1,
            base=base // 2,
            output_activation="sigmoid",
        )

        self.semantic_head = UNetIR2RGB(
            in_channels=in_channels,
            out_channels=semantic_classes,
            base=base // 2,
            output_activation=None,  # raw logits for CrossEntropyLoss
        )

    def forward(self, ir: torch.Tensor) -> dict[str, torch.Tensor]:
        rgb = self.rgb_generator(ir)
        enhanced_ir = self.ir_enhancer(ir)
        sem_logits = self.semantic_head(ir)
        return {
            "rgb": rgb,
            "enhanced_ir": enhanced_ir,
            "sem_logits": sem_logits,
        }


if __name__ == "__main__":
    model = SASRICModel(in_channels=1, base=64, semantic_classes=5)
    x = torch.randn(2, 1, 256, 256)
    out = model(x)

    assert out["rgb"].shape == (2, 3, 256, 256), f"RGB shape: {out['rgb'].shape}"
    assert out["enhanced_ir"].shape == (2, 1, 256, 256), f"IR shape: {out['enhanced_ir'].shape}"
    assert out["sem_logits"].shape == (2, 5, 256, 256), f"Sem shape: {out['sem_logits'].shape}"

    print("SA-SRIC shape test passed.")
    print(f"  rgb:         {out['rgb'].shape}")
    print(f"  enhanced_ir: {out['enhanced_ir'].shape}")
    print(f"  sem_logits:  {out['sem_logits'].shape}")
