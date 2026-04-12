"""
Convolution example: F.conv2d on a small feature map.

Input:  (1, 3, 8, 8)  — batch=1, channels=3, height=8, width=8
Weight: (16, 3, 3, 3) — 16 output channels, 3 input channels, 3×3 kernel
Output: (1, 16, 6, 6) — no padding, stride=1

Pipeline: PyTorch FX → Helion MLIR → Linalg MLIR
"""

import torch
import torch.fx as fx
import torch.nn.functional as F
from frontend.torch_to_helion import translate_fx_to_helion
from mlir_backend.emit_linalg import lower_helion_to_linalg


class ConvNet(torch.nn.Module):
    def forward(self, x, w):
        return F.conv2d(x, w)


model = ConvNet()
x = torch.randn(1, 3, 8, 8)
w = torch.randn(16, 3, 3, 3)

# Trace with FX
traced = fx.symbolic_trace(model)
print("FX Graph:")
print(traced.graph)

# Translate FX → Helion MLIR
helion_module = translate_fx_to_helion(traced, example_inputs=[x, w])
print("\nHelion MLIR:")
print(helion_module)

# Lower Helion → Linalg
lower_helion_to_linalg(helion_module)
print("\nLowered Linalg MLIR:")
print(helion_module)
