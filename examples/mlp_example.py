"""
MLP example: matmul followed by relu.

Demonstrates that the pipeline handles multiple chained ops and that dynamic
shape inference correctly propagates through both operations.

Pipeline: PyTorch FX → Helion MLIR → Linalg MLIR
"""

import torch
import torch.fx as fx
from frontend.torch_to_helion import translate_fx_to_helion
from mlir_backend.emit_linalg import lower_helion_to_linalg


class MLP(torch.nn.Module):
    def forward(self, x, w):
        return torch.relu(torch.matmul(x, w))


model = MLP()
x = torch.randn(4, 8)
w = torch.randn(8, 4)

# Trace with FX
traced = fx.symbolic_trace(model)
print("FX Graph:")
print(traced.graph)

# Translate FX → Helion MLIR
helion_module = translate_fx_to_helion(traced, example_inputs=[x, w])
print("\nHelion MLIR (matmul + relu):")
print(helion_module)

# Lower Helion → Linalg
lower_helion_to_linalg(helion_module)
print("\nLowered Linalg MLIR:")
print(helion_module)
