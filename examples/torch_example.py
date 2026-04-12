import torch
import torch.fx as fx
from frontend.torch_to_helion import translate_fx_to_helion
from mlir_backend.emit_linalg import lower_helion_to_linalg

# Simple matmul example
class MyModule(torch.nn.Module):
    def forward(self, x, y):
        return torch.matmul(x, y)

module = MyModule()
x = torch.randn(4, 4)
y = torch.randn(4, 4)

# Trace with FX
traced = fx.symbolic_trace(module)
print("FX Graph:")
print(traced.graph)

# Translate FX → Helion MLIR (pass example_inputs for dynamic shape inference)
helion_module = translate_fx_to_helion(traced, example_inputs=[x, y])
print("\nHelion MLIR:")
print(helion_module)

# Lower Helion → Linalg
lower_helion_to_linalg(helion_module)
print("\nLowered Linalg MLIR:")
print(helion_module)
