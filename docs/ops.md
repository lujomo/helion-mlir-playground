# Supported Operations

This document lists every op the pipeline can translate, how it maps through
each layer, and its MLIR representation.

---

## helion.matmul

**Computes:** `C = A @ B`

| Layer    | Representation                                          |
|----------|---------------------------------------------------------|
| PyTorch  | `torch.matmul(x, y)`                                   |
| FX       | `call_function` with `target=torch.matmul`              |
| Export   | `aten.mm.default(x, y)` (2-D); `aten.matmul.default` (N-D) |
| Helion   | `helion.matmul(%lhs, %rhs) : (tensor<MxKxf32>, tensor<KxNxf32>) -> tensor<MxNxf32>` |
| Linalg   | `linalg.matmul ins(%lhs, %rhs) outs(%empty)`            |

---

## helion.add

**Computes:** Element-wise addition `C = A + B`

| Layer    | Representation                                          |
|----------|---------------------------------------------------------|
| PyTorch  | `torch.add(x, y)` or `x + y`                           |
| FX       | `call_function` with `target=torch.add` or `operator.add` |
| Export   | `aten.add.Tensor(x, y)`                                 |
| Helion   | `helion.add(%lhs, %rhs) : (tensor<...>, tensor<...>) -> tensor<...>` |
| Linalg   | `linalg.add ins(%lhs, %rhs) outs(%empty)`               |

---

## helion.relu

**Computes:** `y = max(0, x)` element-wise

| Layer    | Representation                                          |
|----------|---------------------------------------------------------|
| PyTorch  | `torch.relu(x)` or `F.relu(x)`                         |
| FX       | `call_function` with `target=torch.relu`                |
| Export   | `aten.relu.default(x)`                                  |
| Helion   | `helion.relu(%inp) : tensor<...> -> tensor<...>`        |
| Linalg   | `linalg.generic` with body `arith.maximumf(%x, 0.0)`   |

The `linalg.generic` has identity indexing maps and all-parallel iterator
types, making it a straightforward pointwise op.

---

## helion.softmax

**Computes:** `y_i = exp(x_i) / sum_j(exp(x_j))` along a given dimension

| Layer    | Representation                                          |
|----------|---------------------------------------------------------|
| PyTorch  | `F.softmax(x, dim=d)`                                   |
| FX       | `call_function` with `target=F.softmax`, `args=(x, d)` |
| Export   | `aten._softmax.default(x, dim, half_to_float)`          |
| Helion   | `helion.softmax {dim=d} (%inp) : tensor<...> -> tensor<...>` |
| Linalg   | `linalg.softmax dimension(d) ins(%inp) outs(%empty)`    |

The `dim` is stored as an `IntegerAttr` on the `helion.softmax` op and read
back by the linalg lowering pass.

---

## helion.conv2d

**Computes:** 2-D convolution in NCHW layout (batch, channels, height, width)

| Layer    | Representation                                          |
|----------|---------------------------------------------------------|
| PyTorch  | `F.conv2d(x, w, stride=s, padding=p, dilation=d, groups=g)` |
| FX       | `call_function` with `target=F.conv2d`                  |
| Export   | `aten.convolution.default(x, w, bias, stride, padding, dilation, transposed, output_padding, groups)` |
| Helion   | `helion.conv2d {stride=[s,s], padding=[p,p], dilation=[d,d], groups=g} (%inp, %weight) -> tensor<NFHW>` |
| Linalg   | `linalg.conv_2d_nchw_fchw {strides, dilations} ins(%inp, %weight) outs(%empty)` |

Stride, padding, dilation and groups are stored as dense integer array
attributes on the `helion.conv2d` op.  The linalg lowering uses `strides`
and `dilations`; `padding` and `groups=1` are currently assumed to be
handled by the caller (pad the input before passing it in).

---

## Adding a New Op

1. **IR** — add a `@dataclass` subclass of `Op` in `helion_ir/helion.py`
   (e.g. `HelionLayerNorm`).
2. **Frontend** — add an entry to `_OP_HANDLERS` in
   `frontend/torch_to_helion.py` mapping the PyTorch target to an emitter
   function that calls `ir.Operation.create("helion.layernorm", ...)`.
3. **Export frontend** — add the corresponding aten target in
   `frontend/export_to_helion.py`.
4. **Backend** — add a lowering function in `mlir_backend/emit_linalg.py`
   and register it in `_LOWERING_FNS`.
5. **Tests** — add a test in `tests/test_frontend.py` and
   `tests/test_pipeline.py`.
