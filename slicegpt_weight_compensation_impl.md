# SliceGPT Weight Compensation — Implementation Spec

## Overview

Two classes are required. They must be applied in order:

1. `LayerNormFusion` — absorbs all linear components of LayerNorm into adjacent weight
   matrices, converting the network to RMSNorm-only. This is the weight compensation step.
2. `RotateAndSlice` — computes a per-block PCA rotation from calibration data, absorbs it
   into the weights via Theorem 1, then truncates each weight matrix to the target dimension.

Both classes operate **in-place** on the model's `nn.Parameter` tensors.

---

## Assumptions / Constraints

- Model uses standard `nn.Linear` layers (with or without bias).
- LayerNorm instances are standard `nn.LayerNorm` or `nn.RMSNorm` (or equivalent with
  `.weight` and optional `.bias` attributes).
- The caller supplies three lists extracted from the model, in forward-pass order:
  - `ln_list`: list of LayerNorm modules, one per block boundary (including initial embed norm).
  - `win_list`: list of `nn.Linear` input projection modules per block (or concatenated W_in).
  - `wout_list`: list of `nn.Linear` output projection modules per block.
- Embedding matrix: `nn.Embedding` or `nn.Linear` (weight shape `[vocab, D]`).
- LM head: `nn.Linear` (weight shape `[D, vocab]`, may share weights with embedding).
- `D` is the residual stream / embedding dimension throughout.

---

## Class 1: `LayerNormFusion`

### Purpose

Convert every LayerNorm in the network into a pure RMSNorm (non-linear only, no affine
parameters) by folding the scale `alpha` and bias `beta` into adjacent linear weights.
Also folds the mean-subtraction matrix `M = I - (1/D) * 11^T` into each `W_out`.

After this class runs, every LayerNorm's `.weight` and `.bias` should be neutralised
(weight → ones, bias → zeros) or the modules replaced with plain RMSNorm.

### Constructor

```python
class LayerNormFusion:
    def __init__(
        self,
        ln_list:   list[nn.Module],   # LayerNorm modules, length L+1
        win_list:  list[nn.Linear],   # W_in per block,   length L
        wout_list: list[nn.Linear],   # W_out per block,  length L
        embed:     nn.Embedding,      # token embedding
        head:      nn.Linear,         # LM head (W_head)
        D:         int,               # embedding dimension
    ): ...
```

### Method: `fuse()`

Apply all three absorption operations sequentially.

```
def fuse(self) -> None
```

**Step 1 — Absorb LN scale (alpha) into W_in of the next block:**

For block ℓ = 0 … L-1:

```
alpha = ln_list[ℓ].weight.data           # shape [D]
win_list[ℓ].weight.data *= alpha[:, None]  # broadcast: [D, d_out] *= [D, 1]
if win_list[ℓ].bias is not None:
    win_list[ℓ].bias.data *= alpha
```

For the final LayerNorm (before the LM head):

```
alpha_final = ln_list[L].weight.data
head.weight.data *= alpha_final[:, None]
if head.bias is not None:
    head.bias.data *= alpha_final
```

**Step 2 — Absorb mean-subtraction M into W_out and embed:**

Mean-subtraction is equivalent to subtracting the column mean from each column of the weight.

For block ℓ = 0 … L-1:

```
# W_out has shape [d_in, D]. We want W_out @ M where M = I - (1/D) 11^T.
# W_out @ M = W_out - (1/D) * W_out @ 11^T
#           = W_out - (1/D) * (column-sum of W_out broadcast across columns)
col_mean = wout_list[ℓ].weight.data.mean(dim=1, keepdim=True)  # [d_in, 1]
wout_list[ℓ].weight.data -= col_mean                            # subtract from each col
```

For the embedding matrix (shape `[vocab, D]`):

```
col_mean = embed.weight.data.mean(dim=1, keepdim=True)   # [vocab, 1]
embed.weight.data -= col_mean
```

**Step 3 — Absorb LN bias (beta) into W_out output bias:**

For block ℓ = 0 … L-1 where `ln_list[ℓ]` has a `.bias` attribute:

```
beta = ln_list[ℓ].bias.data                          # shape [D]
# beta flows through the next W_in; its contribution to the output is beta @ W_in @ ...
# However the standard SliceGPT treatment is to push beta through W_out of the same block
# by treating it as an additive bias to the residual:
if wout_list[ℓ].bias is not None:
    wout_list[ℓ].bias.data += beta @ wout_list[ℓ].weight.data.T
else:
    # register a new bias parameter initialised to beta @ W_out^T
    bias_val = beta @ wout_list[ℓ].weight.data.T   # shape [D]
    wout_list[ℓ].bias = nn.Parameter(bias_val)
```

**Step 4 — Neutralise LN affine parameters:**

```
for ln in ln_list:
    ln.weight.data.fill_(1.0)
    if ln.bias is not None:
        ln.bias.data.zero_()
```

---

## Class 2: `RotateAndSlice`

### Purpose

For each block ℓ, compute the PCA basis `Q_ℓ` of the residual stream signal at that
point using calibration data. Absorb `Q_ℓ` into `W_in[ℓ]`, `W_out[ℓ-1]`, and embed / head
per Theorem 1. Store `shortcut_Q[ℓ] = Q_{ℓ-1}^T @ Q_ℓ` for use in the residual path.
Then slice all weight matrices from `D` to `D' = round(D * (1 - sparsity))`.

### Constructor

```python
class RotateAndSlice:
    def __init__(
        self,
        win_list:      list[nn.Linear],
        wout_list:     list[nn.Linear],
        embed:         nn.Embedding,
        head:          nn.Linear,
        D:             int,
        sparsity:      float,            # fraction of columns/rows to remove, e.g. 0.25
        device:        torch.device,
    ): ...
```

`shortcut_Q_list` is populated by `rotate_and_slice()` and should be registered as
buffers on the corresponding compressed layer modules by the caller after this class runs.

### Method: `collect_signals(model, calibration_loader) -> list[Tensor]`

Run calibration data through the model, hooking each block's output to record `X_ℓ`.

```
def collect_signals(
    self,
    model:              nn.Module,
    calibration_loader, # yields batches of token-id tensors
    hook_points:        list[nn.Module],  # modules to hook, one per block boundary
) -> list[Tensor]:                        # returns [X_0, X_1, ..., X_L], each [N_tok, D]
```

Implementation notes:
- Use `register_forward_hook` on each module in `hook_points`.
- Concatenate activations across all calibration batches along the token/sequence dimension.
- Detach and move to CPU to avoid OOM.
- Remove all hooks after collection.

### Method: `compute_Q(X: Tensor) -> Tensor`

Compute the orthogonal rotation matrix for a given signal matrix.

```
def compute_Q(self, X: Tensor) -> Tensor:
    # X: [N, D] — signal matrix from calibration
    # Returns Q: [D, D] — columns are eigenvectors sorted by descending eigenvalue

    C = X.T @ X                              # [D, D] covariance (unnormalised)
    eigenvalues, Q = torch.linalg.eigh(C)    # eigh for symmetric; ascending order
    Q = Q.flip(dims=[1])                     # reverse to descending eigenvalue order
    return Q                                 # [D, D], orthogonal
```

### Method: `rotate_and_slice(signals: list[Tensor]) -> list[Tensor]`

Core method. Takes the collected signals, computes one `Q_ℓ` per block, absorbs into
weights, and slices.

```
def rotate_and_slice(self, signals: list[Tensor]) -> list[Tensor]:
    # Returns shortcut_Q_list: list of [D', D'] tensors, one per block,
    # to be stored as buffers on the compressed layer modules.
```

**Full pseudocode:**

```
D'   = round(D * (1 - sparsity))
Q_prev = I_D    # identity for the initial step

shortcut_Q_list = []

# --- Embedding ---
Q_0 = compute_Q(signals[0])
embed.weight.data = embed.weight.data @ Q_0        # [vocab, D] @ [D, D]
embed.weight.data = embed.weight.data[:, :D']      # slice to D'

for ℓ in 0 … L-1:
    Q_curr = compute_Q(signals[ℓ + 1])             # signal at output of block ℓ

    # Absorb Q_prev^T into W_in (left-multiply)
    win_list[ℓ].weight.data  = Q_prev.T @ win_list[ℓ].weight.data
    #   [D, d_inner] ← [D, D] @ [D, d_inner]
    win_list[ℓ].weight.data  = win_list[ℓ].weight.data[:D', :]    # slice rows

    if win_list[ℓ].bias is not None:
        win_list[ℓ].bias.data = win_list[ℓ].bias.data             # bias unchanged (not rotated)

    # Absorb Q_curr into W_out (right-multiply)
    wout_list[ℓ].weight.data = wout_list[ℓ].weight.data @ Q_curr
    #   [d_inner, D] ← [d_inner, D] @ [D, D]
    wout_list[ℓ].weight.data = wout_list[ℓ].weight.data[:, :D']   # slice cols

    if wout_list[ℓ].bias is not None:
        wout_list[ℓ].bias.data = Q_curr.T @ wout_list[ℓ].bias.data
        wout_list[ℓ].bias.data = wout_list[ℓ].bias.data[:D']      # slice

    # Compute shortcut rotation for the residual connection
    shortcut_Q = (Q_prev.T @ Q_curr)[:D', :D']    # [D', D']
    shortcut_Q_list.append(shortcut_Q)

    Q_prev = Q_curr

# --- LM Head ---
head.weight.data = Q_prev.T @ head.weight.data     # [D, vocab] ← [D,D] @ [D, vocab]
head.weight.data = head.weight.data[:D', :]        # slice rows

if head.bias is not None:
    pass                                           # head bias is not rotated

return shortcut_Q_list
```

---

## Integration: How shortcut_Q is used at inference

In your compressed block's `forward()`, the residual must be rotated before addition
because it is in the basis of the previous block while the output is in the current block's basis:

```python
def forward(self, hidden_states, residual, ...):
    # hidden_states: [B, N, D'] — already in Q_curr basis (output of W_out)
    # residual:      [B, N, D'] — still in Q_prev basis

    if self.shortcut_Q is not None:
        residual = residual @ self.shortcut_Q    # rotate into Q_curr basis
    hidden_states = hidden_states + residual
    ...
```

`self.shortcut_Q` is a registered buffer of shape `[D', D']`.

When `shortcut_Q = I` (i.e., consecutive blocks happen to share the same PCA basis),
it degenerates to the standard residual addition.

---

## Calling Order

```python
# 1. Build lists from your model (caller's responsibility)
ln_list   = [...]   # LayerNorm modules
win_list  = [...]   # W_in modules
wout_list = [...]   # W_out modules

# 2. Fuse LayerNorms (weight compensation)
fuser = LayerNormFusion(ln_list, win_list, wout_list, embed, head, D)
fuser.fuse()

# 3. Collect calibration signals
ras = RotateAndSlice(win_list, wout_list, embed, head, D, sparsity, device)
signals = ras.collect_signals(model, calibration_loader, hook_points)

# 4. Rotate and slice
shortcut_Qs = ras.rotate_and_slice(signals)

# 5. Register shortcut_Q buffers on compressed layer modules (caller's responsibility)
for ℓ, layer in enumerate(compressed_layers):
    layer.register_buffer("shortcut_Q", shortcut_Qs[ℓ])
```

---

## Notes on Numerical Stability

- Use `torch.linalg.eigh` (not `eig`) — it guarantees real eigenvalues and orthogonal
  eigenvectors for symmetric inputs, which is what you want here.
- Compute the covariance `X.T @ X` in float32 even if the model runs in bfloat16; cast
  back after computing `Q`.
- If `D` is large (e.g. 4096+) and you have limited calibration tokens, the covariance
  estimate may be rank-deficient. Adding a small epsilon to the diagonal (`C += eps * I`)
  before `eigh` stabilises the rotation without meaningfully affecting `Q`.
- The `[:D', :]` slicing is always on the **last** rows/cols of the rotated weight, because
  `eigh` + flip puts the highest-variance directions first.
