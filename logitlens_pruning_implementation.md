# Logit Lens Row Attribution & Domain-Aware Hidden Dimension Pruning

**Goal:** Rather than using PCA (SliceGPT) to decide which hidden dimensions to drop,
use the logit lens to measure each row's contribution to the output distribution
per data domain. Use these importance scores to prune domain-specifically, then
merge the two smaller models back into one. 

**Model:** `meta-llama/Llama-3.1-8B-Instruct`  
**Domains:** `wikitext-2` (general) and `gsm8k` (math reasoning)  
**Sparsity target:** 25% of hidden dimensions dropped

---

## Overview

```
Domain A data (wiki)               Domain B data (gsm8k)
       │                                    │
       ▼                                    ▼
Row Attribution via Logit Lens    Row Attribution via Logit Lens
       │                                    │
       ▼                                    ▼
Importance map [L, D] for wiki    Importance map [L, D] for gsm8k
       │                                    │
       ▼                                    ▼
Drop low-importance rows           Drop low-importance rows
       │                                    │
       ▼                                    ▼
  Small model A                       Small model B
             │                       │
             ▼                       ▼
           Merge (task vector arithmetic)
                       │
                       ▼
             Single compressed model
```

---

## 1. Environment Setup

```bash
python -m venv logitlens_env
source logitlens_env/bin/activate

pip install torch==2.2.0 --index-url https://download.pytorch.org/whl/cu118
pip install transformers==4.40.0 accelerate datasets
pip install baukit                    # for clean hook-based activation extraction
pip install fancy_einsum einops       # tensor manipulation
pip install matplotlib seaborn        # importance map visualisation
```

```bash
# Clone the lm-evaluation-harness for final evaluation
git clone https://github.com/EleutherAI/lm-evaluation-harness.git
cd lm-evaluation-harness && pip install -e ".[math,ifeval]" && cd ..
```

---

## 2. Load Model and Hook Into Residual Stream

The logit lens works by intercepting the residual stream at each layer and
projecting it to vocabulary logits using the model's final LayerNorm + unembedding.

```python
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
DEVICE = "cuda"
DTYPE = torch.float16

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=DTYPE, device_map=DEVICE
)
model.eval()

# Cache the unembedding components once
final_ln = model.model.norm          # final LayerNorm
unembed   = model.lm_head            # W_U: [d_model, vocab_size]

def logit_lens(hidden_state: torch.Tensor) -> torch.Tensor:
    """
    Project an intermediate residual stream tensor to a log-probability
    distribution over the vocabulary.

    Args:
        hidden_state: [batch, seq_len, d_model]
    Returns:
        log_probs: [batch, seq_len, vocab_size]
    """
    normed = final_ln(hidden_state.float())
    logits = unembed(normed.to(DTYPE))
    return F.log_softmax(logits, dim=-1)
```

---

## 3. Row Attribution

For each layer and each row (hidden dimension) in an MLP or attention projection,
measure how much that row contributes to the logit lens output distribution.

### Strategy: Ablation-based KL divergence

For row `r` at layer `l`:
1. Run a forward pass, capture the residual stream at layer `l` → `h_full`
2. Zero out dimension `r` across the sequence → `h_ablated`
3. Compute `KL(logit_lens(h_full) || logit_lens(h_ablated))`
4. Importance score = mean KL over all token positions and batch samples

A high KL means that row is carrying information that meaningfully shifts
the predicted distribution — it is important. A near-zero KL means the
row can be dropped with little effect.

```python
import torch
from baukit import TraceDict
from datasets import load_dataset
from torch.nn.functional import kl_div
from tqdm import tqdm

NUM_CALIBRATION_SAMPLES = 128
SEQ_LEN = 512

def get_calibration_tokens(dataset_name: str, num_samples: int, seq_len: int):
    """Load and tokenize calibration data."""
    if dataset_name == "wiki":
        data = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        text = "\n".join(data["text"])
    elif dataset_name == "gsm8k":
        data = load_dataset("gsm8k", "main", split="train")
        text = "\n".join(data["question"])
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    tokens = tokenizer(text, return_tensors="pt", truncation=False)["input_ids"][0]
    # Chunk into fixed-length segments
    chunks = [tokens[i:i+seq_len] for i in range(0, len(tokens) - seq_len, seq_len)]
    return torch.stack(chunks[:num_samples]).to(DEVICE)   # [N, seq_len]


def compute_row_importance(
    model,
    calibration_tokens: torch.Tensor,    # [N, seq_len]
    batch_size: int = 4,
) -> dict:
    """
    Returns a dict: { layer_idx: importance_tensor [d_model] }
    where importance_tensor[r] = mean KL divergence when row r is ablated.
    """
    num_layers = model.config.num_hidden_layers
    d_model    = model.config.hidden_size

    # Accumulate importance scores
    importance = {l: torch.zeros(d_model, device="cpu") for l in range(num_layers)}
    counts     = {l: 0 for l in range(num_layers)}

    layer_names = [f"model.layers.{l}" for l in range(num_layers)]

    for batch_start in tqdm(range(0, len(calibration_tokens), batch_size)):
        batch = calibration_tokens[batch_start : batch_start + batch_size]  # [B, S]

        # --- Full forward pass: capture residual stream at every layer ---
        with torch.no_grad():
            with TraceDict(model, layer_names, retain_input=False, retain_output=True) as td:
                model(batch)

        # td[layer_name].output is a tuple; first element is the residual stream
        residuals = {
            l: td[f"model.layers.{l}"].output[0].detach()   # [B, S, D]
            for l in range(num_layers)
        }

        # --- Compute baseline log-probs at each layer ---
        base_logprobs = {
            l: logit_lens(residuals[l])   # [B, S, V]
            for l in range(num_layers)
        }

        # --- Ablate each dimension and measure KL ---
        for l in range(num_layers):
            h = residuals[l].clone()     # [B, S, D]
            base_lp = base_logprobs[l]   # [B, S, V]

            for r in range(d_model):
                h_abl = h.clone()
                h_abl[:, :, r] = 0.0    # zero out row r

                with torch.no_grad():
                    abl_lp = logit_lens(h_abl)   # [B, S, V]

                # KL(base || ablated): mean over batch and sequence
                # kl_div expects log-space input, natural-space target
                kl = kl_div(
                    abl_lp,
                    base_lp.exp(),
                    reduction="batchmean",
                    log_target=False,
                ).item()

                importance[l][r] += kl

            counts[l] += 1

    # Average over batches
    for l in range(num_layers):
        importance[l] /= counts[l]

    return importance
```

> **Performance note:** Ablating every dimension naively is O(D) forward passes per layer
> per batch. For Llama-3.1-8B, D=4096 and there are 32 layers — this is expensive.
> See Section 3a for a vectorised approximation that avoids the inner loop.

### 3a. Vectorised Attribution (Recommended)

Instead of D separate ablations, compute the gradient of KL w.r.t. each dimension
in one backward pass. This is a first-order approximation but is much faster and
empirically well-correlated with the ablation score.

```python
def compute_row_importance_grad(
    model,
    calibration_tokens: torch.Tensor,
    batch_size: int = 4,
) -> dict:
    """
    Gradient-based approximation of row importance.
    importance[l][r] ≈ ||∂KL/∂h[r]||_2  averaged over tokens and samples.
    """
    num_layers = model.config.num_hidden_layers
    d_model    = model.config.hidden_size
    layer_names = [f"model.layers.{l}" for l in range(num_layers)]

    importance = {l: torch.zeros(d_model, device="cpu") for l in range(num_layers)}

    for batch_start in tqdm(range(0, len(calibration_tokens), batch_size)):
        batch = calibration_tokens[batch_start : batch_start + batch_size]

        with TraceDict(model, layer_names, retain_input=False, retain_output=True) as td:
            _ = model(batch)

        for l in range(num_layers):
            h = td[f"model.layers.{l}"].output[0]   # [B, S, D]
            h_detached = h.detach().requires_grad_(True)

            lp = logit_lens(h_detached)              # [B, S, V]
            # Self-KL as a proxy: maximise entropy of output distribution
            loss = -(lp.exp() * lp).sum(dim=-1).mean()
            loss.backward()

            # Gradient magnitude per dimension, averaged over batch and seq
            grad_norm = h_detached.grad.abs().mean(dim=(0, 1)).cpu()  # [D]
            importance[l] += grad_norm

    for l in range(num_layers):
        importance[l] /= (len(calibration_tokens) // batch_size)

    return importance
```

---

## 4. Run Attribution for Both Domains

```python
import torch

wiki_tokens  = get_calibration_tokens("wiki",   NUM_CALIBRATION_SAMPLES, SEQ_LEN)
gsm8k_tokens = get_calibration_tokens("gsm8k",  NUM_CALIBRATION_SAMPLES, SEQ_LEN)

print("Computing importance for WIKI domain...")
importance_wiki  = compute_row_importance_grad(model, wiki_tokens)

print("Computing importance for GSM8K domain...")
importance_gsm8k = compute_row_importance_grad(model, gsm8k_tokens)

# Save
torch.save(importance_wiki,  "importance_wiki.pt")
torch.save(importance_gsm8k, "importance_gsm8k.pt")
```

---

## 5. Visualise the Importance Maps

Before pruning, inspect the maps to validate that the two domains genuinely
disagree on which rows matter.

```python
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

num_layers = model.config.num_hidden_layers
d_model    = model.config.hidden_size

wiki_matrix  = torch.stack([importance_wiki[l]  for l in range(num_layers)]).numpy()
gsm8k_matrix = torch.stack([importance_gsm8k[l] for l in range(num_layers)]).numpy()

# Difference map: positive = more important for gsm8k, negative = more important for wiki
diff_matrix = gsm8k_matrix - wiki_matrix

fig, axes = plt.subplots(1, 3, figsize=(20, 6))

for ax, mat, title in zip(
    axes,
    [wiki_matrix, gsm8k_matrix, diff_matrix],
    ["Wiki importance", "GSM8K importance", "GSM8K − Wiki (domain divergence)"]
):
    im = ax.imshow(mat, aspect="auto", interpolation="nearest",
                   cmap="RdBu_r" if "−" in title else "viridis")
    ax.set_xlabel("Hidden dimension (row index)")
    ax.set_ylabel("Layer")
    ax.set_title(title)
    plt.colorbar(im, ax=ax)

plt.tight_layout()
plt.savefig("importance_maps.png", dpi=150)
plt.show()
```

**What to look for:** If the difference map shows clear horizontal bands (layers where
the two domains strongly disagree), your hypothesis holds and domain-specific pruning
is well-motivated. If the map is mostly uniform, the two domains share the same important
rows and the method's advantage over PCA will be limited.

---

## 6. Domain-Specific Pruning

Given the importance maps, identify which rows to keep for each domain.
Keep the top `(1 - sparsity)` fraction of rows per layer, ranked by importance.

```python
SPARSITY = 0.25   # drop 25% of rows

def get_rows_to_keep(importance: dict, sparsity: float) -> dict:
    """
    Returns { layer_idx: LongTensor of row indices to keep }
    """
    rows_to_keep = {}
    for l, scores in importance.items():
        d = scores.shape[0]
        k = int(d * (1 - sparsity))
        top_k_indices = torch.topk(scores, k).indices.sort().values
        rows_to_keep[l] = top_k_indices
    return rows_to_keep

keep_wiki  = get_rows_to_keep(importance_wiki,  SPARSITY)
keep_gsm8k = get_rows_to_keep(importance_gsm8k, SPARSITY)
```

### 6a. Apply Pruning to Model Weights

For each transformer layer, zero out (or physically slice) the rows identified
for removal. Here we use **masking** (zeroing) rather than slicing to keep weight
shapes identical — this is required for the merge step in Section 7.

```python
import copy

def apply_row_mask(model, rows_to_keep: dict) -> torch.nn.Module:
    """
    Returns a new model where hidden dimensions not in rows_to_keep are zeroed out
    in the MLP and attention projection weights at each layer.

    Targeted weight matrices per layer:
      - MLP:       gate_proj, up_proj, down_proj
      - Attention: q_proj, k_proj, v_proj, o_proj
    """
    pruned_model = copy.deepcopy(model)

    for l, keep_idx in rows_to_keep.items():
        layer = pruned_model.model.layers[l]

        # Build a mask over the full hidden dimension
        d = model.config.hidden_size
        mask = torch.zeros(d, dtype=torch.bool)
        mask[keep_idx] = True
        drop_idx = (~mask).nonzero(as_tuple=True)[0]

        # Zero out dropped rows in output projections (rows = output dim)
        for proj in [layer.self_attn.o_proj, layer.mlp.down_proj]:
            proj.weight.data[drop_idx, :] = 0.0

        # Zero out dropped rows in input projections (rows = input dim slices)
        for proj in [
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
            layer.mlp.gate_proj,
            layer.mlp.up_proj,
        ]:
            proj.weight.data[:, drop_idx] = 0.0

    return pruned_model


print("Pruning model for WIKI domain...")
model_wiki  = apply_row_mask(model, keep_wiki)

print("Pruning model for GSM8K domain...")
model_gsm8k = apply_row_mask(model, keep_gsm8k)

model_wiki.save_pretrained("./pruned_wiki")
model_gsm8k.save_pretrained("./pruned_gsm8k")
tokenizer.save_pretrained("./pruned_wiki")
tokenizer.save_pretrained("./pruned_gsm8k")
```

---

## 7. Model Merging

With both pruned models keeping the same weight shapes, merge them using
**task vector arithmetic** (Ilharco et al., 2023): compute the delta from
the original model for each, then sum the deltas back onto the base.

```python
def merge_task_vectors(
    base_model,
    model_a,
    model_b,
    alpha: float = 0.5,
    beta:  float = 0.5,
) -> torch.nn.Module:
    """
    merged = base + alpha * (A - base) + beta * (B - base)
           = (1 - alpha - beta) * base + alpha * A + beta * B

    With alpha=beta=0.5: equal weighting of both domain models.
    Tune alpha and beta on a held-out validation set.
    """
    merged = copy.deepcopy(base_model)

    base_sd  = base_model.state_dict()
    a_sd     = model_a.state_dict()
    b_sd     = model_b.state_dict()
    merged_sd = merged.state_dict()

    for key in base_sd:
        if base_sd[key].dtype.is_floating_point:
            delta_a = a_sd[key].float() - base_sd[key].float()
            delta_b = b_sd[key].float() - base_sd[key].float()
            merged_sd[key] = (
                base_sd[key].float() + alpha * delta_a + beta * delta_b
            ).to(base_sd[key].dtype)

    merged.load_state_dict(merged_sd)
    return merged


merged_model = merge_task_vectors(model, model_wiki, model_gsm8k, alpha=0.5, beta=0.5)
merged_model.save_pretrained("./merged_model")
tokenizer.save_pretrained("./merged_model")
print("Merged model saved.")
```

### 7a. Tuning Alpha and Beta

Run a lightweight sweep on small held-out splits before full evaluation:

```python
from itertools import product

# Quick perplexity-based sweep
wiki_val  = get_calibration_tokens("wiki",  32, SEQ_LEN)
gsm8k_val = get_calibration_tokens("gsm8k", 32, SEQ_LEN)

results = []
for alpha, beta in product([0.3, 0.4, 0.5, 0.6, 0.7], repeat=2):
    if alpha + beta > 1.0:
        continue
    m = merge_task_vectors(model, model_wiki, model_gsm8k, alpha, beta)
    with torch.no_grad():
        loss_wiki  = m(wiki_val,  labels=wiki_val).loss.item()
        loss_gsm8k = m(gsm8k_val, labels=gsm8k_val).loss.item()
    results.append((alpha, beta, loss_wiki, loss_gsm8k))
    print(f"alpha={alpha} beta={beta} | wiki_ppl={loss_wiki:.3f} gsm8k_ppl={loss_gsm8k:.3f}")

# Pick alpha/beta with best harmonic mean of perplexities
```

---

## 8. Evaluation

Evaluate all four models on the full task suite using lm-evaluation-harness.

```bash
TASKS="hellaswag,arc_easy,winogrande,piqa,mmlu_abstract_algebra,mmlu_business_ethics,arc_challenge,mmlu_college_mathematics,mmlu_conceptual_physics,mmlu_formal_logic,mmlu_machine_learning,ifeval,gsm8k"

for MODEL_PATH in \
    "meta-llama/Llama-3.1-8B-Instruct" \
    "./pruned_wiki" \
    "./pruned_gsm8k" \
    "./merged_model"
do
    OUTNAME=$(basename $MODEL_PATH)
    lm_eval \
        --model hf \
        --model_args pretrained=${MODEL_PATH},dtype=float16 \
        --tasks ${TASKS} \
        --device cuda:0 \
        --batch_size 8 \
        --output_path ./results/${OUTNAME} \
        --log_samples
done
```

---

## 9. Results Aggregation

```python
import json, os, pandas as pd

MODELS = {
    "Original":     "./results/Llama-3.1-8B-Instruct",
    "Pruned-wiki":  "./results/pruned_wiki",
    "Pruned-gsm8k": "./results/pruned_gsm8k",
    "Merged":       "./results/merged_model",
}

TASK_METRIC_MAP = {
    "hellaswag":                 "acc_norm,none",
    "arc_easy":                  "acc_norm,none",
    "winogrande":                "acc,none",
    "piqa":                      "acc_norm,none",
    "mmlu_abstract_algebra":     "acc,none",
    "mmlu_business_ethics":      "acc,none",
    "arc_challenge":             "acc_norm,none",
    "mmlu_college_mathematics":  "acc,none",
    "mmlu_conceptual_physics":   "acc,none",
    "mmlu_formal_logic":         "acc,none",
    "mmlu_machine_learning":     "acc,none",
    "ifeval":                    "prompt_level_strict_acc,none",
    "gsm8k":                     "exact_match,none",
}

rows = {}
for model_name, result_dir in MODELS.items():
    files = sorted([f for f in os.listdir(result_dir) if f.endswith(".json")])
    with open(os.path.join(result_dir, files[-1])) as f:
        data = json.load(f)
    for task, metric in TASK_METRIC_MAP.items():
        val = data["results"].get(task, {}).get(metric, None)
        rows.setdefault(task, {})[model_name] = round(val, 4) if val else "N/A"

df = pd.DataFrame(rows).T
df.index.name = "Task"
print(df.to_markdown())
df.to_csv("./results/comparison_table.csv")
```

---

## 10. Directory Structure

```
project/
├── lm-evaluation-harness/
├── importance_wiki.pt           # Row importance scores, wiki domain
├── importance_gsm8k.pt          # Row importance scores, gsm8k domain
├── importance_maps.png          # Visualisation of both maps + diff
├── pruned_wiki/                 # Domain-pruned model (wiki rows kept)
├── pruned_gsm8k/                # Domain-pruned model (gsm8k rows kept)
├── merged_model/                # Final merged compressed model
└── results/
    ├── Llama-3.1-8B-Instruct/
    ├── pruned_wiki/
    ├── pruned_gsm8k/
    ├── merged_model/
    └── comparison_table.csv
```

---

## 11. Gotchas

| Issue | Fix |
|-------|-----|
| Attribution loop too slow | Use gradient-based method (Section 3a) rather than per-row ablation |
| `TraceDict` output tuple shape varies by layer | Print `td[name].output` type and index accordingly; Llama layers return `(hidden, cache)` |
| Merged model worse than either pruned model | Try `alpha + beta = 1.0` constraint, or TIES-merging to resolve sign conflicts in task vectors |
| GSM8K `exact_match = 0.0` after pruning | Model likely lost chain-of-thought formatting; test with `flexible-extract` flag in lm_eval |
| Importance maps look identical for both domains | Try a more domain-divergent pair (e.g. code vs. general text) or increase calibration samples |
