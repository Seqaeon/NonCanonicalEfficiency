Here's how to train it. The core idea is simple: for each layer, train a small linear map that minimizes the KL divergence between the lens's prediction and the final model's prediction.

---

## The Training Objective

For each layer `i`, you want:

```
KL( tuned_lens(h_i) || model_final_output ) → 0
```

Where `tuned_lens(h_i) = unembed(final_ln(A_i @ h_i + b_i))` and `model_final_output` is the ground truth distribution from the full forward pass.

---

## Full Implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME  = "meta-llama/Llama-2-7b-hf"   # swap for your model
DTYPE       = torch.bfloat16
DEVICE      = "cuda"
N_LAYERS    = 32       # number of transformer layers
HIDDEN_DIM  = 4096     # hidden state dimension
BATCH_SIZE  = 4
SEQ_LEN     = 128
N_STEPS     = 2000     # training steps
LR          = 1e-3

# ── Load model (frozen) ───────────────────────────────────────────────────────
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=DTYPE)
model = model.to(DEVICE).eval()
for p in model.parameters():
    p.requires_grad_(False)   # freeze everything — we only train translators

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
final_ln  = model.model.norm
unembed   = model.lm_head

# ── Translators: one per layer ────────────────────────────────────────────────
# Each translator is a single affine map: h -> A @ h + b
# Initialized to identity so it starts as plain logit lens
class Translator(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.linear = nn.Linear(d_model, d_model, bias=True)
        # init to identity + zero bias so training starts from logit lens
        nn.init.eye_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, h):
        return self.linear(h)

translators = nn.ModuleList([
    Translator(HIDDEN_DIM).to(DEVICE) 
    for _ in range(N_LAYERS)
])

# ── Tuned lens forward ────────────────────────────────────────────────────────
def tuned_lens(hidden_state, layer_idx):
    h = hidden_state.float()
    h = translators[layer_idx](h)          # learned affine correction
    normed = final_ln(h.to(DTYPE)).float()
    logits = unembed(normed.to(DTYPE)).float()
    return F.log_softmax(logits, dim=-1)

# ── Collect hidden states via hooks ───────────────────────────────────────────
hidden_states = {}

def make_hook(layer_idx):
    def hook(module, input, output):
        # output is (hidden_state, ...) for transformer layers
        hs = output[0] if isinstance(output, tuple) else output
        hidden_states[layer_idx] = hs.detach()
    return hook

hooks = []
for i, layer in enumerate(model.model.layers):
    h = layer.register_forward_hook(make_hook(i))
    hooks.append(h)

# ── Dataset ───────────────────────────────────────────────────────────────────
dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
texts   = [x["text"] for x in dataset if len(x["text"]) > 50]

def get_batch():
    import random
    batch_texts = random.sample(texts, BATCH_SIZE)
    tokens = tokenizer(
        batch_texts,
        return_tensors="pt",
        truncation=True,
        max_length=SEQ_LEN,
        padding="max_length"
    ).input_ids.to(DEVICE)
    return tokens

# ── Training loop ─────────────────────────────────────────────────────────────
optimizer = Adam(translators.parameters(), lr=LR)

for step in range(N_STEPS):
    tokens = get_batch()

    # full forward pass — gets us final logits + triggers all hooks
    with torch.no_grad():
        outputs = model(tokens, output_hidden_states=False)
        # target distribution: what the full model predicts
        target_log_probs = F.log_softmax(outputs.logits.float(), dim=-1)
        target_probs     = target_log_probs.exp()   # for KL loss

    # train each translator independently
    total_loss = 0.0
    optimizer.zero_grad()

    for layer_idx in range(N_LAYERS):
        h = hidden_states[layer_idx]          # (B, T, D), detached, no grad
        h = h.requires_grad_(False)

        # run through trainable translator
        lens_log_probs = tuned_lens(h, layer_idx)  # (B, T, V)

        # KL divergence: KL(target || lens)
        # = sum( target * (log_target - log_lens) )
        loss = F.kl_div(
            lens_log_probs,          # log Q  (lens prediction)
            target_probs,            # P      (model's full prediction)
            reduction="batchmean",
            log_target=False
        )
        total_loss += loss

    total_loss.backward()
    optimizer.step()

    if step % 100 == 0:
        print(f"Step {step:4d} | Loss {total_loss.item():.4f}")

# ── Cleanup hooks ─────────────────────────────────────────────────────────────
for h in hooks:
    h.remove()

# ── Save translators ──────────────────────────────────────────────────────────
torch.save(translators.state_dict(), "tuned_lens_translators.pt")
print("Saved translators.")
```

---

## Key Design Decisions Explained

**Identity initialization** — starting the translator as identity (`eye_` weight, zero bias) means at step 0 it's identical to your plain logit lens. Training nudges it away from identity only as much as needed.

**KL divergence direction matters** — you want `KL(model || lens)`, meaning the model's distribution is the *target* (P) and the lens is the *approximation* (Q). PyTorch's `F.kl_div` expects `log_input` (Q) and `target` (P), which is why `lens_log_probs` goes first.

**Frozen model** — the model's weights never change. Only the 32 small translators (each `4096×4096` + bias) are trained. For a 7B model that's ~500M extra params — significant but manageable, and you only need them at interpretability/pruning time, not inference.

**Per-layer independent loss** — each translator's gradient only flows through that layer's term in the loss, which is correct since translators don't interact.

---

## After Training: Using It for Pruning

Once trained, you can use the tuned lens as a semantically meaningful importance metric — exactly the gap you identified earlier:

```python
# importance score for a neuron: how much does removing it 
# shift the predicted distribution at this layer?
def neuron_importance_via_tuned_lens(h_with, h_without, layer_idx):
    pred_with    = tuned_lens(h_with,    layer_idx).exp()
    pred_without = tuned_lens(h_without, layer_idx).exp()
    # Jensen-Shannon divergence as importance score
    m = 0.5 * (pred_with + pred_without)
    js = 0.5 * (F.kl_div(m.log(), pred_with,    reduction="batchmean") +
                F.kl_div(m.log(), pred_without,  reduction="batchmean"))
    return js.item()
```

This is what none of Wanda, FLAP, or NIRVANA do — and it's the direction your earlier intuition was pointing at.
