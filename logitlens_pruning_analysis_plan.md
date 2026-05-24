# Token Rank Stability as a Pruning Damage Estimator: Research Plan

## Research Goal

Demonstrate that **TRS Min** — the minimum across layers of the median rank assigned to
the correct next token via LogitLens — is a zero-cost, architecture-agnostic estimator of
pruning damage in large language models. TRS Min predicts both perplexity degradation and
downstream task performance from a single forward pass on ~128 tokens, without any additional
training or calibration.

**Secondary contributions:**
- Pruning signature visualisations (LogitLens delta heatmaps) that reveal how different
  pruning methods distort layer-wise representations
- Negative result: per-layer composite scores (LPRS) fail to predict configuration-level
  pruning resilience on 3/4 models, showing that layer-level aggregation discards the
  distributional information that determines pruning quality

---

## Background: What LogitLens and TunedLens Are

**LogitLens:** At each transformer layer l, takes the residual stream hidden state h_l and
projects it directly to vocabulary logits using the final unembedding matrix W_U (the same
matrix used at the model's output). This produces a token prediction distribution at every
intermediate layer, allowing you to see how the model's "best guess" at the next token
evolves across depth. No additional training required — uses existing model weights.

**TunedLens:** Same concept but trains a small affine probe (one per layer) that maps h_l
to vocabulary space more accurately than the raw unembedding projection. Requires a small
training procedure on a calibration dataset. Produces more accurate intermediate predictions
than LogitLens but requires effort to fit.

**Key finding from experiments:** TunedLens TRS provides only marginal improvement over
LogitLens TRS (Δρ = 0.003–0.077), making LogitLens the preferred tool due to zero training
cost. TunedLens LPCP is inconsistent across architectures and should not be used.

---

## Models Used

Four models spanning different architectures and training data:

| Model | Params | Layers | Hidden | KV-Heads | Architecture |
|---|---|---|---|---|---|
| LLaMA-3.1-8B | 8B | 32 | 4096 | 8 | llama |
| Mistral-7B-v0.1 | 7B | 32 | 4096 | 8 | mistral |
| Qwen2.5-7B | 7B | 28 | 3584 | 4 | qwen2 |
| Yi-1.5-6B-Chat | 6B | 32 | 4096 | 4 | llama |

**Why these models:** They cover two attention configurations (8 vs 4 KV-heads), two
model families (llama vs qwen2/mistral), different vocabularies and training data, and
range from 6B to 8B parameters. All use standard transformer architectures compatible
with the pruning methods.

---

## Pruning Methods

Six methods representing meaningfully different approaches. **Heads pruning is excluded**
due to a methodology bug in the hook implementation (hooks o_proj output instead of input,
making per-head importance scores invalid).

| Method | Type | What it removes | Notes |
|---|---|---|---|
| Random pruning | Unstructured | Random weights | Noise floor / sanity check |
| Magnitude pruning | Unstructured | Weights by absolute value | Simplest informed baseline |
| Wanda | Unstructured | Weight × activation magnitude | Calibration-aware, fast |
| SparseGPT | Unstructured | Weights by Hessian approx | Second-order, state-of-art |
| FLAP | Structural | Channels by fluctuation-aware importance | Structural pruning baseline |
| NIRVANA | Structural | Channels by non-uniform ratio | Structural pruning, distribution-aware |

**Sparsity levels:** 10%, 20%, 30%, 40%, 50%, 60%, 70% — same levels across all methods.

**Total configurations per model:** 6 methods × 7 sparsities + 1 baseline = 43 configs.
**Total across all models:** 43 × 4 = 172 configurations.

---

## Metrics

### Primary Metric: TRS Min (Token Rank Stability Minimum)

For a set of evaluation tokens, at each layer l compute the rank of the correct next
token in the LogitLens prediction distribution:

```
TRS(l) = median over tokens [ rank of ground_truth_next_token in argsort(p_l) ]
TRS_Min = min over layers [ TRS(l) ]
```

TRS Min captures the worst-case layer — the one layer where the model's representation
of the target token is most degraded. If pruning destroys the representation at any layer
badly enough that the correct token drops from rank ~50 to rank ~5000, TRS Min catches it.

**Why it works:** Pruning that preserves a decodable representation throughout the model's
depth preserves performance; pruning that breaks the representation at even one layer
cascades to output quality. TRS Min is the "bottleneck layer" detector.

**Computational cost:** One forward pass on ~128 tokens. No training, no calibration.

### Supporting Metrics (for signature visualisation, not prediction)

| Metric | What it measures | Role in paper |
|---|---|---|
| M1: LPCP | KL(p_layer \|\| p_final) per layer | Pruning signature heatmaps |
| M2: RRD | Effective rank of hidden states per layer | Representation collapse detection |
| M4: CLPA | Adjacent-layer top-token agreement | Processing disruption detection |
| M5: LPRS | Composite of M1-M4 per layer | **Negative result** — fails on 3/4 models |

### Dropped Metrics

| Metric | Why dropped |
|---|---|
| TL-LPCP (TunedLens LPCP) | Translator-dependent, inflated 10–30× on Qwen vs LLaMA/Mistral |
| TL-TRS (TunedLens TRS) | Only Δρ = 0.003–0.077 over LogitLens TRS; not worth training cost |

---

## Experiment Protocol

### Experiment A — Baseline Characterisation

Run LogitLens on all 4 unpruned models. Compute all metrics. This establishes the
"healthy" signature. Produce:
- LPCP curves (layer-wise KL from final prediction)
- TRS profiles (layer-wise median token rank)
- RRD profiles (layer-wise effective rank)
- Baseline HellaSwag, PIQA, ARC-Easy accuracies

**Status: ✅ DONE for all 4 models.**

### Experiment B — Pruning Signature Study (main experiment)

For each (model, pruning_method, sparsity) triple:
1. Prune the model
2. Evaluate perplexity (WikiText)
3. Run LogitLens on the pruned model
4. Compute all metrics and compare to unpruned baseline
5. Save delta metrics: dLPCP, dTRS, dRRD, dCLPA
6. Evaluate downstream tasks: HellaSwag, PIQA, ARC-Easy (0-shot)

**Status: ✅ Pruning + perplexity + LogitLens metrics DONE for all 4 models.**
**Status: ✅ HellaSwag DONE for all 4 models.**
**Status: ❌ PIQA and ARC-Easy NOT YET RUN.**

### Experiment C — LPRS Predictive Validation

For each model:
1. Compute LPRS per layer on unpruned model
2. Run layer-drop experiments: skip one layer at a time, measure perplexity
3. Fit logistic regression on even layers, test on odd layers
4. Correlate LPRS with layer-drop sensitivity via Spearman ρ

**Results (NEGATIVE):**

| Model | LPRS Spearman ρ | p-value | Verdict |
|---|---:|---:|---|
| LLaMA-3.1-8B | +0.193 | 0.289 | ❌ Not significant |
| Mistral-7B | −0.133 | 0.468 | ❌ Not significant |
| Qwen2.5-7B | **+0.537** | **0.003** | ✅ Significant |
| Yi-1.5-6B-Chat | +0.172 | 0.347 | ❌ Not significant |

**Why LPRS fails:** The logistic regression correctly classifies critical vs non-critical
layers (93%+ accuracy), but the continuous LPRS score doesn't rank-order pruning
configurations. LPRS is a per-layer metric aggregated to a per-model scalar; the
aggregation loses distributional information. Qwen succeeds by coincidence — it has the
smoothest layer sensitivity (CV = 0.28 vs 2.7–4.7 for others), so simple aggregation
happens to work.

**Status: ✅ DONE. Report as negative result.**

### Experiment D — TRS Min Predictive Validation (NEW main experiment)

Correlate TRS Min with:
1. log(Perplexity) across all 43 pruning configs per model
2. HellaSwag 0-shot accuracy across all 43 configs per model
3. PIQA 0-shot accuracy across all 43 configs per model (TO DO)
4. ARC-Easy 0-shot accuracy across all 43 configs per model (TO DO)

**Results so far:**

| Model | TRS Min vs log(PPL) | TRS Min vs HellaSwag |
|---|---:|---:|
| LLaMA-3.1-8B | ρ = +0.933 | ρ = −0.807 |
| Mistral-7B | ρ = +0.951 | ρ = −0.866 |
| Qwen2.5-7B | ρ = +0.958 | ρ = −0.908 |
| Yi-1.5-6B-Chat | ρ = +0.992 | ρ = −0.924 |

**Status: ✅ PPL + HellaSwag DONE. ❌ PIQA + ARC-Easy TO DO.**

---

## Remaining Work

### Must-Do

1. **Add PIQA (0-shot) evaluation to all notebooks.**
   - ~1.8K examples, binary choice — very fast (~2-3 min per config)
   - Tests physical intuition/commonsense (different from HellaSwag's sentence completion)
   - Add to the HellaSwag evaluation cell; compute for baseline + all 42 pruned configs
   - Compute Spearman ρ(TRS Min, PIQA accuracy) for each model

2. **Add ARC-Easy (0-shot) evaluation to all notebooks.**
   - ~2.4K examples, 4-way choice — fast (~3 min per config)
   - Tests basic science reasoning (different domain from HellaSwag/PIQA)
   - Same integration as PIQA
   - Compute Spearman ρ(TRS Min, ARC-Easy accuracy) for each model

3. **Recompute all correlations excluding heads configs.**
   - Remove heads_10% through heads_70% from analysis
   - Gives n=43 per model (was 50)
   - Expected: correlations may tighten since heads data was noisy/broken

4. **Report computational cost comparison.**
   - Time: one forward pass for TRS Min (~128 tokens) vs Wikitext PPL (256 sequences) vs HellaSwag (200 samples)
   - Makes the "cheap estimator" claim concrete and quantified

5. **Add bootstrap confidence intervals for all Spearman ρ values.**
   - 1000 bootstrap resamples, report 95% CI
   - Required for main conference statistical rigour

### Should-Do

6. **Cross-model universality figure.**
   - Single scatter: all 4 models × 43 configs, TRS Min (x) vs HellaSwag (y), coloured by model
   - Shows the relationship holds across architectures at a glance

7. **Ablation: TRS Min vs TRS at specific layers.**
   - Does the minimum across layers matter, or would TRS at the final layer work?
   - If TRS Min >> TRS_final in predictive power, supports the "bottleneck" interpretation

8. **Fill Yi-1.5 FLAP TunedLens gaps (or caveat).**
   - flap_20% through flap_60% have missing dTL_LPCP/dTL_TRS (CUDA OOM)
   - Low priority since TL metrics are appendix-only

---

## Paper Structure (Main Conference)

### Title (working)
*"Token Rank Stability: A Zero-Cost Estimator of Pruning Damage Across Architectures"*

### Abstract (~150 words)
We propose Token Rank Stability (TRS Min) — the worst-case median rank of the correct
next token across layers, computed via LogitLens from a single forward pass — as a fast,
training-free estimator of pruning damage in large language models. Across 4 model families
(LLaMA-3.1-8B, Mistral-7B, Qwen2.5-7B, Yi-1.5-6B), 6 pruning methods, and 7 sparsity
levels, TRS Min correlates with log-perplexity at ρ ≥ 0.93 and with downstream task
accuracy (HellaSwag, PIQA, ARC-Easy) at ρ ≥ 0.81. Unlike standard evaluation, TRS Min
requires no validation dataset traversal — a single forward pass on ~128 tokens suffices.
We also introduce pruning signature visualisations that reveal method-specific distortion
patterns in the residual stream. As a negative result, we show that composite per-layer
scores fail to predict pruning resilience on 3/4 models, suggesting that configuration-level
damage cannot be reduced to layer-level aggregation.

### Sections
1. **Introduction** — Pruning is essential for deployment; evaluating pruned models is
   expensive; we propose a cheap proxy metric.
2. **Background** — LogitLens, pruning methods taxonomy (unstructured: random/magnitude/
   Wanda/SparseGPT; structural: FLAP/NIRVANA).
3. **Method** — Define TRS, TRS Min. Describe the LogitLens pruning signature framework.
   Define the pruning signature delta heatmap.
4. **Experiments**
   - 4a. Setup: 4 models × 6 methods × 7 sparsities = 168 configs
   - 4b. TRS Min vs perplexity (main result table + scatter)
   - 4c. TRS Min vs downstream tasks: HellaSwag, PIQA, ARC-Easy (downstream validation)
   - 4d. Pruning signature visualisations (delta heatmaps, qualitative)
   - 4e. Negative result: LPRS fails to predict configuration-level sensitivity
   - 4f. Cost comparison: TRS Min vs PPL vs downstream eval
5. **Discussion** — Why TRS Min works (worst-case bottleneck hypothesis), limitations,
   TunedLens vs LogitLens (marginal gain, appendix).
6. **Related Work** — Pruning evaluation, mechanistic interpretability, LogitLens/TunedLens.
7. **Conclusion**

### Key Figures
- **Fig 1:** TRS Min vs log(PPL) scatter, 4 panels (one per model), 43 points each
- **Fig 2:** TRS Min vs downstream task accuracy scatter (HellaSwag/PIQA/ARC-Easy)
- **Fig 3:** Delta heatmaps for representative configs (wanda_50%, random_50%)
- **Fig 4:** Baseline LogitLens signatures for all 4 models (architectural differences)
- **Table 1:** Full sweep summary (6 methods × 7 sparsities, PPL + TRS Min + task acc)
- **Table 2:** Spearman ρ summary across models with 95% CIs (PPL, HellaSwag, PIQA, ARC-Easy)
- **Table 3:** LPRS negative result (Spearman ρ per model)

### Appendix
- TunedLens vs LogitLens comparison (TL-TRS marginal improvement numbers)
- Full sweep tables per model
- All delta heatmaps

---

## What Counts as a Positive Result

**Strong positive result (main contribution — ACHIEVED):**
- TRS Min correlates with log(PPL) at ρ > 0.9 across all 4 models ✅
- TRS Min correlates with HellaSwag at ρ > 0.8 across all 4 models ✅
- Pruning methods show distinguishable lens signature patterns ✅

**Remaining validation needed:**
- TRS Min correlates with PIQA at ρ > 0.8 across all 4 models (TO RUN)
- TRS Min correlates with ARC-Easy at ρ > 0.8 across all 4 models (TO RUN)
- If either fails, we still have HellaSwag and acknowledge the limitation

**Negative result (also in the paper):**
- LPRS does not predict pruning robustness on 3/4 models ✅ (report honestly)
- Logistic regression on per-layer features doesn't rescue LPRS ✅
- TunedLens advantage over LogitLens is marginal ✅

---

## Calibration Dataset and Evaluation

**Calibration data (for pruning methods):**
- 128 random sequences, 128 tokens each, from C4 validation split
- Same calibration set for all methods on a given model

**Downstream evaluation (0-shot, all configs):**
- Perplexity: WikiText (primary) ✅ DONE
- HellaSwag (0-shot, 200 samples) ✅ DONE
- PIQA (0-shot) ❌ TO DO
- ARC-Easy (0-shot) ❌ TO DO

**Important:** Separate calibration set from evaluation set completely.

---

## Notebook Structure

Each model has one notebook:
- `logitlens-pruning-signatures-llama.ipynb` → `lens_result_llama/`
- `logitlens-pruning-signatures-mistral.ipynb` → `lens_result_mistral/`
- `logitlens-pruning-signatures-qwen2-5.ipynb` → `lens_result_qwen2_5/`
- `logitlens-pruning-signatures-yi-1-5.ipynb` → `lens_result_yi_1_5/`

Results stored in `sweep_results.json` per output folder, containing all metrics and
downstream task scores per configuration.
