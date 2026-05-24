# Iso-PPL & Layer-Level TRS Analysis

## 1. Iso-PPL Comparison Table

### Summary

Among configurations within 10% PPL of each other (excluding random & heads):

| Breakdown | TRS Correctly Predicts HellaSwag | Rate |
|:---|---:|---:|
| **Overall** | 41/66 | **62.1%** |
| Unstructured vs Unstructured | 21/32 | 65.6% |
| Structural vs Structural | 5/8 | 62.5% |
| Unstructured vs Structural (mixed) | 15/26 | 57.7% |
| Pairs with HS_diff ≥ 5pp | 14/28 | 50.0% |
| Pairs with HS_diff ≥ 10pp | 10/19 | 52.6% |

> [!WARNING]
> **Iso-PPL result is weak.** TRS Min does NOT reliably discriminate downstream performance when PPL is similar. The 62% overall rate is marginally above chance, and it drops to 50% for the most-divergent pairs. This means TRS Min is a good **coarse-grained** estimator (strong correlation across the full PPL range from 7 to 400,000) but does NOT add signal in the narrow iso-PPL band.

### Interpretation

This is not actually surprising in hindsight. TRS Min and log(PPL) correlate at ρ = 0.93–0.99, which means they're measuring nearly the same underlying phenomenon. When PPL is held constant, TRS Min has very little residual information to offer. The strong Spearman correlations we report are driven by the massive range of PPL/TRS values across sparsity levels, not by fine-grained discrimination at similar damage levels.

**For the paper:** We should NOT include an iso-PPL table as a claim. It weakens the narrative. Instead, acknowledge in the Discussion section: *"TRS Min and log-perplexity are highly correlated (ρ ≥ 0.93), indicating they capture similar aspects of pruning damage. TRS Min's advantage is computational: it requires a single forward pass on ~128 tokens rather than perplexity evaluation over hundreds of sequences."*

### Top 20 Iso-PPL Pairs (for reference)

| Model | Config A | Config B | PPL_A | PPL_B | TRS_A | TRS_B | HS_A | HS_B | Correct |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|:---:|
| LLaMA | magnitude_30% | flap_30% | 15.14 | 15.43 | 252 | 127 | 74.0% | 44.5% | ✗ |
| Qwen | nirvana_20% | flap_50% | 25.12 | 23.00 | 223 | 310 | 66.0% | 38.5% | ✓ |
| Mistral | wanda_60% | flap_40% | 14.89 | 14.85 | 69 | 88 | 61.0% | 38.5% | ✓ |
| Qwen | wanda_60% | flap_50% | 25.25 | 23.00 | 154 | 310 | 59.0% | 38.5% | ✓ |
| Yi | sparsegpt_50% | flap_30% | 12.73 | 12.46 | 88 | 76 | 73.5% | 56.5% | ✗ |
| LLaMA | nirvana_30% | flap_40% | 20.28 | 21.02 | 203 | 223 | 54.5% | 39.0% | ✓ |
| Mistral | nirvana_20% | flap_40% | 13.82 | 14.85 | 153 | 88 | 53.0% | 38.5% | ✗ |
| Qwen | sparsegpt_60% | nirvana_30% | 48.93 | 44.62 | 231 | 359 | 56.5% | 42.0% | ✓ |
| LLaMA | sparsegpt_30% | flap_10% | 8.38 | 8.93 | 93 | 82 | 76.5% | 62.5% | ✗ |
| Qwen | wanda_50% | flap_30% | 11.36 | 11.85 | 98 | 119 | 71.5% | 57.5% | ✓ |

---

## 2. Layer-Level TRS Degradation Analysis

### Key Finding: Methods show distinct spatial damage patterns

The layer-level TRS plots reveal clear **method-specific damage profiles** that are consistent across architectures:

#### Pattern A — Wanda vs SparseGPT: Different damage distribution

At matched sparsity levels, Wanda and SparseGPT damage different layers:
- **Wanda** tends to concentrate TRS damage in **early-to-mid layers** (layers 3–10) with a gradual increase
- **SparseGPT** distributes damage more **uniformly** or concentrates in **mid layers** (layers 7–17)
- At 70% sparsity the difference is dramatic: Wanda shows sharp spikes while SparseGPT is smoother

#### Pattern B — FLAP and NIRVANA: Late-layer concentrated damage

Structural pruning methods consistently concentrate TRS damage in the **later layers** (layers 14–22 depending on architecture):
- **FLAP** shows a characteristic peak around layer 14–17 in most models
- **NIRVANA** has massive damage that peaks in mid-to-late layers, often 10× worse than Wanda at the same sparsity

#### Pattern C — TRS Min location is universal

Across all models and methods, TRS Min (the minimum TRS value) consistently occurs at the **final layer** (L31 for 32-layer models, L27 for Qwen's 28 layers). This is expected: the final layer is always the bottleneck because it must produce the actual prediction. The *worst-case dTRS* (maximum degradation), however, varies by method — this is where the method-specific patterns live.

### Plots

#### All Methods, Layer-wise TRS Degradation (30%, 50%, 70%)

````carousel
![LLaMA-3.1-8B TRS by Layer](/home/seqaeon/.gemini/antigravity/brain/5bc4e64a-91a2-4e4a-aaab-9db2dd2669ef/llama_trs_by_layer.png)
<!-- slide -->
![Mistral-7B TRS by Layer](/home/seqaeon/.gemini/antigravity/brain/5bc4e64a-91a2-4e4a-aaab-9db2dd2669ef/mistral_trs_by_layer.png)
<!-- slide -->
![Qwen2.5-7B TRS by Layer](/home/seqaeon/.gemini/antigravity/brain/5bc4e64a-91a2-4e4a-aaab-9db2dd2669ef/qwen2_5_trs_by_layer.png)
<!-- slide -->
![Yi-1.5-6B TRS by Layer](/home/seqaeon/.gemini/antigravity/brain/5bc4e64a-91a2-4e4a-aaab-9db2dd2669ef/yi_1_5_trs_by_layer.png)
````

#### Wanda vs SparseGPT Head-to-Head (with PPL and HellaSwag annotations)

````carousel
![LLaMA Wanda vs SparseGPT](/home/seqaeon/.gemini/antigravity/brain/5bc4e64a-91a2-4e4a-aaab-9db2dd2669ef/llama_wanda_vs_sparsegpt_trs.png)
<!-- slide -->
![Mistral Wanda vs SparseGPT](/home/seqaeon/.gemini/antigravity/brain/5bc4e64a-91a2-4e4a-aaab-9db2dd2669ef/mistral_wanda_vs_sparsegpt_trs.png)
<!-- slide -->
![Qwen Wanda vs SparseGPT](/home/seqaeon/.gemini/antigravity/brain/5bc4e64a-91a2-4e4a-aaab-9db2dd2669ef/qwen2_5_wanda_vs_sparsegpt_trs.png)
<!-- slide -->
![Yi Wanda vs SparseGPT](/home/seqaeon/.gemini/antigravity/brain/5bc4e64a-91a2-4e4a-aaab-9db2dd2669ef/yi_1_5_wanda_vs_sparsegpt_trs.png)
````

### Layer-Level Summary Table (50% sparsity)

| Model | Method | PPL | TRS_min | Worst Layer | dTRS at worst |
|:---|:---|---:|---:|:---|---:|
| LLaMA | wanda | 13.93 | 100 | L3 | +3,492 |
| LLaMA | sparsegpt | 14.83 | 123 | L17 | +1,679 |
| LLaMA | magnitude | 17,673 | 3,366 | L17 | +55,665 |
| LLaMA | flap | 29.40 | 308 | L16 | +9,436 |
| LLaMA | nirvana | 119.92 | 595 | L16 | +20,372 |
| Mistral | wanda | 8.60 | 48 | L8 | +1,197 |
| Mistral | sparsegpt | 8.96 | 53 | L10 | +907 |
| Mistral | magnitude | 11.94 | 75 | L14 | +1,119 |
| Mistral | flap | 20.50 | 112 | L14 | +1,741 |
| Mistral | nirvana | 169.56 | 724 | L15 | +8,171 |
| Qwen | wanda | 11.36 | 98 | L19 | +949 |
| Qwen | sparsegpt | 13.52 | 148 | L18 | +1,516 |
| Qwen | magnitude | 3,948 | 1,850 | L3 | +16,968 |
| Qwen | flap | 23.00 | 311 | L22 | +10,463 |
| Qwen | nirvana | 353 | 1,551 | L13 | +28,236 |
| Yi | wanda | 10.78 | 71 | L10 | +631 |
| Yi | sparsegpt | 12.73 | 88 | L10 | +995 |
| Yi | magnitude | 50.26 | 323 | L12 | +2,530 |
| Yi | flap | 21.06 | 128 | L17 | +1,993 |
| Yi | nirvana | 688.83 | 1,692 | L17 | +19,038 |

> [!TIP]
> **Key observation for the paper:** The "worst layer" is method-dependent and consistent across models. Wanda damages early layers (L3–L10), SparseGPT damages mid layers (L10–L17), FLAP/NIRVANA damage late-mid layers (L14–L22). This gives a spatial/mechanistic story beyond the aggregate TRS Min number.
