# Pre-registration: prospective band test for high block-influence ratios

Written on 2026-12-03, before any band measurement on these models. The dense ratios come from the late-band screen (`restoration/colab/results/kaggle_acl/acl-kag-screen-dense/results/late_band_screen_rest.json`). No pruning or restoration has been run on these models.

## Claim being extended
Paper, Section 6.3: models with dense `BI_med` of at least 1.5x carry downstream ability in the middle band (0.20-0.60 normalised depth). This currently holds for 7 of 7 models.

## Predictions

| Model | BI_med (0-20/20-60/60-100) | BI_mean | Predicted winning band |
|---|---:|---:|---|
| Llama-3.2-3B (`unsloth/Llama-3.2-3B`) | 2.361 | 1.78 | middle |
| Mistral-NeMo-12B (`unsloth/Mistral-Nemo-Base-2407`) | 3.068 | 1.37 | middle |

Optional third model, in the ambiguous zone and not part of the high-ratio claim: SmolLM2-1.7B. Its BI_med of 1.010 predicts middle, while its BI_mean of 0.621 predicts late, so it discriminates between the two statistics.

## Protocol
The protocol is identical to `confirm_olmo1_7b.json` and `confirm_gemma*.json`:
- Prune with 70% WANDA.
- Restore the early (0-20%), middle (20-60%) and late (60-100%) bands jointly, one band at a time.
- Score each restoration on 512 held-out continuation MCQA questions.
- The winning band is the one with the largest gain over uniform pruning.

## Secondary outputs
These are reported but do not decide the outcome:
- gains under equal-third bands;
- BoolQ ROC-AUC at 70% WANDA;
- MMLU-1425 at 60% WANDA.

## Success and failure
- **Success:** both Llama-3.2-3B and Mistral-NeMo-12B win in the middle band. The claim then becomes 9 of 9, with 3 of the 9 predicted before measurement (Gemma-2-9B plus these two).
- **Narrow win:** if the middle band leads the runner-up by less than 2 pp, report it as a narrow win. The 512 questions give roughly 2 pp SE on accuracy.
- **Failure:** if either model wins in another band, the claim becomes 8 of 9 or 7 of 9. The paper must report it.

---

## Results (appended after the runs; predictions above are unchanged)

### SmolLM2-1.7B (optional model; completed 2026-12-03)
- **Ratios:** BI_med 1.010 predicts middle; BI_mean 0.621 predicts late.
- **Primary protocol (70% WANDA, 0-20/20-60/60-100 bands):** early +4.5, middle +6.8, late +4.7 pp. Middle wins, so BI_med is right and BI_mean is wrong.
- **The 70% signal is weak.** Uniform 70% pruning leaves continuation MCQA at 27.3%, near the 25% chance level. The middle lead of 2.1 pp is about one SE on 512 questions. Under equal-third bands the result reverses: early +4.5, middle +2.9, late +4.5.
- **Secondary signal at 60% WANDA is clearer.** Middle restoration leads continuation MCQA (+10.2 pp vs +2.9 early, +3.3 late), BoolQ ROC-AUC (0.666 vs 0.625 / 0.616) and MMLU (29.5% vs 25.3% / 26.0%, near chance).
- **BoolQ at 70%** is at chance in every band.
- **Reading:** a narrow pass for BI_med over BI_mean in the ambiguous zone. Not strong evidence alone.

### Llama-3.2-3B (pre-registered: middle; completed 2026-12-03)
- **Ratios:** BI_med 2.361, BI_mean 1.78.
- **Uniform 70% pruning** leaves continuation MCQA at 36.7%, 11.7 pp above chance, so there is no floor problem.
- **Primary protocol (70% WANDA, 0-20/20-60/60-100 bands):** early +0.8, middle +10.7, late +3.3 pp.
  - Middle wins by 7.4 pp over the runner-up, about 3.5 SE on 512 questions.
  - **Prediction confirmed.**
- **Secondary results:**
  - Equal-third bands: middle +5.1, early +3.5, late +2.9 pp. Middle wins narrowly.
  - BoolQ ROC-AUC at 70%: middle 0.706 vs 0.535 early and 0.504 late.
  - 60% WANDA: middle leads on MCQA (+10.7 vs +4.1 / -0.4 pp), BoolQ ROC-AUC (0.799), MMLU (42.9% vs 33.8% / 26.2%) and RTE (59.2%).

### Mistral-NeMo-12B (pre-registered: middle; completed 2026-12-03, Kaggle run version 3)
- **Run history.** Versions 1-2 failed during WANDA pruning: GPU out of memory, then a CUDA illegal-address race. Two short repros showed `topk` and the layer code were fine. Version 3 used synchronous CUDA, blocking weight copies and no redundant dense reload. The pruning maths is unchanged. The dense numbers come from run 1, on the identical model.
- **Ratios:** BI_med 3.068, BI_mean 1.37.
- **Uniform 70% pruning** leaves continuation MCQA at 38.5%, so there is no floor problem.
- **Primary protocol:** early +2.0, middle +16.2, late +1.2 pp.
  - Middle wins by 14.2 pp, about 7 SE.
  - **Prediction confirmed.**
- **Secondary results:**
  - Equal-third bands: early +8.8, middle +7.6, late +0.2 pp. Early edges out middle. The first third (blocks 0-12) contains blocks 8-12 of the 20-60% band.
  - BoolQ ROC-AUC at 70%: middle 0.825 vs 0.532 early and 0.529 late.
  - 60% WANDA: middle leads on MCQA (+8.4 pp), BoolQ ROC-AUC (0.910), MMLU (58.1% vs 47.9% / 42.3%) and RTE (68.6%).

## Outcome
**Success.** Both pre-registered models are middle-band under the primary protocol. Models with BI_med of at least 1.5x are middle-band in 9 of 9 cases, and 3 of the 9 were predicted before measurement: Gemma-2-9B, Llama-3.2-3B and Mistral-NeMo-12B.
