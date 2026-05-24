# ═══════════════════════════════════════════════════════════════════════════
# Experiment E: Domain Robustness — TRS vs PPL Ranking Stability
# ═══════════════════════════════════════════════════════════════════════════
#
# Tests whether TRS Min produces more stable pruning-configuration rankings
# across text domains than PPL does. If TRS rankings hold across WikiText,
# code, science, and dialogue text while PPL rankings shift, this supports
# the claim that TRS is a more domain-robust quality estimator.
#
# PASTE THIS AS A NEW CELL in the LLaMA notebook after all setup cells.
# Prerequisites: model, tokenizer, analyzer, cal_tokens, eval_tokens,
#   all pruning functions, compute_trs, LogitLensAnalyzer must be defined.
# ═══════════════════════════════════════════════════════════════════════════

import json as _json
from scipy.stats import spearmanr as _spearmanr
from itertools import combinations as _combinations

# ── Configuration ──────────────────────────────────────────────────────────

N_DOMAIN_SEQS = 128
METRIC_CHUNK = 32
DOMAIN_SEQ_LEN = 512

# 16 pruned configurations: 9 unstructured + 7 structural
UNSTRUCT_CONFIGS = [
    ('wanda',     0.10), ('wanda',     0.30), ('wanda',     0.50),
    ('sparsegpt', 0.10), ('sparsegpt', 0.30), ('sparsegpt', 0.50),
    ('magnitude', 0.20), ('magnitude', 0.40), ('magnitude', 0.60),
]
STRUCT_CONFIGS = [
    ('flap',    0.20), ('flap',    0.40), ('flap',    0.60),
    ('nirvana', 0.20), ('nirvana', 0.40), ('nirvana', 0.50), ('nirvana', 0.60),
]

ALL_CONFIGS = UNSTRUCT_CONFIGS + STRUCT_CONFIGS  # 16 total

# ── Step 1: Load and tokenize evaluation domains ──────────────────────────

_ds_cache = str(RESULTS_DIR / '.hf_cache' / 'datasets')

print("=" * 60)
print("  Experiment E: Domain Robustness")
print("  Step 1/5: Loading evaluation domains (Safe Parquet Formats)")
print("=" * 60)

def _robust_tokenize(texts, tokenizer, seq_len, n_seqs):
    all_tokens = []
    target = n_seqs * seq_len
    for t in texts:
        if not t or len(t.strip()) < 10:
            continue
        toks = tokenizer.encode(t, add_special_tokens=False)
        all_tokens.extend(toks)
        if len(all_tokens) >= target:
            break
    tokens = torch.tensor(all_tokens)
    n_use = min(len(tokens) // seq_len, n_seqs)
    if n_use == 0:
        raise ValueError(f"Could not gather enough tokens. Got {len(tokens)} tokens.")
    return tokens[:n_use * seq_len].reshape(n_use, seq_len)

domain_tokens = {}

# Domain 1: WikiText-2 (in-domain baseline, already loaded)
print("\n  [1/4] WikiText-2 (in-domain)...")
domain_tokens['wikitext'] = _robust_tokenize(
    wiki["test"]["text"], tokenizer, DOMAIN_SEQ_LEN, N_DOMAIN_SEQS
)
print(f"    → {domain_tokens['wikitext'].shape}")

# Domain 2: Code (Python files from CodeParrot validation split)
print("\n  [2/4] Code (codeparrot/codeparrot-clean-valid)...")
try:
    _code_ds = load_dataset("codeparrot/codeparrot-clean-valid", split="train", cache_dir=_ds_cache)
    _code_texts = [ex['content'] for ex in _code_ds if len(ex.get('content', '')) > 100]
    domain_tokens['code'] = _robust_tokenize(
        _code_texts, tokenizer, DOMAIN_SEQ_LEN, N_DOMAIN_SEQS
    )
    print(f"    → {domain_tokens['code'].shape}")
    del _code_ds, _code_texts
except Exception as e:
    print(f"    FAILED: {e}")

# Domain 3: Science Textbook Support (SciQ)
print("\n  [3/4] Science (sciq)...")
try:
    _sci_ds = load_dataset("sciq", split="train", cache_dir=_ds_cache)
    _sci_texts = [ex['support'] for ex in _sci_ds if len(ex.get('support', '')) > 50]
    domain_tokens['science'] = _robust_tokenize(
        _sci_texts, tokenizer, DOMAIN_SEQ_LEN, N_DOMAIN_SEQS
    )
    print(f"    → {domain_tokens['science'].shape}")
    del _sci_ds, _sci_texts
except Exception as e:
    print(f"    FAILED: {e}")

# Domain 4: Dialogue (Conversational turns from DailyDialog)
print("\n  [4/4] Dialogue (DeepPavlov/daily_dialog)...")
try:
    _dial_ds = load_dataset("DeepPavlov/daily_dialog", split="train", cache_dir=_ds_cache)
    _dial_texts = ["\n".join(ex['dialog']) for ex in _dial_ds if len(ex.get('dialog', [])) > 0]
    domain_tokens['dialogue'] = _robust_tokenize(
        _dial_texts, tokenizer, DOMAIN_SEQ_LEN, N_DOMAIN_SEQS
    )
    print(f"    → {domain_tokens['dialogue'].shape}")
    del _dial_ds, _dial_texts
except Exception as e:
    print(f"    FAILED: {e}")

_active_domains = sorted(domain_tokens.keys())
print(f"\n  Active domains ({len(_active_domains)}): {_active_domains}")
assert len(_active_domains) >= 3, "Need at least 3 domains for meaningful comparison"

gc.collect(); torch.cuda.empty_cache()

# ── Step 2: Helper — compute PPL and TRS Min for current model state ──────

print("\n" + "=" * 60)
print("  Step 2/5: Defining evaluation helpers")
print("=" * 60)

def compute_ppl_and_trs_min(anlz, tokens, device=DEVICE, batch_size=8):
    """Compute PPL and TRS Min on given tokens using model in its current state."""
    all_states = defaultdict(list)
    all_final_logits = []
    store = 'cpu'

    with torch.no_grad():
        for i in range(0, len(tokens), batch_size):
            batch = tokens[i:i+batch_size]
            states, final_logits = anlz.get_hidden_states(batch, device)
            for l in range(anlz.num_layers):
                all_states[l].append(states[l].to(store))
            all_final_logits.append(final_logits.to(store))
            del states, final_logits

        hidden_states = {l: torch.cat(all_states[l], dim=0) for l in range(anlz.num_layers)}
        final_logits = torch.cat(all_final_logits, dim=0)
        del all_states, all_final_logits
        gc.collect(); torch.cuda.empty_cache()

        # PPL
        n_used = len(final_logits)
        cs = METRIC_CHUNK or n_used
        total_loss, total_tok = 0.0, 0
        for s in range(0, n_used, cs):
            e = min(s + cs, n_used)
            sl = final_logits[s:e, :-1, :].to(device).contiguous()
            lb = tokens[s:e, 1:].to(device).contiguous()
            loss = F.cross_entropy(sl.reshape(-1, sl.size(-1)), lb.reshape(-1), reduction='sum')
            total_loss += loss.item(); total_tok += lb.numel()
            del sl, lb, loss
        ppl = torch.exp(torch.tensor(total_loss / total_tok)).item()

        # TRS Min
        trs = compute_trs(anlz, hidden_states, tokens[:n_used])
        trs_min = trs.min().item()

        del hidden_states, final_logits, trs
        gc.collect(); torch.cuda.empty_cache()
        return ppl, trs_min

print("  compute_ppl_and_trs_min() defined.")

# ── Step 3: Evaluate all configs on all domains ───────────────────────────

print("\n" + "=" * 60)
print(f"  Step 3/5: Evaluating {len(ALL_CONFIGS)} configs × {len(_active_domains)} domains")
print("=" * 60)

_domain_results = {}  # (config_key, domain) -> {'ppl': float, 'trs_min': float}

# --- Part A: Unstructured methods (backup/restore) ---
print(f"\n  Part A: {len(UNSTRUCT_CONFIGS)} unstructured configs")
_clean_weights = backup_weights(model)

PRUNE_FNS = {
    "wanda":     lambda m, s: prune_wanda_inplace(m, s, cal_tokens),
    "sparsegpt": lambda m, s: prune_sparsegpt_inplace(m, s, cal_tokens),
    "magnitude": lambda m, s: prune_magnitude_inplace(m, s),
}

for method, sparsity in UNSTRUCT_CONFIGS:
    key = f"{method}_{sparsity:.0%}"
    print(f"\n  -- {key} --")

    try:
        PRUNE_FNS[method](model, sparsity)
        print(f"    Sparsity: {check_sparsity(model):.1%}")

        for dname in _active_domains:
            ppl, trs_min = compute_ppl_and_trs_min(analyzer, domain_tokens[dname])
            _domain_results[(key, dname)] = {'ppl': ppl, 'trs_min': trs_min}
            print(f"    {dname:12s}: PPL={ppl:>12.2f}  TRS_min={trs_min:>8.0f}")
    except Exception as e:
        print(f"    Error: {e}")
    finally:
        restore_weights(model, _clean_weights)
        torch.cuda.empty_cache(); gc.collect()

del _clean_weights
torch.cuda.empty_cache(); gc.collect()

# --- Part B: Structural methods (fresh model load each time) ---
print(f"\n  Part B: {len(STRUCT_CONFIGS)} structural configs")

hf_token = os.environ.get("HF_TOKEN")
HF_CACHE = RESULTS_DIR / '.hf_cache'

for method, sparsity in STRUCT_CONFIGS:
    key = f"{method}_{sparsity:.0%}"
    print(f"\n  -- {key} --")

    try:
        if method == 'nirvana':
            mdl = AutoModelForCausalLM.from_pretrained(
                MODEL_ID, torch_dtype=DTYPE, token=hf_token,
                device_map=DEVICE, cache_dir=str(HF_CACHE / 'models'))
            mdl.eval()
            output = mdl(cal_tokens[:4].to(DEVICE), return_dict=True)['logits']
            loss = torch.mean(torch.max(output, dim=1)[0])
            loss.backward()
            scores = nirvana_compute_scores(mdl, 'nirvana')
            mdl.zero_grad(set_to_none=True)
            mdl = nirvana_prune(mdl, scores, sparsity)
        elif method == 'flap':
            mdl = AutoModelForCausalLM.from_pretrained(
                MODEL_ID, torch_dtype=DTYPE, token=hf_token,
                device_map=DEVICE, cache_dir=str(HF_CACHE / 'models'))
            mdl.eval()
            tok_f = AutoTokenizer.from_pretrained(
                MODEL_ID, use_fast=True, token=hf_token,
                cache_dir=str(HF_CACHE / 'models'))
            mdl = run_flap_official(mdl, tok_f, sparsity, DEVICE)
            del tok_f

        if mdl is None:
            print(f"    Build failed"); continue

        _struct_analyzer = LogitLensAnalyzer(mdl, tokenizer)

        for dname in _active_domains:
            ppl, trs_min = compute_ppl_and_trs_min(_struct_analyzer, domain_tokens[dname])
            _domain_results[(key, dname)] = {'ppl': ppl, 'trs_min': trs_min}
            print(f"    {dname:12s}: PPL={ppl:>12.2f}  TRS_min={trs_min:>8.0f}")

        del mdl, _struct_analyzer
    except Exception as e:
        print(f"    Error: {e}")
    finally:
        torch.cuda.empty_cache(); gc.collect()

# ── Step 4: Ranking stability analysis ────────────────────────────────────

print("\n" + "=" * 60)
print("  Step 4/5: Ranking stability analysis")
print("=" * 60)

# Get configs that have results for ALL active domains
_complete_configs = []
for method, sparsity in ALL_CONFIGS:
    key = f"{method}_{sparsity:.0%}"
    if all((key, d) in _domain_results for d in _active_domains):
        _complete_configs.append(key)

print(f"\n  Configs with complete data: {len(_complete_configs)}/{len(ALL_CONFIGS)}")

# Compute Spearman ρ for each domain pair, for each metric
_domain_pairs = list(_combinations(_active_domains, 2))

print(f"\n  {'Metric':>8s} | {'Domain Pair':>30s} | {'Spearman ρ':>10s} | {'p-value':>8s}")
print("  " + "-" * 68)

_stability = {'ppl': {}, 'trs_min': {}}

for metric in ['ppl', 'trs_min']:
    for d1, d2 in _domain_pairs:
        scores_d1 = [_domain_results[(cfg, d1)][metric] for cfg in _complete_configs]
        scores_d2 = [_domain_results[(cfg, d2)][metric] for cfg in _complete_configs]
        rho, p = _spearmanr(scores_d1, scores_d2)
        _stability[metric][(d1, d2)] = {'rho': rho, 'p': p}
        pair_str = f"{d1} vs {d2}"
        print(f"  {metric:>8s} | {pair_str:>30s} | {rho:>+10.4f} | {p:>8.4f}")
    # Print mean
    mean_rho = np.mean([v['rho'] for v in _stability[metric].values()])
    print(f"  {metric:>8s} | {'MEAN':>30s} | {mean_rho:>+10.4f} |")
    print("  " + "-" * 68)

# Summary comparison
_ppl_rhos = [v['rho'] for v in _stability['ppl'].values()]
_trs_rhos = [v['rho'] for v in _stability['trs_min'].values()]
_mean_ppl = np.mean(_ppl_rhos)
_mean_trs = np.mean(_trs_rhos)
_delta = _mean_trs - _mean_ppl

print(f"\n  Summary:")
print(f"    Mean PPL ρ:     {_mean_ppl:+.4f}")
print(f"    Mean TRS Min ρ: {_mean_trs:+.4f}")
print(f"    Δ(TRS - PPL):   {_delta:+.4f}")

_trs_wins = sum(1 for t, p in zip(_trs_rhos, _ppl_rhos) if t > p)
print(f"    TRS > PPL in {_trs_wins}/{len(_domain_pairs)} domain pairs")

if _trs_wins >= len(_domain_pairs) * 0.75 and _delta >= 0.05:
    print(f"\n  ✓ CLAIM SUPPORTED: TRS is more domain-robust (Δρ={_delta:+.3f})")
elif abs(_delta) < 0.05:
    print(f"\n  ~ NO ADVANTAGE: TRS ≈ PPL in domain robustness (Δρ={_delta:+.3f})")
else:
    print(f"\n  ✗ NEGATIVE: PPL is more domain-robust (Δρ={_delta:+.3f})")

# ── Step 5: Visualization & Save ──────────────────────────────────────────

print("\n" + "=" * 60)
print("  Step 5/5: Visualization")
print("=" * 60)

# Heatmap: PPL vs TRS stability across domain pairs
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

pair_labels = [f"{d1[:4]}↔{d2[:4]}" for d1, d2 in _domain_pairs]

for ax, metric, title in zip(axes, ['ppl', 'trs_min'], ['PPL', 'TRS Min']):
    rhos = [_stability[metric][pair]['rho'] for pair in _domain_pairs]
    colors = ['#2ecc71' if r > 0.9 else '#f39c12' if r > 0.7 else '#e74c3c' for r in rhos]
    bars = ax.bar(range(len(rhos)), rhos, color=colors, edgecolor='white', linewidth=0.5)
    ax.set_xticks(range(len(rhos)))
    ax.set_xticklabels(pair_labels, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Spearman ρ (ranking stability)')
    ax.set_title(f'{title} Ranking Stability Across Domains', fontweight='bold')
    ax.set_ylim(0, 1.05)
    ax.axhline(y=np.mean(rhos), color='black', linestyle='--', alpha=0.5,
               label=f'Mean ρ = {np.mean(rhos):.3f}')
    ax.legend(loc='lower right')
    for bar, rho in zip(bars, rhos):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{rho:.3f}', ha='center', va='bottom', fontsize=8)

plt.suptitle('Experiment E: Domain Robustness — PPL vs TRS Min', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'domain_robustness.png', dpi=150, bbox_inches='tight')
plt.show()
print(f"  Plot saved to {RESULTS_DIR / 'domain_robustness.png'}")

# Save raw results
_save_data = {
    'configs': _complete_configs,
    'domains': _active_domains,
    'results': {f"{k[0]}|{k[1]}": v for k, v in _domain_results.items()},
    'stability': {
        metric: {f"{k[0]}|{k[1]}": v for k, v in pairs.items()}
        for metric, pairs in _stability.items()
    },
    'summary': {
        'mean_ppl_rho': _mean_ppl,
        'mean_trs_rho': _mean_trs,
        'delta': _delta,
        'trs_wins': _trs_wins,
        'total_pairs': len(_domain_pairs),
    }
}
with open(RESULTS_DIR / 'domain_robustness.json', 'w') as f:
    _json.dump(_save_data, f, indent=2)
print(f"  Results saved to {RESULTS_DIR / 'domain_robustness.json'}")

print("\n" + "=" * 60)
print("  Experiment E complete!")
print("=" * 60)
