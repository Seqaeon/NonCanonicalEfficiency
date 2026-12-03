"""Kaggle 2xT4 kernel: prospective band confirmation (PREREG_BAND_PROSPECTIVE.md), same protocol as acl_kag_olmo1_only.py.
KEY/MODEL_ID substituted at build time. Dense and pruned blocks live on /tmp disk.
Peak GPU VRAM <= 8 GB/GPU (manual 2-GPU split + O(L) CPU->cuda:0 layer-by-layer WANDA). Runtime: ~20 min.
"""
import os as _o
_o.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import ast
import gc
import inspect
import json
import os
import random
import subprocess
import time

OUT = "/kaggle/working/results"
os.makedirs(OUT, exist_ok=True)
LOGF = open(f"{OUT}/log.txt", "a")


def log(msg):
    s = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(s, flush=True)
    LOGF.write(s + "\n")
    LOGF.flush()


log("Installing packages...")
subprocess.run(
    "pip install -q transformers==4.51.3 accelerate==1.6.0 datasets==3.5.0 sentencepiece protobuf 'numpy<2.2' hf_transfer scikit-learn",
    shell=True,
    check=True,
)
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["HF_DATASETS_TRUST_REMOTE_CODE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

t0 = time.time()
KEY = "__KEY__"
model_id = "__MODEL_ID__"
DD = f"/tmp/{KEY}"
log(f"Loading {model_id} in fp16...")
tok = AutoTokenizer.from_pretrained(model_id)
from transformers import AutoConfig
_nl = AutoConfig.from_pretrained(model_id).num_hidden_layers
_dm = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": 1, "lm_head": 1}
_dm.update({f"model.layers.{i}": (0 if i < _nl // 2 else 1) for i in range(_nl)})
import shutil
log(f"disk free /tmp: {shutil.disk_usage('/tmp').free/1e9:.1f} GB")
model = AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype=torch.float16, attn_implementation="sdpa", low_cpu_mem_usage=True, device_map=_dm
)
model.eval()
model.config.use_cache = False
for p in model.parameters():
    p.requires_grad_(False)
# tied embeddings: give lm_head its own copy so embed (cuda:0) and head (cuda:1) can live on different GPUs
if model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr():
    model.lm_head.weight = nn.Parameter(model.model.embed_tokens.weight.detach().clone(), requires_grad=False)
    log("untied lm_head from embed_tokens")
layers = model.model.layers
L = len(layers)
split = L // 2  # 0..15 -> cuda:0, 16..31 -> cuda:1
has_rotary = hasattr(model.model, "rotary_emb")
accepts_pos_emb = "position_embeddings" in inspect.signature(layers[0].forward).parameters

# Save dense layer weights to /tmp disk (0 GB CPU RAM overhead!)
os.makedirs(f"{DD}_dense", exist_ok=True)
for i, l in enumerate(layers):
    torch.save({n: p.detach().cpu() for n, p in l.named_parameters()}, f"{DD}_dense/l{i}.pt")
log(f"Saved {L} dense blocks to {DD}_dense (has_rotary={has_rotary}, accepts_pos_emb={accepts_pos_emb})")
shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub"), ignore_errors=True)
log(f"HF cache removed, disk free /tmp: {shutil.disk_usage('/tmp').free/1e9:.1f} GB")


def place_2gpu():
    model.model.embed_tokens.to("cuda:0")
    if has_rotary:
        model.model.rotary_emb.to("cuda:0")
    for i in range(L):
        layers[i].to("cuda:0" if i < split else "cuda:1")
    model.model.norm.to("cuda:1")
    model.lm_head.to("cuda:1")
    torch.cuda.empty_cache()


def offload_to_cpu():
    model.to("cpu")
    torch.cuda.empty_cache()


def load_blocks_from_dir(blks, dpath):
    for i in blks:
        sd = torch.load(f"{dpath}/l{i}.pt", map_location="cpu", weights_only=True)
        dev = "cuda:0" if i < split else "cuda:1"
        for n, p in layers[i].named_parameters():
            p.data.copy_(sd[n].to(dev), non_blocking=False)
        del sd
    torch.cuda.synchronize()


def save_layers_to_dir(dpath):
    os.makedirs(dpath, exist_ok=True)
    for i, l in enumerate(layers):
        torch.save({n: p.detach().cpu() for n, p in l.named_parameters()}, f"{dpath}/l{i}.pt")


def forward_hidden_2gpu(ids, attention_mask=None):
    ids0 = ids.to("cuda:0")
    am0 = attention_mask.to("cuda:0") if attention_mask is not None else None
    h = model.model.embed_tokens(ids0)
    B, T, _ = h.shape
    cache_pos0 = torch.arange(T, device="cuda:0")
    pos_ids0 = cache_pos0.unsqueeze(0).expand(B, -1)
    cm0 = model.model._update_causal_mask(am0, h, cache_pos0, None, False)
    pe0 = model.model.rotary_emb(h, pos_ids0) if (has_rotary and accepts_pos_emb) else None

    kw0 = {"attention_mask": cm0, "position_ids": pos_ids0, "cache_position": cache_pos0, "use_cache": False}
    if pe0 is not None:
        kw0["position_embeddings"] = pe0
    for i in range(split):
        out = layers[i](h, **kw0)
        h = out[0] if isinstance(out, (tuple, list)) else out

    h = h.to("cuda:1")
    kw1 = {
        "attention_mask": cm0.to("cuda:1") if cm0 is not None else None,
        "position_ids": pos_ids0.to("cuda:1"),
        "cache_position": cache_pos0.to("cuda:1"),
        "use_cache": False,
    }
    if pe0 is not None:
        kw1["position_embeddings"] = tuple(t.to("cuda:1") for t in pe0)
    for i in range(split, L):
        out = layers[i](h, **kw1)
        h = out[0] if isinstance(out, (tuple, list)) else out
    return model.model.norm(h)


place_2gpu()
log(f"Placed on 2xT4: VRAM0={torch.cuda.memory_allocated(0)/1e9:.2f}GB, VRAM1={torch.cuda.memory_allocated(1)/1e9:.2f}GB")

dep = np.arange(L) / (L - 1)
bands20 = {
    "early": [i for i in range(L) if dep[i] < 0.2],
    "mid": [i for i in range(L) if 0.2 <= dep[i] < 0.6],
    "late": [i for i in range(L) if dep[i] >= 0.6],
}
t1, t2 = L // 3, (2 * L) // 3
bands33 = {"early": list(range(0, t1)), "mid": list(range(t1, t2)), "late": list(range(t2, L))}

c4 = load_dataset("allenai/c4", data_files={"train": "en/c4-train.00000-of-01024.json.gz"}, split="train")


def get_c4(n, T, seed):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        i = rng.randint(0, len(c4) - 1)
        enc = tok(c4[i]["text"], return_tensors="pt").input_ids
        if enc.shape[1] <= T:
            continue
        s = rng.randint(0, enc.shape[1] - T - 1)
        out.append(enc[:, s : s + T].clone())
    return torch.cat(out, 0)


calib = get_c4(128, 2048, seed=0)
sel = get_c4(16, 512, seed=777)

# Dense BI_med & MLP_rel
bi_c4 = np.zeros(L, dtype=np.float64)
mlp_rel = np.zeros(L, dtype=np.float64)
with torch.no_grad():
    for b in range(0, 16, 2):
        sb, sm = {}, {}
        hdls = []
        for l in range(L):
            def mk_l(idx):
                def _hk(mod, inp, out):
                    hi = inp[0].detach().float().cpu()
                    ho = (out[0] if isinstance(out, (tuple, list)) else out).detach().float().cpu()
                    sb[idx] = (1.0 - F.cosine_similarity(hi, ho, dim=-1)).mean().item()
                    sb[f"n_{idx}"] = hi.norm(dim=-1).mean().item() + 1e-8
                return _hk
            hdls.append(layers[l].register_forward_hook(mk_l(l)))
            def mk_m(idx):
                def _hk(mod, inp, out):
                    sm[idx] = (out[0] if isinstance(out, (tuple, list)) else out).detach().float().cpu().norm(dim=-1).mean().item()
                return _hk
            hdls.append(layers[l].mlp.register_forward_hook(mk_m(l)))
        _ = forward_hidden_2gpu(sel[b : b + 2])
        for h in hdls: h.remove()
        for l in range(L):
            bi_c4[l] += sb[l]; mlp_rel[l] += sm[l] / sb[f"n_{l}"]
bi_c4 /= 8.0; mlp_rel /= 8.0
bi_med_20 = float(np.median(bi_c4[bands20["mid"]]) / max(np.median(bi_c4[bands20["late"]]), 1e-12))
bi_mean_20 = float(np.mean(bi_c4[bands20["mid"]]) / max(np.mean(bi_c4[bands20["late"]]), 1e-12))
mlp_20 = float(np.mean(mlp_rel[bands20["mid"]]) / max(np.mean(mlp_rel[bands20["late"]]), 1e-12))
log(f"[{KEY}] L={L} | BI_med={bi_med_20:.3f}x BI_mean={bi_mean_20:.3f}x MLP_rel={mlp_20:.2f}x")

# Tasks
rng = random.Random(0)
ex = []
d = load_dataset("tau/commonsense_qa", split="train")
for i in rng.sample(range(len(d)), 128):
    r = d[i]; ex.append(("commonsense_qa", f"Question: {r['question']}\nAnswer:", r["choices"]["text"], r["choices"]["label"].index(r["answerKey"])))
d = load_dataset("allenai/sciq", split="train")
for i in rng.sample(range(len(d)), 128):
    r = d[i]; opts = [r["distractor1"], r["distractor2"], r["distractor3"], r["correct_answer"]]; perm = list(range(4)); rng.shuffle(perm)
    ex.append(("sciq", f"{r['support'].strip()}\nQuestion: {r['question']}\nAnswer:", [opts[j] for j in perm], perm.index(3)))
d = load_dataset("allenai/qasc", split="train")
for i in rng.sample(range(len(d)), 128):
    r = d[i]; ex.append(("qasc", f"Question: {r['question']}\nAnswer:", r["choices"]["text"], r["choices"]["label"].index(r["answerKey"])))
d = load_dataset("ehovy/race", "middle", split="train")
for i in rng.sample(range(len(d)), 128):
    r = d[i]; opts = r["options"] if isinstance(r["options"], list) else ast.literal_eval(r["options"])
    ex.append(("race", f"Article: {r['article'].strip()}\nQuestion: {r['question']}\nAnswer:", opts, "ABCD".index(r["answer"])))

mcqa_flat, mcqa_golds = [], []
for qi, (src, ctx, opts, gold) in enumerate(ex):
    c = tok(ctx, add_special_tokens=True).input_ids[-448:]
    mcqa_golds.append((gold, len(opts)))
    for oi, o in enumerate(opts):
        o_ids = tok(f" {o.strip()}", add_special_tokens=False).input_ids[:64] or [tok.eos_token_id]
        mcqa_flat.append((qi, oi, c + o_ids, len(c), o_ids))

bq_ds = load_dataset("google/boolq", split="validation")
bq_idx = sorted(random.Random(0).sample(range(len(bq_ds)), 1000))
bq_data = [(f"{bq_ds[i]['passage']}\nQuestion: {bq_ds[i]['question']}?\nAnswer:", int(bool(bq_ds[i]["answer"]))) for i in bq_idx]

mmlu_ds = load_dataset("cais/mmlu", "all", split="test")
counts, mmlu_1425 = {}, []
for r in mmlu_ds:
    s = r["subject"]
    if counts.get(s, 0) >= 25: continue
    counts[s] = counts.get(s, 0) + 1; ch = r["choices"]
    mmlu_1425.append((f"The following are multiple choice questions (with answers) about {s.replace('_', ' ')}.\n\n{r['question'].strip()}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:", int(r["answer"])))

rte_ds = load_dataset("nyu-mll/glue", "rte", split="validation")
rte_items = [(f"{r['sentence1']}\nQuestion: {r['sentence2']} True or False?\nAnswer:", int(r["label"])) for r in rte_ds]
pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id


def eval_mcqa(bs=16):
    q_scores = [[0.0] * nopt for _, nopt in mcqa_golds]
    with torch.no_grad():
        for b in range(0, len(mcqa_flat), bs):
            batch = mcqa_flat[b : b + bs]
            m = max(len(x[2]) for x in batch)
            ids = torch.full((len(batch), m), pad, dtype=torch.long)
            am = torch.zeros((len(batch), m), dtype=torch.long)
            for j, (_, _, seq, _, _) in enumerate(batch):
                ids[j, : len(seq)] = torch.tensor(seq); am[j, : len(seq)] = 1
            h = forward_hidden_2gpu(ids, am)
            for j, (qi, oi, seq, clen, o_ids) in enumerate(batch):
                sl = h[j, clen - 1 : clen - 1 + len(o_ids)]
                lp = F.log_softmax(model.lm_head(sl).float(), dim=-1)
                tg = torch.tensor(o_ids, dtype=torch.long, device=lp.device).unsqueeze(-1)
                q_scores[qi][oi] = lp.gather(-1, tg).sum().item() / max(len(o_ids), 1)
            del h
    corr = sum(int(int(np.argmax(sc)) == gold) for sc, (gold, _) in zip(q_scores, mcqa_golds))
    return {"acc": float(corr / len(mcqa_golds))}


def eval_boolq(bs=16):
    yi, ni = tok(" yes", add_special_tokens=False).input_ids[0], tok(" no", add_special_tokens=False).input_ids[0]
    diffs, labels = [], []
    with torch.no_grad():
        for b in range(0, len(bq_data), bs):
            batch = bq_data[b : b + bs]
            encs = [tok(p, add_special_tokens=True).input_ids[-512:] for p, _ in batch]
            m = max(len(e) for e in encs)
            ids = torch.full((len(batch), m), pad, dtype=torch.long); am = torch.zeros((len(batch), m), dtype=torch.long); lens = []
            for j, e in enumerate(encs): ids[j, : len(e)] = torch.tensor(e); am[j, : len(e)] = 1; lens.append(len(e) - 1)
            h = forward_hidden_2gpu(ids, am)
            last = h[torch.arange(len(batch), device=h.device), torch.tensor(lens, device=h.device)]
            lp = F.log_softmax(model.lm_head(last).float(), dim=-1)
            diffs.extend((lp[:, yi] - lp[:, ni]).cpu().tolist()); labels.extend([y for _, y in batch])
    diffs, labels = np.asarray(diffs), np.asarray(labels)
    return {"raw_acc": float(np.mean((diffs > 0) == labels) * 100.0), "roc_auc": float(roc_auc_score(labels, diffs))}


def eval_mmlu(bs=16):
    opt_ids = [tok(f" {c}", add_special_tokens=False).input_ids[0] for c in ("A", "B", "C", "D")]
    corr = 0
    with torch.no_grad():
        for b in range(0, len(mmlu_1425), bs):
            batch = mmlu_1425[b : b + bs]
            encs = [tok(p, add_special_tokens=True).input_ids[-1024:] for p, _ in batch]
            m = max(len(e) for e in encs)
            ids = torch.full((len(batch), m), pad, dtype=torch.long); am = torch.zeros((len(batch), m), dtype=torch.long); lens = []
            for j, e in enumerate(encs): ids[j, : len(e)] = torch.tensor(e); am[j, : len(e)] = 1; lens.append(len(e) - 1)
            h = forward_hidden_2gpu(ids, am)
            last = h[torch.arange(len(batch), device=h.device), torch.tensor(lens, device=h.device)]
            preds = model.lm_head(last).float()[:, opt_ids].argmax(dim=-1).cpu().tolist()
            corr += sum(int(p == a) for p, (_, a) in zip(preds, batch))
    return 100.0 * corr / len(mmlu_1425)


def eval_rte(bs=16):
    ti, fi = tok(" True", add_special_tokens=False).input_ids[0], tok(" False", add_special_tokens=False).input_ids[0]
    corr = 0
    with torch.no_grad():
        for b in range(0, len(rte_items), bs):
            batch = rte_items[b : b + bs]
            encs = [tok(p, add_special_tokens=True).input_ids[-512:] for p, _ in batch]
            m = max(len(e) for e in encs)
            ids = torch.full((len(batch), m), pad, dtype=torch.long); am = torch.zeros((len(batch), m), dtype=torch.long); lens = []
            for j, e in enumerate(encs): ids[j, : len(e)] = torch.tensor(e); am[j, : len(e)] = 1; lens.append(len(e) - 1)
            h = forward_hidden_2gpu(ids, am)
            last = h[torch.arange(len(batch), device=h.device), torch.tensor(lens, device=h.device)]
            preds = model.lm_head(last).float()[:, [ti, fi]].argmax(dim=-1).cpu().tolist()
            corr += sum(int(p == a) for p, (_, a) in zip(preds, batch))
    return 100.0 * corr / len(rte_items)


def wanda_prune_layerwise(sparsity, save_dir, reload_dense=True):
    """Same sequential WANDA as the OLMo-1 confirmation, but each layer is pruned on the GPU it already lives on."""
    tp = time.time()
    if reload_dense:
        load_blocks_from_dir(range(L), f"{DD}_dense")
    inps = []
    T_c = calib.shape[1]
    cache_pos = torch.arange(T_c, device="cuda:0")
    pos_ids = cache_pos.unsqueeze(0)
    pe_cache, cm_cache = None, None
    with torch.no_grad():
        for b in range(0, calib.shape[0], 2):
            h = model.model.embed_tokens(calib[b : b + 2].to("cuda:0"))
            if cm_cache is None:
                cm_cache = model.model._update_causal_mask(None, h, cache_pos, None, False)
                if has_rotary and accepts_pos_emb:
                    pe_cache = tuple(t.cpu() for t in model.model.rotary_emb(h, pos_ids.expand(h.shape[0], -1)))
            inps.append(h.cpu())
    os.makedirs(save_dir, exist_ok=True)
    for l in range(L):
        dev = "cuda:0" if l < split else "cuda:1"
        layer = layers[l]
        cm_d = cm_cache.to(dev) if cm_cache is not None else None
        cp_d, pid_d = cache_pos.to(dev), pos_ids.to(dev)
        pe_d = tuple(t.to(dev) for t in pe_cache) if pe_cache is not None else None
        linears = [(n, m) for n, m in layer.named_modules() if isinstance(m, nn.Linear)]
        sq_norms = {n: torch.zeros(m.in_features, dtype=torch.float64, device=dev) for n, m in linears}
        cnts = {n: 0 for n, _ in linears}

        def mk_hk(name):
            def _hk(mod, inp, out):
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                sq_norms[name].add_(x.pow(2).sum(dim=0).double())
                cnts[name] += x.shape[0]
            return _hk

        def kwargs(bs_c):
            kw = {"attention_mask": cm_d[:bs_c] if cm_d is not None else None, "position_ids": pid_d.expand(bs_c, -1), "cache_position": cp_d, "use_cache": False}
            if pe_d is not None:
                kw["position_embeddings"] = tuple(t[:bs_c] for t in pe_d)
            return kw

        hdls = [m.register_forward_hook(mk_hk(n)) for n, m in linears]
        with torch.no_grad():
            for chunk in inps:
                cg = chunk.to(dev)
                _ = layer(cg, **kwargs(cg.shape[0]))
        for hd in hdls:
            hd.remove()
        with torch.no_grad():
            for n, m in linears:
                scaler = (sq_norms[n] / max(cnts[n], 1)).sqrt().float().unsqueeze(0)
                W = m.weight.data
                k = int(W.shape[1] * sparsity)
                if k > 0:
                    torch.cuda.empty_cache()
                    for r0 in range(0, W.shape[0], 512):  # row-chunked: identical per-row WANDA, bounded memory
                        Wr = W[r0 : r0 + 512]
                        _, idx = torch.topk(Wr.float().abs() * scaler, k, dim=1, largest=False)
                        Wr.scatter_(1, idx, 0.0)
                        del idx
        new_inps = []
        with torch.no_grad():
            for chunk in inps:
                cg = chunk.to(dev)
                out = layer(cg, **kwargs(cg.shape[0]))
                new_inps.append((out[0] if isinstance(out, (tuple, list)) else out).detach().cpu())
        inps = new_inps
        torch.save({n: p.detach().cpu() for n, p in layer.named_parameters()}, f"{save_dir}/l{l}.pt")
        del sq_norms
        torch.cuda.empty_cache()
    del inps, cm_cache, pe_cache
    gc.collect()
    torch.cuda.empty_cache()
    log(f"  Pruned {KEY} WANDA {int(sparsity*100)}% in place in {time.time()-tp:.0f}s")


td = time.time()
dense_mcqa, dense_bq, dense_mmlu, dense_rte = {"acc": 0.6309, "from_run1": True}, {"roc_auc": 0.925, "from_run1": True}, 66.60, 66.79  # run 1, same model
log(f"[{KEY} DENSE] MCQA={dense_mcqa['acc']*100:.2f}% | BoolQ auc={dense_bq['roc_auc']:.3f} | MMLU={dense_mmlu:.2f}% | RTE={dense_rte:.2f}% ({time.time()-td:.0f}s)")

# 70% WANDA
wanda_prune_layerwise(0.70, f"{DD}_w70", reload_dense=False)
w70_2040 = {}
for cond, blks in [("base", []), ("early", bands20["early"]), ("mid", bands20["mid"]), ("late", bands20["late"])]:
    if blks: load_blocks_from_dir(blks, f"{DD}_dense")
    mc, bq = eval_mcqa(), eval_boolq()
    w70_2040[cond] = {"blocks": blks, "mcqa": mc, "boolq": bq}
    if blks: load_blocks_from_dir(blks, f"{DD}_w70")
    log(f"  [w70 20/40 {cond:5s}] MCQA={mc['acc']*100:5.2f}% | BoolQ raw={bq['raw_acc']:5.1f}% auc={bq['roc_auc']:.3f}")

w70_thirds = {"base": w70_2040["base"]}
for cond in ("early", "mid", "late"):
    blks = bands33[cond]
    load_blocks_from_dir(blks, f"{DD}_dense")
    mc, bq = eval_mcqa(), eval_boolq()
    w70_thirds[cond] = {"blocks": blks, "mcqa": mc, "boolq": bq}
    load_blocks_from_dir(blks, f"{DD}_w70")
    log(f"  [w70 1/3   {cond:5s}] MCQA={mc['acc']*100:5.2f}% | BoolQ raw={bq['raw_acc']:5.1f}% auc={bq['roc_auc']:.3f}")

# 60% WANDA format split
shutil.rmtree(f"{DD}_w70", ignore_errors=True)
wanda_prune_layerwise(0.60, f"{DD}_w60")
w60_2040 = {}
for cond, blks in [("base", []), ("early", bands20["early"]), ("mid", bands20["mid"]), ("late", bands20["late"])]:
    if blks: load_blocks_from_dir(blks, f"{DD}_dense")
    mc, bq, mm, rt = eval_mcqa(), eval_boolq(), eval_mmlu(), eval_rte()
    w60_2040[cond] = {"blocks": blks, "mcqa": mc, "boolq": bq, "mmlu_1425": mm, "rte": rt}
    if blks: load_blocks_from_dir(blks, f"{DD}_w60")
    log(f"  [w60 20/40 {cond:5s}] MCQA={mc['acc']*100:5.2f}% | BoolQ auc={bq['roc_auc']:.3f} | MMLU={mm:5.2f}% | RTE={rt:5.2f}%")

b0 = w70_2040["base"]["mcqa"]["acc"] * 100.0
g20 = {c: w70_2040[c]["mcqa"]["acc"] * 100.0 - b0 for c in ("early", "mid", "late")}
g33 = {c: w70_thirds[c]["mcqa"]["acc"] * 100.0 - b0 for c in ("early", "mid", "late")}
out = {
    "experiment": "acl_band_prospective_confirm", "key": KEY, "model_id": model_id, "L": L,
    "bi_med_2040": bi_med_20, "bi_mean_2040": bi_mean_20, "mlp_rel_2040": mlp_20, "bi_c4": bi_c4.tolist(),
    "dense": {"mcqa": dense_mcqa, "boolq": dense_bq, "mmlu_1425": dense_mmlu, "rte": dense_rte},
    "w70_2040": w70_2040, "w70_thirds": w70_thirds, "w60_2040": w60_2040,
    "w70_gains_2040": g20, "w70_gains_thirds": g33,
    "winner_2040": max(g20, key=g20.get), "winner_thirds": max(g33, key=g33.get),
    "total_time_s": time.time() - t0,
}
with open(f"{OUT}/confirm_{KEY}.json", "w") as f:
    json.dump(out, f, indent=2)
log(f">>> {KEY} CONFIRMED in {(time.time()-t0)/60:.1f}m: w70 20/40 E/M/L = {g20['early']:+.1f}/{g20['mid']:+.1f}/{g20['late']:+.1f} pp (winner={out['winner_2040'].upper()})")
