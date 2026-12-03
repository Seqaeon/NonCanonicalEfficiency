"""Item 3: Screen dense C4 BI_med across 10 diverse non-Qwen2.5 lineages to find a second late-band lineage,
then confirm top late-band candidate(s) via exact Table 3 70% WANDA joint band restoration
(512 continuation MCQA + 1,000 BoolQ ROC-AUC + 60% WANDA MMLU/RTE/BoolQ format-split check).
"""
import ast
import gc
import json
import math
import os
import random
import shutil
import time

import modal

HF_REPO = "ArchaeonSeq/nce-colab-results"
HF_TOKEN_LOCAL = os.path.expanduser("~/.cache/huggingface/token")
_hf_tok = open(HF_TOKEN_LOCAL).read().strip() if os.path.exists(HF_TOKEN_LOCAL) else os.environ.get("HF_TOKEN", "")

app = modal.App("nce-acl-late-band")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.51.3",
        "accelerate==1.6.0",
        "datasets==3.5.0",
        "huggingface_hub[hf_transfer]==0.30.2",
        "safetensors",
        "sentencepiece",
        "protobuf",
        "tiktoken",
        "einops",
        "scikit-learn",
        "numpy<2.2",
    )
    .env({
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "HF_DATASETS_TRUST_REMOTE_CODE": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
)

hf_secret = modal.Secret.from_dict({"UPLOAD_HF_TOKEN": _hf_tok})

# 10 diverse non-Qwen2.5 ungated candidates (especially shallow/wide-FFN & distinct lineages)
SCREEN_CANDIDATES = [
    {"key": "gemma1_7b", "model_id": "unsloth/gemma-7b", "prepend_bos": True, "attn_impl": "sdpa"},
    {"key": "gemma2_2b", "model_id": "unsloth/gemma-2-2b", "prepend_bos": True, "attn_impl": "eager"},
    {"key": "deepseek_7b", "model_id": "deepseek-ai/deepseek-llm-7b-base", "prepend_bos": False, "attn_impl": "sdpa"},
    {"key": "granite31_8b", "model_id": "ibm-granite/granite-3.1-8b-base", "prepend_bos": False, "attn_impl": "sdpa"},
    {"key": "olmo1_7b", "model_id": "allenai/OLMo-7B-0724-hf", "prepend_bos": False, "attn_impl": "sdpa"},
    {"key": "falcon3_10b", "model_id": "tiiuae/Falcon3-10B-Base", "prepend_bos": False, "attn_impl": "sdpa"},
    {"key": "falcon3_3b", "model_id": "tiiuae/Falcon3-3B-Base", "prepend_bos": False, "attn_impl": "sdpa"},
    {"key": "llama32_3b", "model_id": "unsloth/Llama-3.2-3B", "prepend_bos": False, "attn_impl": "sdpa"},
    {"key": "smollm2_1p7b", "model_id": "HuggingFaceTB/SmolLM2-1.7B", "prepend_bos": False, "attn_impl": "sdpa"},
    {"key": "mistral_nemo_12b", "model_id": "unsloth/Mistral-Nemo-Base-2407", "prepend_bos": False, "attn_impl": "sdpa"},
]


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _bands_for(L):
    import numpy as np
    dep = np.arange(L) / (L - 1)
    return {
        "early": [i for i in range(L) if dep[i] < 0.2],
        "mid": [i for i in range(L) if 0.2 <= dep[i] < 0.6],
        "late": [i for i in range(L) if dep[i] >= 0.6],
    }


def _bands_thirds(L):
    t1, t2 = L // 3, (2 * L) // 3
    return {
        "early": list(range(0, t1)),
        "mid": list(range(t1, t2)),
        "late": list(range(t2, L)),
    }


def _c4_windows(tok, n, T, seed, split="train", prepend_bos=False):
    import torch
    from datasets import load_dataset
    f = "en/c4-train.00000-of-01024.json.gz" if split == "train" else "en/c4-validation.00000-of-00008.json.gz"
    c4 = load_dataset("allenai/c4", data_files={split: f}, split=split)
    rng = random.Random(seed)
    bos = tok.bos_token_id if (prepend_bos and tok.bos_token_id is not None) else None
    out = []
    while len(out) < n:
        i = rng.randint(0, len(c4) - 1)
        enc = tok(c4[i]["text"], return_tensors="pt").input_ids
        if enc.shape[1] <= T:
            continue
        s = rng.randint(0, enc.shape[1] - T - 1)
        win = enc[:, s : s + T].clone()
        if bos is not None:
            win[:, 0] = bos
        out.append(win)
    return torch.cat(out, 0)


def _clear_hf_cache():
    hub = os.path.expanduser("~/.cache/huggingface/hub")
    if os.path.exists(hub):
        for entry in os.listdir(hub):
            if entry.startswith("models--"):
                shutil.rmtree(os.path.join(hub, entry), ignore_errors=True)


def _measure_dense_bi_and_mlp(model, layers, c4_sub):
    import numpy as np
    import torch
    import torch.nn.functional as F

    L = len(layers)
    bi_c4 = np.zeros(L, dtype=np.float64)
    mlp_rel = np.zeros(L, dtype=np.float64)
    attn_rel = np.zeros(L, dtype=np.float64)

    n_batches = 0
    with torch.no_grad():
        for b in range(0, c4_sub.shape[0], 2):
            ids = c4_sub[b : b + 2].cuda()
            n_batches += 1
            store_in = {}
            store_out = {}
            store_mlp = {}
            store_attn = {}
            hdls = []

            for l in range(L):
                layer = layers[l]

                def mk_layer_hook(idx):
                    def _hk(mod, inp, out):
                        h_in = inp[0]
                        h_out = out[0] if isinstance(out, (tuple, list)) else out
                        store_in[idx] = h_in.detach().float()
                        store_out[idx] = h_out.detach().float()
                    return _hk

                hdls.append(layer.register_forward_hook(mk_layer_hook(l)))
                if hasattr(layer, "mlp"):
                    def mk_sub(dct, idx):
                        def _hk(mod, inp, out):
                            t = out[0] if isinstance(out, (tuple, list)) else out
                            dct[idx] = t.detach().float().norm(dim=-1).mean().item()
                        return _hk
                    hdls.append(layer.mlp.register_forward_hook(mk_sub(store_mlp, l)))
                if hasattr(layer, "self_attn"):
                    def mk_sub_a(dct, idx):
                        def _hk(mod, inp, out):
                            t = out[0] if isinstance(out, (tuple, list)) else out
                            dct[idx] = t.detach().float().norm(dim=-1).mean().item()
                        return _hk
                    hdls.append(layer.self_attn.register_forward_hook(mk_sub_a(store_attn, l)))

            _ = model(ids, use_cache=False)
            for h in hdls:
                h.remove()

            for l in range(L):
                hi = store_in[l]
                ho = store_out[l]
                bi_c4[l] += (1.0 - F.cosine_similarity(hi, ho, dim=-1)).mean().item()
                h_norm = hi.norm(dim=-1).mean().item() + 1e-8
                if l in store_mlp:
                    mlp_rel[l] += store_mlp[l] / h_norm
                if l in store_attn:
                    attn_rel[l] += store_attn[l] / h_norm
            del store_in, store_out, store_mlp, store_attn, ids

    bi_c4 /= n_batches
    mlp_rel /= n_batches
    attn_rel /= n_batches
    return bi_c4, mlp_rel, attn_rel


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    memory=65536,
    cpu=8,
    secrets=[hf_secret],
)
def screen_bi_med(start_idx: int = 0) -> dict:
    import numpy as np
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    results = []
    for cand in SCREEN_CANDIDATES[start_idx:]:
        key = cand["key"]
        mid = cand["model_id"]
        prepend_bos = cand["prepend_bos"]
        attn_impl = cand["attn_impl"]
        tc = time.time()
        try:
            _log(f"=== Screening {key} ({mid}) ===")
            tok = AutoTokenizer.from_pretrained(mid)
            model = AutoModelForCausalLM.from_pretrained(
                mid, torch_dtype=torch.bfloat16, attn_implementation=attn_impl
            ).cuda()
            model.eval()
            model.config.use_cache = False
            layers = model.model.layers
            L = len(layers)
            d = int(model.config.hidden_size)
            d_ff = int(getattr(model.config, "intermediate_size", 0) or 0)
            c4_sub = _c4_windows(tok, 16, 512, seed=777, split="train", prepend_bos=prepend_bos)
            bi_c4, mlp_rel, attn_rel = _measure_dense_bi_and_mlp(model, layers, c4_sub)

            b20 = _bands_for(L)
            b33 = _bands_thirds(L)
            bi_med_20 = float(np.median(bi_c4[b20["mid"]]) / max(np.median(bi_c4[b20["late"]]), 1e-12))
            bi_mean_20 = float(np.mean(bi_c4[b20["mid"]]) / max(np.mean(bi_c4[b20["late"]]), 1e-12))
            bi_med_33 = float(np.median(bi_c4[b33["mid"]]) / max(np.median(bi_c4[b33["late"]]), 1e-12))
            bi_mean_33 = float(np.mean(bi_c4[b33["mid"]]) / max(np.mean(bi_c4[b33["late"]]), 1e-12))
            mlp_ratio_20 = float(np.mean(mlp_rel[b20["mid"]]) / max(np.mean(mlp_rel[b20["late"]]), 1e-12))

            row = {
                "key": key,
                "model_id": mid,
                "prepend_bos": prepend_bos,
                "attn_impl": attn_impl,
                "L": L,
                "d_model": d,
                "d_ff": d_ff,
                "ffn_ratio": d_ff / max(d, 1),
                "bi_med_2040": bi_med_20,
                "bi_mean_2040": bi_mean_20,
                "bi_med_thirds": bi_med_33,
                "bi_mean_thirds": bi_mean_33,
                "mlp_rel_2040": mlp_ratio_20,
                "pred_bi_med": "late" if bi_med_20 < 1.0 else "mid",
                "bi_c4": bi_c4.tolist(),
                "mlp_rel": mlp_rel.tolist(),
                "attn_rel": attn_rel.tolist(),
                "time_s": time.time() - tc,
            }
            results.append(row)
            _log(
                f"  [{key:16s}] L={L:2d} d_ff/d={d_ff/max(d,1):.2f}x | "
                f"BI_med(20/40)={bi_med_20:.3f}x BI_mean={bi_mean_20:.3f}x | "
                f"BI_med(1/3)={bi_med_33:.3f}x | MLP_rel={mlp_ratio_20:.2f}x -> {row['pred_bi_med'].upper()}"
            )
            del model, tok, c4_sub
            gc.collect()
            torch.cuda.empty_cache()
            _clear_hf_cache()
        except Exception as e:
            _log(f"  [ERROR {key}]: {e}")
            results.append({"key": key, "model_id": mid, "error": str(e)})
            gc.collect()
            torch.cuda.empty_cache()
            _clear_hf_cache()

    ok_rows = sorted([r for r in results if "bi_med_2040" in r], key=lambda x: x["bi_med_2040"])
    _log("=== RANKED BI_med (lowest first -> late-band candidates!) ===")
    for r in ok_rows:
        _log(
            f"  {r['key']:16s} | L={r['L']:2d} | ffn={r['ffn_ratio']:.2f}x | "
            f"BI_med={r['bi_med_2040']:.3f}x | BI_mean={r['bi_mean_2040']:.3f}x | "
            f"BI_med_1/3={r['bi_med_thirds']:.3f}x | pred={r['pred_bi_med'].upper()}"
        )

    out = {"experiment": "acl_late_band_screen", "results": results, "ranked": [r["key"] for r in ok_rows], "total_time_s": time.time() - t0}
    lp = "/tmp/late_band_screen.json"
    with open(lp, "w") as f:
        json.dump(out, f, indent=2)
    HfApi(token=os.environ.get("UPLOAD_HF_TOKEN") or None).upload_file(
        path_or_fileobj=lp,
        path_in_repo="acl_late_band/late_band_screen.json",
        repo_id=HF_REPO,
        repo_type="dataset",
        commit_message="Upload ACL late-band BI_med screen",
    )
    return out


def _task_examples(n_per=128, seed=0):
    from datasets import load_dataset
    rng = random.Random(seed)
    ex = []
    d = load_dataset("tau/commonsense_qa", split="train")
    for i in rng.sample(range(len(d)), n_per):
        r = d[i]
        ex.append(("commonsense_qa", f"Question: {r['question']}\nAnswer:", r["choices"]["text"], r["choices"]["label"].index(r["answerKey"])))
    d = load_dataset("allenai/sciq", split="train")
    for i in rng.sample(range(len(d)), n_per):
        r = d[i]
        opts = [r["distractor1"], r["distractor2"], r["distractor3"], r["correct_answer"]]
        perm = list(range(4))
        rng.shuffle(perm)
        ex.append(("sciq", f"{r['support'].strip()}\nQuestion: {r['question']}\nAnswer:", [opts[j] for j in perm], perm.index(3)))
    d = load_dataset("allenai/qasc", split="train")
    for i in rng.sample(range(len(d)), n_per):
        r = d[i]
        ex.append(("qasc", f"Question: {r['question']}\nAnswer:", r["choices"]["text"], r["choices"]["label"].index(r["answerKey"])))
    d = load_dataset("ehovy/race", "middle", split="train")
    for i in rng.sample(range(len(d)), n_per):
        r = d[i]
        opts = r["options"] if isinstance(r["options"], list) else ast.literal_eval(r["options"])
        ex.append(("race", f"Article: {r['article'].strip()}\nQuestion: {r['question']}\nAnswer:", opts, "ABCD".index(r["answer"])))
    return ex


def _encode_task_examples(tok, ex):
    out = []
    for src, ctx, opts, gold in ex:
        c = tok(ctx, add_special_tokens=True).input_ids[-512:]
        o_ids = [tok(f" {o.strip()}", add_special_tokens=False).input_ids[:64] or [tok.eos_token_id] for o in opts]
        out.append((c, o_ids, gold, len(o_ids), src))
    return out


def _eval_task_mcqa(model, head_fn, enc):
    import numpy as np
    import torch
    import torch.nn.functional as F

    corr = 0
    opt_stds = []
    margins = []
    with torch.no_grad():
        for c, o_ids, gold, _, _ in enc:
            scores = []
            for o in o_ids:
                seq = torch.tensor([c + o], dtype=torch.long, device="cuda")
                h = model.model(seq, use_cache=False).last_hidden_state[:, len(c) - 1 : -1]
                lg = head_fn(h)
                lp = F.log_softmax(lg, dim=-1)
                tg = torch.tensor(o, dtype=torch.long, device="cuda").view(1, -1, 1)
                scores.append(lp.gather(-1, tg).sum().item() / max(len(o), 1))
            s = np.asarray(scores, dtype=np.float64)
            pred = int(np.argmax(s))
            corr += int(pred == gold)
            opt_stds.append(float(np.std(s)))
            top_other = float(np.max(np.delete(s, gold)))
            margins.append(float(s[gold] - top_other))
    return {"acc": float(corr / len(enc)), "opt_std": float(np.mean(opt_stds)), "margin": float(np.mean(margins))}


def _eval_boolq(model, tok, head_fn, bq_data, bs=16):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import roc_auc_score

    y_ids = tok(" yes", add_special_tokens=False).input_ids
    n_ids = tok(" no", add_special_tokens=False).input_ids
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    diffs, labels = [], []
    with torch.no_grad():
        if len(y_ids) == 1 and len(n_ids) == 1:
            yi, ni = y_ids[0], n_ids[0]
            for b in range(0, len(bq_data), bs):
                batch = bq_data[b : b + bs]
                encs = [tok(p, add_special_tokens=True).input_ids[-512:] for p, _ in batch]
                m = max(len(e) for e in encs)
                ids = torch.full((len(batch), m), pad, dtype=torch.long)
                am = torch.zeros((len(batch), m), dtype=torch.long)
                lens = []
                for j, e in enumerate(encs):
                    ids[j, : len(e)] = torch.tensor(e)
                    am[j, : len(e)] = 1
                    lens.append(len(e) - 1)
                h = model.model(ids.cuda(), attention_mask=am.cuda(), use_cache=False).last_hidden_state
                last = h[torch.arange(len(batch), device="cuda"), torch.tensor(lens, device="cuda")]
                lp = F.log_softmax(head_fn(last), dim=-1)
                diffs.extend((lp[:, yi] - lp[:, ni]).cpu().tolist())
                labels.extend([y for _, y in batch])
        else:
            for p, y in bq_data:
                c = tok(p, add_special_tokens=True).input_ids[-512:]
                sv = []
                for opt in (y_ids, n_ids):
                    seq = torch.tensor([c + opt], dtype=torch.long, device="cuda")
                    h = model.model(seq, use_cache=False).last_hidden_state[:, len(c) - 1 : -1]
                    lp = F.log_softmax(head_fn(h), dim=-1)
                    tg = torch.tensor(opt, device="cuda").view(1, -1, 1)
                    sv.append(lp.gather(-1, tg).sum().item())
                diffs.append(sv[0] - sv[1])
                labels.append(y)
    diffs = np.asarray(diffs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    return {"raw_acc": float(np.mean((diffs > 0) == labels) * 100.0), "roc_auc": float(roc_auc_score(labels, diffs))}


def _eval_mmlu_1425(model, tok, head_fn, items, bs=24):
    import torch
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    opt_ids = [tok(f" {c}", add_special_tokens=False).input_ids[0] for c in ("A", "B", "C", "D")]
    corr = 0
    with torch.no_grad():
        for b in range(0, len(items), bs):
            batch = items[b : b + bs]
            encs = [tok(p, add_special_tokens=True).input_ids[-1024:] for p, _ in batch]
            m = max(len(e) for e in encs)
            ids = torch.full((len(batch), m), pad, dtype=torch.long)
            am = torch.zeros((len(batch), m), dtype=torch.long)
            lens = []
            for j, e in enumerate(encs):
                ids[j, : len(e)] = torch.tensor(e)
                am[j, : len(e)] = 1
                lens.append(len(e) - 1)
            h = model.model(ids.cuda(), attention_mask=am.cuda(), use_cache=False).last_hidden_state
            last = h[torch.arange(len(batch), device="cuda"), torch.tensor(lens, device="cuda")]
            preds = head_fn(last)[:, opt_ids].argmax(dim=-1).cpu().tolist()
            corr += sum(int(p == a) for p, (_, a) in zip(preds, batch))
    return 100.0 * corr / len(items)


def _eval_rte(model, tok, head_fn, rte_items, bs=24):
    import torch
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    t_id = tok(" True", add_special_tokens=False).input_ids[0]
    f_id = tok(" False", add_special_tokens=False).input_ids[0]
    corr = 0
    with torch.no_grad():
        for b in range(0, len(rte_items), bs):
            batch = rte_items[b : b + bs]
            encs = [tok(p, add_special_tokens=True).input_ids[-512:] for p, _ in batch]
            m = max(len(e) for e in encs)
            ids = torch.full((len(batch), m), pad, dtype=torch.long)
            am = torch.zeros((len(batch), m), dtype=torch.long)
            lens = []
            for j, e in enumerate(encs):
                ids[j, : len(e)] = torch.tensor(e)
                am[j, : len(e)] = 1
                lens.append(len(e) - 1)
            h = model.model(ids.cuda(), attention_mask=am.cuda(), use_cache=False).last_hidden_state
            last = h[torch.arange(len(batch), device="cuda"), torch.tensor(lens, device="cuda")]
            lg = head_fn(last)[:, [t_id, f_id]]
            preds = lg.argmax(dim=-1).cpu().tolist()  # 0=True (entailment=0), 1=False (not_entailment=1)
            corr += sum(int(p == a) for p, (_, a) in zip(preds, batch))
    return 100.0 * corr / len(rte_items)


def _compress_wanda_sequential(model, layers, calib, sparsity):
    import torch
    import torch.nn as nn

    L = len(layers)
    store = {}

    class Caught(Exception):
        pass

    def pre(mod, args, kwargs):
        store["h"] = args[0] if args else kwargs.pop("hidden_states")
        store["args"] = args[1:]
        store["kwargs"] = dict(kwargs)
        raise Caught

    # Collect initial hidden states in chunks of 4 to stay low-VRAM
    inps = []
    ctx_args, ctx_kwargs = None, None
    with torch.no_grad():
        for b in range(0, calib.shape[0], 4):
            store.clear()
            hdl = layers[0].register_forward_pre_hook(pre, with_kwargs=True)
            try:
                model(calib[b : b + 4].cuda(), use_cache=False)
            except Caught:
                pass
            hdl.remove()
            inps.append(store["h"].detach().cpu())
            if ctx_args is None:
                ctx_args = tuple(a.detach().cpu() if torch.is_tensor(a) else a for a in store["args"])
                ctx_kwargs = {}
                for k, v in store["kwargs"].items():
                    if k == "hidden_states":
                        continue
                    if torch.is_tensor(v):
                        ctx_kwargs[k] = v.detach().cpu()
                    elif isinstance(v, tuple):
                        ctx_kwargs[k] = tuple(x.detach().cpu() if torch.is_tensor(x) else x for x in v)
                    else:
                        ctx_kwargs[k] = v
                ctx_kwargs["use_cache"] = False

    def _move(obj):
        if torch.is_tensor(obj):
            return obj.cuda()
        if isinstance(obj, tuple):
            return tuple(_move(x) for x in obj)
        return obj

    def _call_layer(layer, h_gpu):
        kw = {k: _move(v) for k, v in ctx_kwargs.items()}
        ar = tuple(_move(a) for a in ctx_args)
        out = layer(h_gpu, *ar, **kw)
        return out[0] if isinstance(out, (tuple, list)) else out

    for l in range(L):
        layer = layers[l]
        linears = [(n, m) for n, m in layer.named_modules() if isinstance(m, nn.Linear)]
        sq_norms = {n: torch.zeros(m.in_features, dtype=torch.float64, device="cuda") for n, m in linears}
        cnts = {n: 0 for n, _ in linears}

        def mk_hk(name):
            def _hk(mod, inp, out):
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                sq_norms[name] += x.pow(2).sum(dim=0).double()
                cnts[name] += x.shape[0]
            return _hk

        hdls = [m.register_forward_hook(mk_hk(n)) for n, m in linears]
        with torch.no_grad():
            for chunk in inps:
                _ = _call_layer(layer, chunk.cuda())
        for h in hdls:
            h.remove()

        with torch.no_grad():
            for n, m in linears:
                scaler = (sq_norms[n] / max(cnts[n], 1)).sqrt().float().unsqueeze(0)
                W = m.weight.data
                metric = W.float().abs() * scaler
                k = int(W.shape[1] * sparsity)
                if k > 0:
                    _, idx = torch.topk(metric, k, dim=1, largest=False)
                    W.scatter_(1, idx, 0.0)

        new_inps = []
        with torch.no_grad():
            for chunk in inps:
                out = _call_layer(layer, chunk.cuda())
                new_inps.append(out.detach().cpu())
        inps = new_inps
        del sq_norms
        torch.cuda.empty_cache()


@app.function(
    image=image,
    gpu="H100",
    timeout=7200,
    memory=131072,
    cpu=8,
    secrets=[hf_secret],
)
def confirm_late_band(key: str, model_id: str, prepend_bos: bool = False, attn_impl: str = "sdpa") -> dict:
    import numpy as np
    import torch
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    _log(f"=== Confirming {key} ({model_id}) via 70% WANDA + 60% WANDA format split ===")
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation=attn_impl
    ).cuda()
    model.eval()
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    layers = model.model.layers
    L = len(layers)
    softcap = getattr(model.config, "final_logit_softcapping", None)

    def head_fn(h):
        lg = model.lm_head(h).float()
        if softcap is not None and softcap > 0:
            lg = torch.tanh(lg / softcap) * softcap
        return lg

    dense_sd = [{n: p.detach().to("cpu", copy=True) for n, p in l.named_parameters()} for l in layers]

    def restore_dense():
        for i, l in enumerate(layers):
            for n, p in l.named_parameters():
                p.data.copy_(dense_sd[i][n], non_blocking=True)
        torch.cuda.synchronize()

    def load_blocks(blks, sd):
        for i in blks:
            for n, p in layers[i].named_parameters():
                p.data.copy_(sd[i][n], non_blocking=True)
        torch.cuda.synchronize()

    def snap():
        return [{n: p.detach().to("cpu", copy=True) for n, p in l.named_parameters()} for l in layers]

    bands20 = _bands_for(L)
    bands33 = _bands_thirds(L)
    calib = _c4_windows(tok, 128, 2048, seed=0, split="train", prepend_bos=prepend_bos)
    sel = _c4_windows(tok, 16, 512, seed=777, split="train", prepend_bos=prepend_bos)
    bi_c4, mlp_rel, _ = _measure_dense_bi_and_mlp(model, layers, sel)
    bi_med_20 = float(np.median(bi_c4[bands20["mid"]]) / max(np.median(bi_c4[bands20["late"]]), 1e-12))
    bi_mean_20 = float(np.mean(bi_c4[bands20["mid"]]) / max(np.mean(bi_c4[bands20["late"]]), 1e-12))
    mlp_ratio_20 = float(np.mean(mlp_rel[bands20["mid"]]) / max(np.mean(mlp_rel[bands20["late"]]), 1e-12))
    _log(f"[{key}] L={L} | BI_med={bi_med_20:.3f}x BI_mean={bi_mean_20:.3f}x MLP_rel={mlp_ratio_20:.2f}x")

    enc = _encode_task_examples(tok, _task_examples(128, seed=0))
    bq_ds = load_dataset("google/boolq", split="validation")
    rng = random.Random(0)
    bq_idx = sorted(rng.sample(range(len(bq_ds)), 1000))
    bq_data = [(f"{bq_ds[i]['passage']}\nQuestion: {bq_ds[i]['question']}?\nAnswer:", int(bool(bq_ds[i]["answer"]))) for i in bq_idx]

    mmlu_ds = load_dataset("cais/mmlu", "all", split="test")
    counts, mmlu_1425 = {}, []
    for r in mmlu_ds:
        s = r["subject"]
        if counts.get(s, 0) >= 25:
            continue
        counts[s] = counts.get(s, 0) + 1
        ch = r["choices"]
        p = f"The following are multiple choice questions (with answers) about {s.replace('_', ' ')}.\n\n{r['question'].strip()}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:"
        mmlu_1425.append((p, int(r["answer"])))

    rte_ds = load_dataset("nyu-mll/glue", "rte", split="validation")
    rte_items = [(f"{r['sentence1']}\nQuestion: {r['sentence2']} True or False?\nAnswer:", int(r["label"])) for r in rte_ds]

    # Dense evals
    dense_mcqa = _eval_task_mcqa(model, head_fn, enc)
    dense_bq = _eval_boolq(model, tok, head_fn, bq_data)
    dense_mmlu = _eval_mmlu_1425(model, tok, head_fn, mmlu_1425)
    dense_rte = _eval_rte(model, tok, head_fn, rte_items)
    _log(f"[{key} DENSE] MCQA={dense_mcqa['acc']*100:.2f}% | BoolQ auc={dense_bq['roc_auc']:.3f} | MMLU={dense_mmlu:.2f}% | RTE={dense_rte:.2f}%")

    # 1) 70% WANDA joint restoration (both 20/40/40 exact Table 3 AND equal-third check!)
    _compress_wanda_sequential(model, layers, calib, 0.70)
    p70_sd = snap()
    w70_2040 = {}
    for cond, blks in [("base", []), ("early", bands20["early"]), ("mid", bands20["mid"]), ("late", bands20["late"])]:
        if blks:
            load_blocks(blks, dense_sd)
        mc = _eval_task_mcqa(model, head_fn, enc)
        bq = _eval_boolq(model, tok, head_fn, bq_data)
        w70_2040[cond] = {"blocks": blks, "mcqa": mc, "boolq": bq}
        if blks:
            load_blocks(blks, p70_sd)
        _log(f"  [w70 20/40 {cond:5s}] MCQA={mc['acc']*100:5.2f}% | BoolQ raw={bq['raw_acc']:5.1f}% auc={bq['roc_auc']:.3f}")

    w70_thirds = {"base": w70_2040["base"]}
    for cond in ("early", "mid", "late"):
        blks = bands33[cond]
        load_blocks(blks, dense_sd)
        mc = _eval_task_mcqa(model, head_fn, enc)
        bq = _eval_boolq(model, tok, head_fn, bq_data)
        w70_thirds[cond] = {"blocks": blks, "mcqa": mc, "boolq": bq}
        load_blocks(blks, p70_sd)
        _log(f"  [w70 1/3   {cond:5s}] MCQA={mc['acc']*100:5.2f}% | BoolQ raw={bq['raw_acc']:5.1f}% auc={bq['roc_auc']:.3f}")
    del p70_sd

    # 2) 60% WANDA format-split check (MCQA, BoolQ, MMLU-1425, RTE on 20/40/40)
    restore_dense()
    _compress_wanda_sequential(model, layers, calib, 0.60)
    p60_sd = snap()
    w60_2040 = {}
    for cond, blks in [("base", []), ("early", bands20["early"]), ("mid", bands20["mid"]), ("late", bands20["late"])]:
        if blks:
            load_blocks(blks, dense_sd)
        mc = _eval_task_mcqa(model, head_fn, enc)
        bq = _eval_boolq(model, tok, head_fn, bq_data)
        mm = _eval_mmlu_1425(model, tok, head_fn, mmlu_1425)
        rt = _eval_rte(model, tok, head_fn, rte_items)
        w60_2040[cond] = {"blocks": blks, "mcqa": mc, "boolq": bq, "mmlu_1425": mm, "rte": rt}
        if blks:
            load_blocks(blks, p60_sd)
        _log(f"  [w60 20/40 {cond:5s}] MCQA={mc['acc']*100:5.2f}% | BoolQ auc={bq['roc_auc']:.3f} | MMLU={mm:5.2f}% | RTE={rt:5.2f}%")

    b0 = w70_2040["base"]["mcqa"]["acc"] * 100.0
    gains20 = {c: w70_2040[c]["mcqa"]["acc"] * 100.0 - b0 for c in ("early", "mid", "late")}
    gains33 = {c: w70_thirds[c]["mcqa"]["acc"] * 100.0 - b0 for c in ("early", "mid", "late")}
    win20 = max(gains20, key=gains20.get)
    win33 = max(gains33, key=gains33.get)
    _log(f">>> CONFIRMED [{key}]: w70 20/40 E/M/L = {gains20['early']:+.1f}/{gains20['mid']:+.1f}/{gains20['late']:+.1f} pp (winner={win20.upper()}) | 1/3 E/M/L = {gains33['early']:+.1f}/{gains33['mid']:+.1f}/{gains33['late']:+.1f} pp (winner={win33.upper()})")

    out = {
        "experiment": "acl_late_band_confirm",
        "key": key,
        "model_id": model_id,
        "L": L,
        "prepend_bos": prepend_bos,
        "bi_med_2040": bi_med_20,
        "bi_mean_2040": bi_mean_20,
        "mlp_rel_2040": mlp_ratio_20,
        "bi_c4": bi_c4.tolist(),
        "dense": {"mcqa": dense_mcqa, "boolq": dense_bq, "mmlu_1425": dense_mmlu, "rte": dense_rte},
        "w70_2040": w70_2040,
        "w70_thirds": w70_thirds,
        "w60_2040": w60_2040,
        "w70_gains_2040": gains20,
        "w70_gains_thirds": gains33,
        "winner_2040": win20,
        "winner_thirds": win33,
        "total_time_s": time.time() - t0,
    }
    fname = f"confirm_{key}.json"
    lp = f"/tmp/{fname}"
    with open(lp, "w") as f:
        json.dump(out, f, indent=2)
    HfApi(token=os.environ.get("UPLOAD_HF_TOKEN") or None).upload_file(
        path_or_fileobj=lp,
        path_in_repo=f"acl_late_band/{fname}",
        repo_id=HF_REPO,
        repo_type="dataset",
        commit_message=f"Upload ACL late-band confirmation {fname}",
    )
    return out


@app.local_entrypoint()
def main(mode: str = "screen", key: str = "gemma1_7b", model_id: str = "unsloth/gemma-7b", prepend_bos: bool = True, attn_impl: str = "sdpa", start_idx: int = 0):
    out_dir = "restoration/colab/results/acl_late_band"
    os.makedirs(out_dir, exist_ok=True)
    if mode == "screen":
        res = screen_bi_med.remote(start_idx)
        p = os.path.join(out_dir, f"late_band_screen_from{start_idx}.json" if start_idx > 0 else "late_band_screen.json")
    else:
        res = confirm_late_band.remote(key, model_id, prepend_bos, attn_impl)
        p = os.path.join(out_dir, f"confirm_{key}.json")
    with open(p, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[LOCAL] Saved {p}", flush=True)
