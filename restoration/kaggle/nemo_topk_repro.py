"""Fast repro of the NeMo-12B WANDA failure on Kaggle T4: exact layer shapes, same GPU memory pressure,
synchronous CUDA errors. Stage A is synthetic (no model); stage B loads the model and prunes 2 real layers
only if stage A passes everything."""
import os, sys, time, json, subprocess, traceback
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
OUT = "/kaggle/working/results"; os.makedirs(OUT, exist_ok=True)
LOGF = open(f"{OUT}/log.txt", "a")
def log(m):
    s = f"[{time.strftime('%H:%M:%S')}] {m}"; print(s, flush=True); LOGF.write(s + "\n"); LOGF.flush()
import torch
log(f"torch {torch.__version__} cuda {torch.version.cuda} gpus {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}")
res = {}
# NeMo-12B linear shapes [out, in] and k = int(in * 0.7)
shapes = {"q_proj": (4096, 5120), "k_proj": (1024, 5120), "o_proj": (5120, 4096), "gate_proj": (14336, 5120), "down_proj": (5120, 14336)}
def trial(name, fn):
    try:
        fn(); torch.cuda.synchronize(); res[name] = "ok"; log(f"  OK   {name}")
    except Exception as e:
        res[name] = f"FAIL {type(e).__name__}: {str(e).splitlines()[0][:160]}"; log(f"  FAIL {name}: {res[name]}")
        log(traceback.format_exc()[-1500:])
        return False
    return True
# memory pressure like the real run: 12.25 GB resident on cuda:0
filler = torch.empty(int(12.25e9 // 2), dtype=torch.float16, device="cuda:0")
log(f"filler allocated, free={torch.cuda.mem_get_info(0)[0]/1e9:.2f} GB")
ok_all = True
for nm, (o, i) in shapes.items():
    k = int(i * 0.7)
    W = torch.randn(o, i, dtype=torch.float16, device="cuda:0"); sc = torch.rand(1, i, device="cuda:0")
    for rows in (512, 128):
        def f_topk(W=W, sc=sc, rows=rows, k=k):
            for r0 in range(0, W.shape[0], rows):
                Wr = W[r0:r0 + rows]
                _, idx = torch.topk(Wr.float().abs() * sc, k, dim=1, largest=False)
                Wr.scatter_(1, idx, 0.0)
        ok_all &= trial(f"topk {nm} {o}x{i} k={k} rows={rows}", f_topk)
        if not ok_all:
            break
    def f_argsort(W=W, sc=sc, k=k):
        for r0 in range(0, W.shape[0], 512):
            Wr = W[r0:r0 + 512]
            idx = torch.argsort(Wr.float().abs() * sc, dim=1)[:, :k]
            Wr.scatter_(1, idx, 0.0)
    trial(f"argsort {nm} {o}x{i} k={k}", f_argsort)
    def f_cpu(W=W, sc=sc, k=k):
        Wc = W.cpu().float().abs() * sc.cpu()
        _, idx = torch.topk(Wc, k, dim=1, largest=False)
    trial(f"cpu-topk {nm}", f_cpu)
    del W
    if not ok_all:
        break
json.dump(res, open(f"{OUT}/repro.json", "w"), indent=1)
log(f"STAGE A done: {'all GPU topk ok' if ok_all else 'GPU topk FAILS'}")
