"""Push the two prospective-band kernels as soon as Kaggle GPU slots free up, poll them, download outputs."""
import subprocess, time, os, sys, json
K = "/home/seqaeon/.local/bin/kaggle"; U = "pearsejim01"
B = "/home/seqaeon/Downloads/NonCanonicalEfficiency/restoration/kaggle/build"
O = "/home/seqaeon/Downloads/NonCanonicalEfficiency/restoration/colab/results/kaggle_acl"
slugs = sys.argv[1:] or ["acl-kag-prosp-llama32-3b", "acl-kag-prosp-smollm2"]
def kag(*a):
    r = subprocess.run([K, *a], capture_output=True, text=True)
    return "\n".join(l for l in (r.stdout + r.stderr).splitlines() if "outdated" not in l)
def status(s):
    out = kag("kernels", "status", f"{U}/{s}")
    for l in out.splitlines():
        if "has status" in l:
            for w in ("COMPLETE", "ERROR", "CANCEL", "RUNNING", "QUEUED"):
                if w in l.upper(): return w
    return "MISSING" if ("Cannot access" in out or "404" in out) else "UNKNOWN"
def log(m): print(time.strftime("%H:%M:%S"), m, flush=True)
state = {}; qsince = {}
for s in slugs:  # resume: never re-push a kernel that is already queued, running or finished
    st0 = status(s)
    state[s] = "PUSHED" if st0 in ("QUEUED", "RUNNING", "COMPLETE", "ERROR", "CANCEL") else "PENDING"
    qsince[s] = time.time(); log(f"{s}: resume status {st0} -> {state[s]}")
t0 = time.time()
while time.time() - t0 < 14 * 3600:
    for s in slugs:
        if state[s] in ("DONE",): continue
        if state[s] == "PENDING":
            pf = f"{B}/{s}/preflight.json"
            if not os.path.exists(pf):
                log(f"{s}: BLOCKED, no preflight.json (memory estimate required before any push)"); state[s] = "DONE"; continue
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import mem_preflight
            est = mem_preflight.estimate(json.load(open(pf)))
            if not est["ok"]:
                log(f"{s}: BLOCKED by memory preflight: {est}"); state[s] = "DONE"; continue
            log(f"{s}: preflight ok, worst {est['worst_phase']} {est['worst_gb']} GB / cap {est['cap_gb']} GB")
            out = kag("kernels", "push", "-p", f"{B}/{s}", "--accelerator", "NvidiaTeslaT4")
            if "Maximum batch GPU session" in out or "error" in out.lower():
                log(f"{s}: push blocked ({out.splitlines()[-1][:90]})"); continue
            log(f"{s}: pushed: {out.splitlines()[-1][:120]}"); state[s] = "PUSHED"; qsince[s] = time.time(); continue
        st = status(s)
        if st == "QUEUED" and time.time() - qsince.get(s, time.time()) > 300:
            log(f"{s}: queued >5 min, delete + re-push"); kag("kernels", "delete", "-y", f"{U}/{s}"); time.sleep(20); state[s] = "PENDING"; continue
        if st != "QUEUED": qsince[s] = time.time()
        if st in ("COMPLETE", "ERROR", "CANCEL"):
            od = f"{O}/{s}"; os.makedirs(od, exist_ok=True)
            kag("kernels", "output", f"{U}/{s}", "-p", od, "-o")
            log(f"{s}: {st}, outputs -> {od}"); state[s] = "DONE"
        else:
            log(f"{s}: {st}")
    if all(v == "DONE" for v in state.values()): log("ALL DONE"); break
    time.sleep(60)
