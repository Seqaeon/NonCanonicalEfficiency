"""Generate publication-grade Path B figures matching fig_depth.py / fig_conversion.py style:
  1. paper/fig_crossfamily.{pdf,png}:
       Panel A: Zero-pruning BI_med vs MLP_rel separation across all 9 (or 10 w/ gemma2) models
       Panel B: Dense layerwise BI_c4 depth profiles highlighting Qwen2.5 -> Qwen3 flip, OLMo-2, Phi-3.5 spike
  2. paper/fig_boolq_tasks.{pdf,png}:
       Panel A: 5-model BoolQ W60% ROC-AUC & Raw vs Oracle accuracy (Mistral inversion + Qwen base->instruct shift)
       Panel B: W60% task-format dissociation on Llama-3.1-8B vs Qwen2.5-7B-Instruct across 4 task formats
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES = "restoration/colab/results"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COL_E, COL_M, COL_L = "#6250d6", "#2a78d6", "#eb6834"
COL_TEAL = "#1baf7a"

plt.rcParams.update({
    "font.size": 7.5,
    "font.family": "serif",
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
})


def load_b2_models():
    specs = [
        ("llama", "Llama-3.1-8B", f"{RES}/pilot1_llama.json"),
        ("mistral", "Mistral-7B", f"{RES}/pilot1_mistral.json"),
        ("phi35", "Phi-3.5-mini", f"{RES}/pathb_b2_phi35.json"),
        ("yi", "Yi-1.5-6B", f"{RES}/pilot1_yi.json"),
        ("qwen3", "Qwen3-8B", f"{RES}/pathb_b2_qwen3.json"),
        ("olmo2", "OLMo-2-7B", f"{RES}/pathb_b2_olmo2.json"),
        ("qwen", "Qwen2.5-7B", f"{RES}/pilot1_qwen.json"),
        ("qwen_base", "Qwen2.5 (base)", f"{RES}/pilot1_qwen_base.json"),
        ("falcon3", "Falcon3-7B", f"{RES}/pathb_b2_falcon3.json"),
        ("gemma2", "Gemma-2-9B", f"{RES}/pathb_b2_gemma2.json"),
    ]
    rows = []
    for key, label, path in specs:
        if not os.path.exists(path):
            continue
        d = json.load(open(path))
        L = d["n_layers"]
        bands = d["bands"]
        bi = np.asarray(d["dense_predictors"]["bi_c4"], float)
        mlp = np.asarray(d["dense_predictors"]["mlp_rel_update"], float)
        m_i, l_i = bands["mid"], bands["late"]
        bi_med = float(np.median(bi[m_i]) / np.median(bi[l_i]))
        bi_mean = float(np.mean(bi[m_i]) / np.mean(bi[l_i]))
        mlp_r = float(np.mean(mlp[m_i]) / np.mean(mlp[l_i]))
        bd = d.get("band_decomp_w70") or d["band_decomp"]["wanda_70"]
        base = bd["base"]["task"]["acc"] * 100.0
        de = bd["early"]["task"]["acc"] * 100.0 - base
        dm = bd["mid"]["task"]["acc"] * 100.0 - base
        dl = bd["late"]["task"]["acc"] * 100.0 - base
        win = max([("early", de), ("mid", dm), ("late", dl)], key=lambda x: x[1])[0]
        rows.append({
            "key": key, "label": label, "L": L, "bi": bi,
            "bi_med": bi_med, "bi_mean": bi_mean, "mlp_r": mlp_r,
            "de": de, "dm": dm, "dl": dl, "m_minus_l": dm - dl, "win": win,
        })
    # Late-band screen confirmations (same 70% WANDA protocol, 0-20/20-60/60-100% bands)
    confirm_specs = [
        ("olmo1", "OLMo-1-7B", f"{RES}/kaggle_acl/acl-kag-olmo1-confirm/results/confirm_olmo1_7b.json"),
        ("gemma1", "Gemma-7B", f"{RES}/acl_late_band/confirm_gemma1_7b.json"),
        ("gemma2_2b", "Gemma-2-2B", f"{RES}/acl_late_band/confirm_gemma2_2b.json"),
        ("llama32", "Llama-3.2-3B", f"{RES}/kaggle_acl/acl-kag-prosp-llama32-3b/results/confirm_llama32_3b.json"),
        ("nemo", "NeMo-12B", f"{RES}/kaggle_acl/acl-kag-prosp-nemo12b/results/confirm_mistral_nemo_12b.json"),
        ("smollm2", "SmolLM2-1.7B", f"{RES}/kaggle_acl/acl-kag-prosp-smollm2/results/confirm_smollm2_1p7b.json"),
    ]
    for key, label, path in confirm_specs:
        if not os.path.exists(path):
            continue
        d = json.load(open(path))
        bi = np.asarray(d["bi_c4"], float)
        g = d["w70_gains_2040"]
        de, dm, dl = g["early"], g["mid"], g["late"]
        win = max([("early", de), ("mid", dm), ("late", dl)], key=lambda x: x[1])[0]
        rows.append({
            "key": key, "label": label, "L": d["L"], "bi": bi,
            "bi_med": float(d["bi_med_2040"]), "bi_mean": float(d["bi_mean_2040"]), "mlp_r": float(d["mlp_rel_2040"]),
            "de": de, "dm": dm, "dl": dl, "m_minus_l": dm - dl, "win": win,
        })
    return rows


def make_fig_crossfamily():
    rows = load_b2_models()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.0, 2.35), gridspec_kw={"width_ratios": [1.15, 1.0, 1.35]})

    win_style = {
        "mid": (COL_M, "o", "Middle wins MCQA"),
        "late": (COL_L, "s", "Late wins MCQA"),
        "early": (COL_E, "^", "Early wins MCQA"),
    }

    # --- Panel A: BI_med vs (Mid - Late MCQA gain) ---
    ax1.axvline(1.0, color=INK2, ls="--", lw=0.9, zorder=1)
    ax1.axhline(0.0, color=GRID, lw=0.8, zorder=0)

    offsets_a = {
        "llama": (-6, 0, "right"),
        "mistral": (5, -6, "left"),
        "phi35": (-5, 5, "right"),
        "yi": (5, -2, "left"),
        "qwen3": (5, -6, "left"),
        "gemma2": (5, 4, "left"),
        "olmo2": (5, 5, "left"),
        "qwen": (5, -1, "left"),
        "qwen_base": (5, -2, "left"),
        "falcon3": (0, 7, "center"),
        "olmo1": (-5, -6, "right"),
        "gemma1": (0, -8, "center"),
        "gemma2_2b": (-5, 6, "right"),
        "llama32": (5, -5, "left"),
        "nemo": (-5, 0, "right"),
        "smollm2": (5, -3, "left"),
    }
    seen = set()
    for r in rows:
        col, mk, leg = win_style[r["win"]]
        lbl = leg if r["win"] not in seen else None
        seen.add(r["win"])
        ax1.scatter(r["bi_med"], r["m_minus_l"], c=col, marker=mk, s=34, edgecolors="white", linewidths=0.7, zorder=4, label=lbl)
        if r["key"] in ("yi", "qwen3", "gemma2", "olmo2"):
            continue  # dense middle cluster at 1.5-1.8x, labelled jointly below
        dx, dy, ha = offsets_a.get(r["key"], (4, 3, "left"))
        ax1.annotate(r["label"], (r["bi_med"], r["m_minus_l"]), xytext=(dx, dy), textcoords="offset points",
                     fontsize=5.8, color=INK, ha=ha, va="center")
    ax1.text(1.42, -1.6, "Yi-1.5, Qwen3,\nGemma-2-9B, OLMo-2", fontsize=5.4, color=INK2, va="top")
    ax1.set_xlabel(r"Dense $\mathrm{BI}_{\mathrm{med}}$ (Mid / Late)", fontsize=7.3)
    ax1.set_ylabel("Middle $-$ Late MCQA gain (pp)", fontsize=7.3)
    ax1.set_title(r"(a) $\mathrm{BI}_{\mathrm{med}}$ vs. band gain (16 models)", fontsize=7.3, color=INK)
    ax1.set_xlim(0.42, 3.25)
    ax1.set_ylim(-9.8, 21.0)
    ax1.grid(color=GRID, lw=0.5, zorder=0)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)

    # --- Panel B: MLP_rel fails out-of-family ---
    ax2.axvline(1.0, color=INK2, ls="--", lw=0.9, zorder=1)
    ax2.axhline(0.0, color=GRID, lw=0.8, zorder=0)
    offsets_b = {
        "llama": (5, 1, "left"),
        "phi35": (-6, -2, "right"),
        "qwen3": (-5, -7, "right"),
        "olmo2": (5, 4, "left"),
        "gemma2": (5, -6, "left"),
        "qwen": (5, -1, "left"),
    }
    for r in rows:
        col, mk, _ = win_style[r["win"]]
        ax2.scatter(r["mlp_r"], r["m_minus_l"], c=col, marker=mk, s=34, edgecolors="white", linewidths=0.7, zorder=4)
        if r["key"] in offsets_b:
            dx, dy, ha = offsets_b[r["key"]]
            ax2.annotate(r["label"], (r["mlp_r"], r["m_minus_l"]), xytext=(dx, dy), textcoords="offset points",
                         fontsize=5.8, color=INK, ha=ha, va="center")
    # Highlight misclassified region (MLP_rel < 1 yet Middle wins)
    ax2.axvspan(0.2, 1.0, ymin=9.8 / 30.8, ymax=1.0, color="#fdf0ec", zorder=0, lw=0)
    ax2.text(0.24, 19.8, "3 mid-band\nmodels missed", fontsize=5.9, color="#a83b18", va="top")
    ax2.set_xlabel(r"Dense $\mathrm{MLP}_{\mathrm{rel}}$ (Mid / Late)", fontsize=7.3)
    ax2.set_title(r"(b) Norm ratio $\mathrm{MLP}_{\mathrm{rel}}$ fails out-of-family", fontsize=7.5, color=INK)
    ax2.set_xlim(0.20, 2.85)
    ax2.set_ylim(-9.8, 21.0)
    ax2.set_yticklabels([])
    ax2.grid(color=GRID, lw=0.5, zorder=0)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)

    # --- Panel C: Layerwise Dense BI_c4 Profiles ---
    rmap = {r["key"]: r for r in rows}
    profile_specs = [
        ("qwen", "Qwen2.5-7B (28L, late)", COL_L, "-", 1.7),
        ("qwen3", "Qwen3-8B (36L, mid)", COL_M, "-", 1.7),
        ("olmo2", "OLMo-2-7B (post-norm)", COL_TEAL, "--", 1.4),
        ("phi35", "Phi-3.5-mini (last spike)", COL_E, ":", 1.6),
    ]
    ax3.axvspan(0.2, 0.6, color="#f0efec", zorder=0, lw=0)
    for key, lab, col, ls, lw in profile_specs:
        if key not in rmap:
            continue
        bi = rmap[key]["bi"]
        d = np.arange(len(bi)) / (len(bi) - 1)
        ax3.plot(d, bi, ls=ls, color=col, lw=lw, label=lab, zorder=3)
    ax3.annotate("final-layer\nspike (0.62)", xy=(0.99, 0.61), xytext=(0.64, 0.25),
                 arrowprops=dict(arrowstyle="->", color=COL_E, lw=0.8), fontsize=5.9, color=COL_E, ha="center")
    ax3.set_xlabel("Normalised depth", fontsize=7.3)
    ax3.set_ylabel(r"Dense $\mathrm{BI}_l$ on C4", fontsize=7.3)
    ax3.set_title("(c) Dense block-influence depth profiles", fontsize=7.5, color=INK)
    ax3.set_xlim(0, 1.03)
    ax3.set_ylim(0, 0.68)
    ax3.set_xticks([0, 0.2, 0.6, 1.0])
    ax3.set_xticklabels(["0", "0.2", "0.6", "1"])
    ax3.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax3.legend(loc="upper left", bbox_to_anchor=(0.06, 0.99), frameon=True, facecolor="white", edgecolor="none", framealpha=0.88, fontsize=5.4, handlelength=1.6)
    for s in ("top", "right"):
        ax3.spines[s].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper center", ncol=3, frameon=False, fontsize=7.2, bbox_to_anchor=(0.35, 1.06))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig("paper/fig_crossfamily.pdf", bbox_inches="tight")
    fig.savefig("paper/fig_crossfamily.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved paper/fig_crossfamily.pdf ({len(rows)} models)")


def make_fig_boolq_tasks():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.35), gridspec_kw={"width_ratios": [1.15, 1.15]})

    # --- Panel A: 5-Model BoolQ W60% ROC-AUC Gain over Uniform ---
    bq_models = [
        ("Llama-3.1\n8B", f"{RES}/pilot1_llama.json"),
        ("Mistral\n7B", f"{RES}/pathb_b3_boolq_mistral.json"),
        ("Yi-1.5\n6B", f"{RES}/pathb_b3_boolq_yi.json"),
        ("Qwen2.5\nInstruct", f"{RES}/pilot1_qwen.json"),
        ("Qwen2.5\nBase", f"{RES}/pathb_b3_boolq_qwen_base.json"),
    ]
    x = np.arange(len(bq_models))
    w = 0.24
    de_auc, dm_auc, dl_auc = [], [], []
    for _, path in bq_models:
        bq = json.load(open(path))["boolq_w60"]
        u = bq["uniform"]["roc_auc"]
        de_auc.append((bq["restore_early"]["roc_auc"] - u) * 100)
        dm_auc.append((bq["restore_mid"]["roc_auc"] - u) * 100)
        dl_auc.append((bq["restore_late"]["roc_auc"] - u) * 100)

    ax1.axhline(0, color=INK2, lw=0.7, zorder=1)
    ax1.bar(x - w, de_auc, w, color=COL_E, label="Restore early", zorder=3)
    ax1.bar(x, dm_auc, w, color=COL_M, label="Restore middle", zorder=3)
    ax1.bar(x + w, dl_auc, w, color=COL_L, label="Restore late", zorder=3)
    # Callouts for Qwen base vs instruct BoolQ shift
    ax1.annotate("Instruct:\nmid peaks", xy=(3.0, dm_auc[3]), xytext=(2.85, 8.8),
                 arrowprops=dict(arrowstyle="->", color=COL_M, lw=0.7), fontsize=5.9, color=COL_M, ha="center")
    ax1.annotate("Base:\nmid/late tie", xy=(4 + w, dl_auc[4]), xytext=(3.95, 7.8),
                 arrowprops=dict(arrowstyle="->", color=COL_L, lw=0.7), fontsize=5.9, color=COL_L, ha="center")

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in bq_models], fontsize=6.6)
    ax1.set_ylabel(r"$\Delta$ BoolQ ROC-AUC ($\times 100$)", fontsize=7.3)
    ax1.set_title("(a) BoolQ ROC-AUC gain over uniform WANDA 60%", fontsize=7.5, color=INK)
    ax1.set_ylim(-1.5, 14.5)
    ax1.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)

    # --- Panel B: Task-format dissociation (Llama vs Qwen-Base vs Qwen-Instruct, W60%) ---
    p_ll = json.load(open(f"{RES}/pilot1_llama.json"))
    p_qb = json.load(open(f"{RES}/pilot1_qwen_base.json"))
    p_qw = json.load(open(f"{RES}/pilot1_qwen.json"))
    bq_qb = json.load(open(f"{RES}/pathb_b3_boolq_qwen_base.json"))["boolq_w60"]
    t_ll = json.load(open(f"{RES}/pathb_b3_tasks_llama.json"))["tasks_w60"]
    t_qb = json.load(open(f"{RES}/pathb_b3_tasks_qwen_base.json"))["tasks_w60"]
    t_qw = json.load(open(f"{RES}/pathb_b3_tasks_qwen.json"))["tasks_w60"]

    def gains_4(p_d, t_d, bq_override=None, mc_override=None):
        if mc_override is not None:
            mc = list(mc_override)
        else:
            bd = p_d["band_decomp"]["wanda_60"]
            b_mc = bd["base"]["task"]["acc"] * 100
            mc = [bd[k]["task"]["acc"] * 100 - b_mc for k in ("early", "mid", "late")]
        b_mm = t_d["uniform"]["mmlu"]
        mm = [t_d[f"restore_{k}"]["mmlu"] - b_mm for k in ("early", "mid", "late")]
        b_rt = t_d["uniform"]["rte"]
        rt = [t_d[f"restore_{k}"]["rte"] - b_rt for k in ("early", "mid", "late")]
        bq = bq_override if bq_override is not None else p_d["boolq_w60"]
        b_bq = bq["uniform"]["oracle_thresh_acc"] * 100
        bo = [bq[f"restore_{k}"]["oracle_thresh_acc"] * 100 - b_bq for k in ("early", "mid", "late")]
        return [mc, mm, rt, bo]

    g_ll = gains_4(p_ll, t_ll)
    # Qwen2.5-7B (base) WANDA 60% continuation MCQA gains from Table tab:joint (+0.6 E, -0.8 M, +6.8 L)
    g_qb = gains_4(p_qb, t_qb, bq_override=bq_qb, mc_override=[0.6, -0.8, 6.8])
    g_qw = gains_4(p_qw, t_qw)
    tasks = ["Cont.\nMCQA", "MMLU\n(A–D)", "RTE\n(T/F)", "BoolQ\n(oracle)"]
    tx = np.arange(len(tasks))
    w2 = 0.25
    ll_ml = [g[1] - g[2] for g in g_ll]
    qb_ml = [g[1] - g[2] for g in g_qb]
    qw_ml = [g[1] - g[2] for g in g_qw]

    ax2.axhline(0, color=INK, lw=0.8, zorder=2)
    b1 = ax2.bar(tx - w2, ll_ml, w2, color=COL_M, label="Llama-3.1-8B", zorder=3)
    b2 = ax2.bar(tx, qb_ml, w2, color=COL_TEAL, label="Qwen2.5 (base)", zorder=3)
    b3 = ax2.bar(tx + w2, qw_ml, w2, color=COL_L, label="Qwen2.5-Instruct", zorder=3)
    for bar, val in list(zip(b1, ll_ml)) + list(zip(b2, qb_ml)) + list(zip(b3, qw_ml)):
        va = "bottom" if val >= 0 else "top"
        off = 0.45 if val >= 0 else -0.55
        ax2.text(bar.get_x() + bar.get_width() / 2, val + off, f"{val:+.1f}", ha="center", va=va, fontsize=5.2, color=INK)
    ax2.axhspan(-10.5, 0, color="#fdf4ee", zorder=0, lw=0)
    ax2.text(3.45, -8.4, "Late wins", fontsize=6.2, color="#a83b18", ha="right")
    ax2.text(3.45, 20.8, "Middle wins", fontsize=6.2, color=COL_M, ha="right")
    ax2.set_xticks(tx)
    ax2.set_xticklabels(tasks, fontsize=6.8)
    ax2.set_ylabel("Middle $-$ Late gain (pp)", fontsize=7.3)
    ax2.set_title("(b) Task-format split at WANDA 60%", fontsize=7.5, color=INK)
    ax2.set_ylim(-10.5, 23.5)
    ax2.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper center", ncol=3, frameon=False, fontsize=6.6, bbox_to_anchor=(0.27, 1.06))
    fig.legend(h2, l2, loc="upper center", ncol=3, frameon=False, fontsize=6.4, bbox_to_anchor=(0.76, 1.06))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig("paper/fig_boolq_tasks.pdf", bbox_inches="tight")
    fig.savefig("paper/fig_boolq_tasks.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved paper/fig_boolq_tasks.pdf")


if __name__ == "__main__":
    make_fig_crossfamily()
    make_fig_boolq_tasks()
