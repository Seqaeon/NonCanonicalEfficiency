"""Path B figures, drawn at printed width FIG_W with all text at the 11 pt body size
(include at FIG_W in, without rescaling):
  1. paper/fig_crossfamily.{pdf,png}: one row per model (16 rows, sorted by BI-med) with
       (a) dense BI-med ratio, (b) dense MLP-rel ratio, (c) middle minus late accuracy gain,
     and (d) dense layerwise block-influence profiles of four models.
  2. paper/fig_boolq_tasks.{pdf,png}:
       (a) BoolQ ROC-AUC gain of each restored band over uniform WANDA 60% (five models)
       (b) middle minus late gain for four task formats at WANDA 60% (three models)
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig_style import (
    AMBER, BAND_BG, FIG_W, GRID, INK, INK2, NAVY, PLUM, POS_BG, TEAL, VERMILION, WARN_BG,
    apply_body_style, style_axes,
)

RES = "restoration/colab/results"
GEMMA2_BOS_BI = f"{RES}/gemma2_bos/gemma2_bos_w70_s0.json"  # dense BI with <bos> prepended
GEMMA2_BOS_MLP = f"{RES}/gemma2_bos/gemma2_bos_mlprel.json"  # dense MLP_rel with and without <bos>
apply_body_style(11.0)


def load_b2_models():
    specs = [
        ("llama", "Llama-3.1-8B", f"{RES}/pilot1_llama.json"),
        ("mistral", "Mistral-7B-v0.3", f"{RES}/pilot1_mistral.json"),
        ("phi35", "Phi-3.5-mini", f"{RES}/pathb_b2_phi35.json"),
        ("yi", "Yi-1.5-6B-Chat", f"{RES}/pilot1_yi.json"),
        ("qwen3", "Qwen3-8B", f"{RES}/pathb_b2_qwen3.json"),
        ("olmo2", "OLMo-2-7B", f"{RES}/pathb_b2_olmo2.json"),
        ("qwen", "Qwen2.5-7B-Instruct", f"{RES}/pilot1_qwen.json"),
        ("qwen_base", "Qwen2.5-7B (base)", f"{RES}/pilot1_qwen_base.json"),
        ("falcon3", "Falcon3-7B", f"{RES}/pathb_b2_falcon3.json"),
        ("gemma2", "Gemma-2-9B", f"{RES}/pathb_b2_gemma2_bos.json"),  # rerun with <bos> on every window
    ]
    rows = []
    for key, label, path in specs:
        if not os.path.exists(path):
            continue
        d = json.load(open(path))
        L = d["n_layers"]
        bands = d["bands"]
        bi = np.asarray(d["dense_predictors"]["bi_c4"], float)
        if key == "gemma2" and os.path.exists(GEMMA2_BOS_BI):
            # Gemma models expect <bos> at the start of every window; the pathb windows lacked it.
            # Use the dense block influence measured with <bos> (same 16 C4 windows of 512 tokens).
            bi = np.asarray(json.load(open(GEMMA2_BOS_BI))["scores"]["bi_c4"], float)
        mlp = np.asarray(d["dense_predictors"]["mlp_rel_update"], float)
        if key == "gemma2" and os.path.exists(GEMMA2_BOS_MLP):
            # MLP_rel on the same 16 windows with <bos> (1.83 without it, 2.23 with it).
            mlp = np.asarray(json.load(open(GEMMA2_BOS_MLP))["bos"]["mlp_rel"], float)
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
    confirm_specs = [
        ("olmo1", "OLMo-1-7B", f"{RES}/kaggle_acl/acl-kag-olmo1-confirm/results/confirm_olmo1_7b.json"),
        ("gemma1", "Gemma-7B", f"{RES}/acl_late_band/confirm_gemma1_7b.json"),
        ("gemma2_2b", "Gemma-2-2B", f"{RES}/acl_late_band/confirm_gemma2_2b.json"),
        ("llama32", "Llama-3.2-3B", f"{RES}/kaggle_acl/acl-kag-prosp-llama32-3b/results/confirm_llama32_3b.json"),
        ("nemo", "Mistral-NeMo-12B", f"{RES}/kaggle_acl/acl-kag-prosp-nemo12b/results/confirm_mistral_nemo_12b.json"),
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


WIN_STYLE = {"mid": (NAVY, "o", "Middle"), "late": (VERMILION, "s", "Late"), "early": (PLUM, "^", "Early")}
PROSPECTIVE = {"nemo", "llama32"}  # tested after the 1.5 threshold was fixed


def make_fig_crossfamily():
    from matplotlib.lines import Line2D

    rows = sorted(load_b2_models(), key=lambda r: r["bi_med"])  # bottom row = lowest ratio
    n = len(rows)
    y = np.arange(n)
    fig = plt.figure(figsize=(FIG_W, 5.75))
    gs = fig.add_gridspec(2, 3, height_ratios=[3.05, 1.65], hspace=0.36, wspace=0.12,
                          left=0.255, right=0.985, top=0.925, bottom=0.075)
    axa = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1], sharey=axa)
    axc = fig.add_subplot(gs[0, 2], sharey=axa)

    def dots(ax, key):
        for yi, r in zip(y, rows):
            col, mk, _ = WIN_STYLE[r["win"]]
            ring = r["key"] in PROSPECTIVE
            ax.scatter(r[key], yi, c=col, marker=mk, s=46, zorder=4,
                       edgecolors=INK if ring else "white", linewidths=1.4 if ring else 0.8)

    for ax in (axa, axb, axc):
        for yi in y:
            ax.axhline(yi, color=GRID, lw=0.6, zorder=0)
    axa.axvspan(1.5, 3.3, color=POS_BG, lw=0, zorder=0)
    axa.axvline(1.5, color=NAVY, ls="--", lw=1.0, zorder=1)
    axa.axvline(1.0, color=INK2, ls=":", lw=1.0, zorder=1)
    dots(axa, "bi_med")
    axa.set_xlim(0.55, 3.3)
    axa.set_xticks([1, 1.5, 2, 3])
    axa.set_xticklabels(["1", "1.5", "2", "3"])
    axa.set_title("(a) BI-med", loc="left")
    axa.set_xlabel("Middle / late")

    axb.axvline(1.0, color=INK2, ls=":", lw=1.0, zorder=1)
    dots(axb, "mlp_r")
    axb.set_xlim(0.15, 2.95)
    axb.set_xticks([0.5, 1, 2])
    axb.set_xticklabels(["0.5", "1", "2"])
    axb.set_title("(b) MLP-rel", loc="left")
    axb.set_xlabel("Middle / late")

    axc.axvline(0.0, color=INK2, lw=0.9, zorder=1)
    for yi, r in zip(y, rows):
        axc.plot([0, r["m_minus_l"]], [yi, yi], color=WIN_STYLE[r["win"]][0], lw=1.3, alpha=0.4, zorder=2)
    dots(axc, "m_minus_l")
    axc.set_xlim(-9, 19)
    axc.set_xticks([-5, 0, 5, 10, 15])
    axc.set_title("(c) Accuracy gain", loc="left")
    axc.set_xlabel("Middle \u2212 late (pp)")

    axa.set_yticks(y)
    axa.set_yticklabels([r["label"] for r in rows])
    axa.set_ylim(-0.6, n - 0.4)
    for ax in (axa, axb, axc):
        style_axes(ax, grid_axis=None)
        ax.tick_params(axis="y", length=0)
    for ax in (axb, axc):
        plt.setp(ax.get_yticklabels(), visible=False)

    handles = [Line2D([], [], ls="", marker=mk, color=col, mec="white", ms=7.5, label=lab)
               for col, mk, lab in WIN_STYLE.values()]
    handles.append(Line2D([], [], ls="", marker="o", color="white", mec=INK, mew=1.4, ms=7.5,
                          label="Tested after threshold set"))
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.6, 1.0),
               handletextpad=0.2, columnspacing=1.0)

    # (d) dense layerwise block influence for four models, final-layer spikes noted off-scale
    axd = fig.add_subplot(gs[1, :])
    rmap = {r["key"]: r for r in rows}
    specs = [
        ("qwen", "Qwen2.5-7B-Instruct (late)", VERMILION, "-", 2.0),
        ("qwen3", "Qwen3-8B (middle)", NAVY, "-", 2.0),
        ("olmo2", "OLMo-2-7B (middle)", TEAL, "--", 1.7),
        ("phi35", "Phi-3.5-mini (middle)", PLUM, ":", 2.0),
    ]
    axd.axvspan(0.2, 0.6, color=BAND_BG, zorder=0, lw=0)
    for key, lab, col, ls, lw in specs:
        bi = rmap[key]["bi"]
        d = np.arange(len(bi)) / (len(bi) - 1)
        axd.plot(d, bi, ls=ls, color=col, lw=lw, label=lab, zorder=3)
    # Log scale keeps the first- and final-block spikes (up to 0.83) on the axis while the
    # middle-to-late ratio that BI-med summarises stays a vertical distance.
    axd.set_yscale("log")
    axd.set_ylim(0.012, 1.0)
    axd.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5])
    axd.set_yticklabels(["0.02", "0.05", "0.1", "0.2", "0.5"])
    axd.minorticks_off()
    axd.set_xlim(0, 1)
    axd.set_xticks([0, 0.2, 0.6, 1.0])
    axd.set_xticklabels(["0", "0.2", "0.6", "1"])
    axd.set_xlabel("Normalised depth")
    axd.set_ylabel("Dense BI")
    axd.set_title("(d) Block influence by depth on C4", loc="left")
    style_axes(axd, grid_axis="y")
    axd.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False,
               handlelength=1.8, columnspacing=1.0, labelspacing=0.15)
    fig.savefig("paper/fig_crossfamily.pdf")
    fig.savefig("paper/fig_crossfamily.png", dpi=240)
    plt.close(fig)
    print(f"Saved paper/fig_crossfamily.pdf ({n} models)")


def make_fig_boolq_tasks():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_W, 2.45), gridspec_kw={"width_ratios": [1.15, 1.0]})
    bar_kw = dict(edgecolor="white", linewidth=0.6, zorder=3)

    # (a) BoolQ ROC-AUC gain of each restored band over uniform WANDA 60%
    bq_models = [
        ("Llama", f"{RES}/pilot1_llama.json"),
        ("Mistral", f"{RES}/pathb_b3_boolq_mistral.json"),
        ("Yi", f"{RES}/pathb_b3_boolq_yi.json"),
        ("Qwen\nInstruct", f"{RES}/pilot1_qwen.json"),
        ("Qwen\nbase", f"{RES}/pathb_b3_boolq_qwen_base.json"),
    ]
    x = np.arange(len(bq_models))
    w = 0.27
    gains = {k: [] for k in ("early", "mid", "late")}
    for _, path in bq_models:
        bq = json.load(open(path))["boolq_w60"]
        u = bq["uniform"]["roc_auc"]
        for k in gains:
            gains[k].append((bq[f"restore_{k}"]["roc_auc"] - u) * 100)
    ax1.axhline(0, color=INK2, lw=0.9, zorder=2)
    for off, (k, col, lab) in zip((-w, 0, w), (("early", PLUM, "Early"), ("mid", NAVY, "Middle"), ("late", VERMILION, "Late"))):
        ax1.bar(x + off, gains[k], w, color=col, label=lab, **bar_kw)
    ax1.set_xticks(x)
    ax1.set_xticklabels([m for m, _ in bq_models])
    ax1.tick_params(axis="x", length=0)
    ax1.set_ylabel("ROC-AUC gain (\u00d7100)")
    ax1.set_title("(a) BoolQ", loc="left")
    ax1.set_ylim(-1.0, 13.0)
    ax1.set_yticks([0, 4, 8, 12])
    ax1.legend(loc="upper right", ncol=1, frameon=False, handlelength=1.0, labelspacing=0.2)
    style_axes(ax1, grid_axis="y")

    # (b) middle minus late gain across four task formats
    p_ll = json.load(open(f"{RES}/pilot1_llama.json"))
    p_qw = json.load(open(f"{RES}/pilot1_qwen.json"))
    bq_qb = json.load(open(f"{RES}/pathb_b3_boolq_qwen_base.json"))["boolq_w60"]
    t_ll = json.load(open(f"{RES}/pathb_b3_tasks_llama.json"))["tasks_w60"]
    t_qb = json.load(open(f"{RES}/pathb_b3_tasks_qwen_base.json"))["tasks_w60"]
    t_qw = json.load(open(f"{RES}/pathb_b3_tasks_qwen.json"))["tasks_w60"]
    # Base Qwen2.5-7B has no pilot band decomposition at 60% WANDA; its continuation MCQA
    # gains come from the joint-restoration run on the same 512 held-out questions.
    jb = json.load(open("restoration/phase_b/interact/qwen_base_wanda_60_joint.json"))
    mc_qb = [100 * (jb["joint"][g]["task_acc"] - jb["base"]["task_acc"]) for g in ("early", "mid", "late")]

    def mid_minus_late(p_d, t_d, bq=None, mc=None):
        if mc is None:
            bd = p_d["band_decomp"]["wanda_60"]
            b = bd["base"]["task"]["acc"] * 100
            mc = [bd[k]["task"]["acc"] * 100 - b for k in ("early", "mid", "late")]
        mm = [t_d[f"restore_{k}"]["mmlu"] - t_d["uniform"]["mmlu"] for k in ("early", "mid", "late")]
        rt = [t_d[f"restore_{k}"]["rte"] - t_d["uniform"]["rte"] for k in ("early", "mid", "late")]
        bq = bq if bq is not None else p_d["boolq_w60"]
        b = bq["uniform"]["oracle_thresh_acc"] * 100
        bo = [bq[f"restore_{k}"]["oracle_thresh_acc"] * 100 - b for k in ("early", "mid", "late")]
        return [g[1] - g[2] for g in (mc, mm, rt, bo)]

    series = [
        ("Llama-3.1-8B", "#334E68", mid_minus_late(p_ll, t_ll)),
        ("Qwen2.5 base", TEAL, mid_minus_late(None, t_qb, bq=bq_qb, mc=mc_qb)),
        ("Qwen2.5 Instruct", AMBER, mid_minus_late(p_qw, t_qw)),
    ]
    for name, _, vals in series:
        print(f"middle minus late, {name}: " + ", ".join(f"{v:+.1f}" for v in vals))
    tx = np.arange(4)
    ax2.axhspan(-9.5, 0, color=WARN_BG, alpha=0.65, zorder=0, lw=0)
    ax2.axhline(0, color=INK2, lw=0.9, zorder=2)
    for off, (name, col, vals) in zip((-w, 0, w), series):
        ax2.bar(tx + off, vals, w, color=col, label=name, **bar_kw)
    ax2.set_xticks(tx)
    ax2.set_xticklabels(["MCQA", "MMLU", "RTE", "BoolQ"])
    ax2.tick_params(axis="x", length=0)
    ax2.set_ylabel("Middle \u2212 late (pp)")
    ax2.set_title("(b) Task formats", loc="left")
    ax2.set_ylim(-9.5, 19.0)
    ax2.legend(loc="upper right", ncol=1, frameon=False, handlelength=1.0, labelspacing=0.2)
    style_axes(ax2, grid_axis="y")

    fig.tight_layout(pad=0.2, w_pad=1.2)
    fig.savefig("paper/fig_boolq_tasks.pdf")
    fig.savefig("paper/fig_boolq_tasks.png", dpi=240)
    plt.close(fig)
    print("Saved paper/fig_boolq_tasks.pdf")


if __name__ == "__main__":
    make_fig_crossfamily()
    make_fig_boolq_tasks()
