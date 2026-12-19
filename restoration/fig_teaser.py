"""Figure 1 (three-panel teaser strip for ACL main text):
  (a) Mean-7 accuracy vs WikiText-2 perplexity at 40% structured FFN pruning (one-shot):
      Uniform, OWL-width, FO-rank, EvoPress C4-KL search, and BI_med+FO on Llama-3.1-8B & Qwen2.5-7B-Instruct.
  (b) Accuracy recovered per nat of task loss by depth band (pooled across 3 settings) for Llama, Mistral, Yi.
  (c) All 16 models sorted by dense BI_med, coloured by winning band, marking the 1.5 selective threshold & the 2 models tested after it was set.
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig_pathb import load_b2_models
from fig_style import (
    FIG_W, GRID, INK, INK2, NAVY, PLUM, POS_BG, SLATE_CLOUD, SPINE, TEAL, VERMILION,
    apply_body_style, apply_style, style_axes,
)



def load_panel_a():
    out = {}
    for model, label in [("llama", "Llama-3.1-8B"), ("qwen", "Qwen2.5-7B-Inst.")]:
        d3 = json.load(open(f"restoration/colab/results/icml_track1_batch2/de3_faithful_{model}.json"))["results"]
        d2 = json.load(open(f"restoration/colab/results/icml_track1_batch2/de2_{model}.json"))["arms"]
        s0 = json.load(open(f"restoration/colab/results/icml_track1/track1_stage0_{model}_p40.json"))["results"]
        out[model] = {
            "label": label,
            "Uniform":  (d3["uniform"]["none"]["wikitext_ppl"], d3["uniform"]["none"]["mean_7"]),
            "OWL":      (d3["owl_width"]["none"]["wikitext_ppl"], d3["owl_width"]["none"]["mean_7"]),
            "FO-rank":  (s0["fo_rank_width"]["eval"]["wikitext_ppl"], s0["fo_rank_width"]["eval"]["mean_7"]),
            "EvoPress": (d2["evopress_oneshot"]["eval"]["wikitext_ppl"], d2["evopress_oneshot"]["eval"]["mean_7"]),
            "BI+FO":    (d3["bi_band_fo"]["none"]["wikitext_ppl"], d3["bi_band_fo"]["none"]["mean_7"]),
        }
    return out


def load_panel_b():
    models = [("llama", "Llama-3.1\n8B"), ("mistral", "Mistral\n7B"), ("yi", "Yi-1.5\n6B")]
    bands = ["single", "early", "mid", "late"]
    res = {}
    for k, _ in models:
        res[k] = {}
        for g in bands:
            xs, ys = [], []
            for p in sorted(glob.glob(f"restoration/phase_b/interact/{k}_*_joint.json")):
                r = json.load(open(p))
                b, S, J = r["base"], r["singles"], r["joint"]
                if g == "single":
                    dx = sum(b["task_loss"] - v["task_loss"] for v in S.values())
                    dy = sum(100 * (v["task_acc"] - b["task_acc"]) for v in S.values())
                else:
                    dx = b["task_loss"] - J[g]["task_loss"]
                    dy = 100 * (J[g]["task_acc"] - b["task_acc"])
                xs.append(dx)
                ys.append(dy)
            res[k][g] = sum(ys) / sum(xs)
    return models, res


def load_panel_b_pooled():
    """Pooled conversion rate (pp of accuracy per nat of task loss) per band over Llama, Mistral and Yi."""
    keys = ["llama", "mistral", "yi"]
    bands = ["single", "early", "mid", "late"]
    num = {g: 0.0 for g in bands}
    den = {g: 0.0 for g in bands}
    per = {k: {} for k in keys}
    for k in keys:
        xs = {g: 0.0 for g in bands}
        ys = {g: 0.0 for g in bands}
        for p in sorted(glob.glob(f"restoration/phase_b/interact/{k}_*_joint.json")):
            r = json.load(open(p))
            b, S, J = r["base"], r["singles"], r["joint"]
            for g in bands:
                if g == "single":
                    dx = sum(b["task_loss"] - v["task_loss"] for v in S.values())
                    dy = sum(100 * (v["task_acc"] - b["task_acc"]) for v in S.values())
                else:
                    dx = b["task_loss"] - J[g]["task_loss"]
                    dy = 100 * (J[g]["task_acc"] - b["task_acc"])
                xs[g] += dx
                ys[g] += dy
        for g in bands:
            num[g] += ys[g]
            den[g] += xs[g]
            per[k][g] = ys[g] / xs[g]
    return {g: num[g] / den[g] for g in bands}, per


def main():
    apply_body_style(11.0)
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(FIG_W, 2.1), gridspec_kw={"width_ratios": [1.2, 0.9, 1.15]}
    )

    # ---------- (a) perplexity against accuracy, 40% structured FFN pruning, one-shot ----------
    from matplotlib.lines import Line2D
    pa = load_panel_a()
    meth = [("BI+FO", "*", 130, "BI-med+FO"), ("OWL", "s", 44, "OWL"), ("FO-rank", "^", 52, "FO-rank"), ("EvoPress", "D", 40, "EvoPress")]
    for mkey, col, filled in (("llama", NAVY, True), ("qwen", VERMILION, False)):
        for mname, mk, sz, _ in meth:
            px, py = pa[mkey][mname]
            ax1.scatter(px, py, marker=mk, s=sz, zorder=4,
                        c=col if filled else "white", edgecolors="white" if filled else col,
                        linewidths=0.7 if filled else 1.3)
    proxies = [Line2D([], [], ls="", marker=mk, ms=7.5 if mk == "*" else 5.6, mfc=INK2, mec="white", mew=0.5)
               for _, mk, _, _ in meth]
    ax1.legend(proxies, [lab for *_, lab in meth], loc="lower right", handletextpad=0.1,
               borderaxespad=0.1, labelspacing=0.15, handlelength=1.0)
    ax1.text(14.95, 60.55, "Qwen2.5", fontsize=11, color=VERMILION, ha="left", va="center", fontweight="semibold")
    ax1.text(13.55, 53.1, "Llama-3.1", fontsize=11, color=NAVY, ha="left", va="center", fontweight="semibold")
    ax1.set_xlabel("WikiText-2 PPL (lower is better)")
    ax1.set_ylabel("Mean-7 (%)")
    ax1.set_title("(a) 40% FFN pruning", loc="left")
    ax1.set_xlim(13.45, 17.7)
    ax1.set_ylim(50.5, 61.1)
    ax1.set_xticks([14, 15, 16, 17])
    ax1.set_yticks([52, 54, 56, 58, 60])
    style_axes(ax1, grid_axis="both")

    # ---------- (b) pooled conversion rate per band, per-model rates as dots ----------
    pooled, per = load_panel_b_pooled()
    bands = [("early", "Early", PLUM), ("mid", "Middle", NAVY), ("late", "Late", VERMILION)]
    x = np.arange(len(bands))
    ax2.bar(x, [pooled[g] for g, _, _ in bands], 0.64, color=[c for _, _, c in bands], edgecolor="white", lw=0.6, zorder=2)
    for i, (g, _, _) in enumerate(bands):
        vals = [per[k][g] for k in ("llama", "mistral", "yi")]
        ax2.scatter(np.full(3, i) + np.array([-0.16, 0.0, 0.16]), vals, s=16, c="white", edgecolors=INK, linewidths=0.7, zorder=3)
    ax2.set_xticks(x)
    ax2.set_xticklabels([n for _, n, _ in bands])
    ax2.set_ylabel("pp per nat")
    ax2.set_title("(b) Conversion rate", loc="left")
    ax2.set_ylim(0, 21)
    ax2.set_yticks([0, 5, 10, 15, 20])
    ax2.tick_params(axis="x", length=0)
    style_axes(ax2, grid_axis="y")

    # ---------- (c) dense ratio against middle-minus-late gain, coloured by winning band ----------
    rows = load_b2_models()
    prospective = {"nemo", "llama32"}
    style = {"mid": (NAVY, "o", "Middle"), "late": (VERMILION, "s", "Late"), "early": (PLUM, "^", "Early")}
    ax3.axvline(1.5, color=NAVY, ls="--", lw=0.9, zorder=1)
    ax3.axhline(0.0, color=SPINE, lw=0.6, zorder=1)
    seen = set()
    for r in rows:
        col, mk, name = style[r["win"]]
        is_p = r["key"] in prospective
        ax3.scatter(r["bi_med"], r["m_minus_l"], c=col, marker=mk, s=42 if is_p else 32,
                    edgecolors=INK if is_p else "white", linewidths=1.2 if is_p else 0.6, zorder=4,
                    label=None if r["win"] in seen else name)
        seen.add(r["win"])
    h, l = ax3.get_legend_handles_labels()
    order = [l.index(n) for n in ("Middle", "Late", "Early")]
    ax3.legend([h[i] for i in order], [l[i] for i in order], loc="lower right",
               handletextpad=0.1, borderaxespad=0.1, labelspacing=0.25)
    ax3.set_xlabel("Dense BI-med ratio")
    ax3.set_ylabel("Middle \u2212 late (pp)")
    ax3.set_title("(c) 16 models", loc="left")
    ax3.set_xlim(0.55, 3.25)
    ax3.set_ylim(-12, 20)
    ax3.set_xticks([1.0, 1.5, 2.0, 3.0])
    ax3.set_xticklabels(["1", "1.5", "2", "3"])
    ax3.set_yticks([-10, 0, 10, 20])
    style_axes(ax3, grid_axis="y")

    fig.tight_layout(w_pad=0.6, pad=0.2)
    fig.savefig("paper/fig_teaser.pdf")
    fig.savefig("paper/fig_teaser.png", dpi=240)
    plt.close(fig)
    print("Saved paper/fig_teaser.pdf")


if __name__ == "__main__":
    main()
