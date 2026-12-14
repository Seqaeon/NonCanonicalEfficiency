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
    GRID, INK, INK2, NAVY, PLUM, POS_BG, SLATE_CLOUD, SPINE, TEAL, VERMILION,
    apply_style, style_axes,
)

apply_style(base_font=7.8)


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


def main():
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.6, 2.38), gridspec_kw={"width_ratios": [1.18, 0.96, 1.18]}
    )

    # ================= Panel (a): PPL vs Accuracy (40% FFN one-shot) =================
    pa = load_panel_a()
    method_styles = {
        "Uniform":  ("o", 34, False),
        "OWL":      ("s", 36, False),
        "FO-rank":  ("^", 38, False),
        "EvoPress": ("D", 44, True),
        "BI+FO":    ("*", 92, True),
    }
    model_cols = {"llama": NAVY, "qwen": VERMILION}
    leader = dict(arrowstyle="-", color="#A5ACB8", lw=0.55, shrinkA=1.2, shrinkB=3.2)

    # Subtle curve connecting Uniform -> OWL -> BI+FO -> EvoPress per model to show the trade-off
    for mkey, col in model_cols.items():
        pts = pa[mkey]
        # Light dashed guide from BI+FO to EvoPress highlighting lower PPL yet lower acc
        bx, by = pts["BI+FO"]
        ex, ey = pts["EvoPress"]
        ax1.annotate(
            "",
            xy=(ex, ey + 0.14), xytext=(bx, by - 0.14),
            arrowprops=dict(arrowstyle="->,head_width=0.14,head_length=0.20", color=col, lw=0.85, ls="--", alpha=0.55),
            zorder=2,
        )
        for mname, (mk, sz, bold) in method_styles.items():
            px, py = pts[mname]
            fc = col if mname != "Uniform" else "white"
            ec = "white" if mname != "Uniform" else col
            ew = 0.8 if mname != "Uniform" else 1.25
            ax1.scatter(px, py, c=fc, marker=mk, s=sz, edgecolors=ec, linewidths=ew, zorder=5 if bold else 4)

    # Direct clean labels (zero overlaps!)
    ann_a = [
        # Qwen (top series, vermilion)
        ("qwen", "BI+FO",    (14.70, 61.18), "BI+FO",    VERMILION, "left",   True,  False),
        ("qwen", "FO-rank",  (13.55, 60.58), "FO-rank",  INK,       "left",   False, True),
        ("qwen", "EvoPress", (13.40, 56.95), "EvoPress", VERMILION, "left",   True,  True),
        ("qwen", "OWL",      (17.15, 58.05), "OWL",      INK,       "left",   False, True),
        ("qwen", "Uniform",  (17.20, 59.58), "Uniform",  INK2,      "left",   False, True),
        # Llama (lower series, navy)
        ("llama", "BI+FO",    (15.25, 58.15), "BI+FO",    NAVY,      "left",   True,  False),
        ("llama", "OWL",      (15.72, 56.50), "OWL",      INK,       "left",   False, False),
        ("llama", "FO-rank",  (13.45, 55.25), "FO-rank",  INK,       "left",   False, True),
        ("llama", "EvoPress", (14.70, 53.55), "EvoPress", NAVY,      "left",   True,  True),
        ("llama", "Uniform",  (19.65, 54.45), "Uniform",  INK2,      "right",  False, False),
    ]
    for mkey, mname, (tx, ty), txt, col, ha, is_bold, use_l in ann_a:
        px, py = pa[mkey][mname]
        ax1.annotate(
            txt, xy=(px, py), xytext=(tx, ty),
            fontsize=5.4, color=col, fontweight="semibold" if is_bold else "normal",
            ha=ha, va="center", arrowprops=leader if use_l else None, zorder=6,
        )

    # Series badges directly inside Panel (a)
    ax1.text(19.95, 61.35, "Qwen2.5-7B-Inst.", fontsize=6.0, color=VERMILION, fontweight="semibold", ha="right", va="top")
    ax1.text(19.95, 52.75, "Llama-3.1-8B", fontsize=6.0, color=NAVY, fontweight="semibold", ha="right", va="bottom")

    ax1.set_xlabel("WikiText-2 PPL (← lower is better)")
    ax1.set_ylabel("Seven-task accuracy (%)")
    ax1.set_title("(a) Lowest PPL loses accuracy (40% FFN)", pad=6)
    ax1.set_xlim(13.1, 20.3)
    ax1.set_ylim(52.3, 62.0)
    ax1.set_xticks([14, 16, 18, 20])
    style_axes(ax1, grid_axis="both")

    # ================= Panel (b): Accuracy recovered per nat by band =================
    b_models, b_res = load_panel_b()
    x = np.arange(len(b_models))
    w = 0.19
    band_specs = [
        ("single", "Single", SLATE_CLOUD, -1.5 * w),
        ("early",  "Early",  PLUM,        -0.5 * w),
        ("mid",    "Middle", NAVY,         0.5 * w),
        ("late",   "Late",   VERMILION,    1.5 * w),
    ]
    for g, lab, col, dx in band_specs:
        vals = [b_res[k][g] for k, _ in b_models]
        bars = ax2.bar(x + dx, vals, w, color=col, edgecolor="white", linewidth=0.5, label=lab, zorder=3)
        if g == "mid":
            for bar, v in zip(bars, vals):
                ax2.text(
                    bar.get_x() + bar.get_width() / 2, v + 0.45, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=5.8, color=NAVY, fontweight="semibold",
                )

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in b_models], fontsize=6.6)
    ax2.set_ylabel("Accuracy per nat (pp / nat)")
    ax2.set_title("(b) Conversion rate by depth band", pad=6)
    ax2.set_ylim(0, 24.5)
    ax2.set_yticks([0, 5, 10, 15, 20])
    ax2.legend(loc="upper left", ncol=2, frameon=False, fontsize=5.6,
               columnspacing=0.8, handletextpad=0.3, handlelength=1.1, bbox_to_anchor=(0.0, 1.01))
    style_axes(ax2, grid_axis="y")

    # ================= Panel (c): 16 models sorted by BI_med =================
    rows = sorted(load_b2_models(), key=lambda r: r["bi_med"])  # ascending so largest at top
    prospective = {"nemo", "llama32"}  # only models that tested the >= 1.5 rule after it was set
    win_style = {
        "mid":   (NAVY, "o", "Middle (11)"),
        "late":  (VERMILION, "s", "Late (3)"),
        "early": (PLUM, "^", "Early (2)"),
    }

    ax3.axvspan(1.5, 3.32, color=POS_BG, lw=0, zorder=0)
    ax3.axvline(1.5, color=NAVY, ls="--", lw=0.9, zorder=1)
    ax3.axvline(1.0, color=SPINE, ls=":", lw=0.7, zorder=1)

    ys = np.arange(len(rows))
    seen = set()
    ylabels = []
    for yi, r in zip(ys, rows):
        col, mk, leg = win_style[r["win"]]
        lbl = leg if r["win"] not in seen else None
        seen.add(r["win"])
        is_p = r["key"] in prospective
        ax3.plot([0.5, r["bi_med"]], [yi, yi], color=GRID, lw=0.8, zorder=1)
        ax3.scatter(
            r["bi_med"], yi, c=col, marker=mk, s=26 if not is_p else 34,
            edgecolors=INK if is_p else "white", linewidths=1.05 if is_p else 0.65,
            zorder=4, label=lbl,
        )
        name = r["label"].replace("Qwen2.5 (base)", "Qwen2.5-base").replace("Llama-3.1-8B", "Llama-3.1-8B")
        ylabels.append(f"{name}*" if is_p else name)

    ax3.text(3.26, 0.25, r"$\geq 1.5$: 9/9 middle" + "\n(* tested after the\nthreshold was set)", fontsize=5.3,
             color=NAVY, fontweight="semibold", ha="right", va="bottom", linespacing=1.2)

    ax3.set_yticks(ys)
    ax3.set_yticklabels(ylabels, fontsize=5.35)
    for tick_lbl in ax3.get_yticklabels():
        if tick_lbl.get_text().endswith("*"):
            tick_lbl.set_fontweight("semibold")
            tick_lbl.set_color(INK)
    ax3.set_xlabel(r"Dense $\mathrm{BI}_{\mathrm{med}}$ (Mid / Late)")
    ax3.set_title("(c) Band shifts across 16 models", pad=6)
    ax3.set_xlim(0.55, 3.32)
    ax3.set_ylim(-0.7, len(rows) - 0.3)
    ax3.set_xticks([1.0, 1.5, 2.0, 2.5, 3.0])
    h3, l3 = ax3.get_legend_handles_labels()
    order3 = [l3.index(x) for x in ("Middle (11)", "Late (3)", "Early (2)")]
    ax3.legend([h3[i] for i in order3], [l3[i] for i in order3], loc="lower right",
               bbox_to_anchor=(1.01, 0.29), frameon=True,
               facecolor="white", edgecolor="#E5E7EB", framealpha=0.92,
               fontsize=5.35, handletextpad=0.25, labelspacing=0.25, borderpad=0.25)
    style_axes(ax3, grid_axis="x")

    fig.tight_layout(w_pad=1.05)
    fig.savefig("paper/fig_teaser.pdf", bbox_inches="tight")
    fig.savefig("paper/fig_teaser.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("Saved paper/fig_teaser.pdf")


if __name__ == "__main__":
    main()
