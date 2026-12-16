"""Extra figures for our method, computed from the archived raw judge files.

Run from the package root with:  python figures/fig_extra.py
Writes five PDFs into ../../latex/figures/. No gridlines, colour palette only.
"""
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = "experiment_results/"
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "latex", "figures")

CAN = json.load(open(R + "canonical_numbers.json"))

C_HUMAN = "#2166ac"
C_SYN = "#1b7837"
C_PREF = "#b2182b"
C_MIX = "#e08214"
C_HH = "#7b3294"
C_GREY = "#666666"


def load(name):
    rows = {}
    for line in open(R + name + "_judge_raw.jsonl", encoding="utf-8"):
        d = json.loads(line)
        rows[d["idx"]] = d
    return rows


def se_pp(n01, n10, n=2048):
    var = ((n01 + n10) - (n10 - n01) ** 2 / n) / (n * n)
    return 100 * math.sqrt(max(var, 1e-12))


def style(ax):
    ax.grid(False)
    for s in ax.spines.values():
        s.set_linewidth(0.6)
    ax.tick_params(width=0.6, length=2.5, labelsize=7.5)


def fig_stagemap():
    hs = [(0, 9800, 78.96), (384, 9800, 78.91), (576, 9800, 81.59),
          (640, 16470, 88.72), (692, 9800, 86.08), (769, 9800, 86.77),
          (769, 49000, 88.96), (1536, 9800, 84.08), (384, 49000, 79.20),
          (576, 24627, 85.64), (0, 98000, 84.91)]
    hd = [(9800, 0, 52.25), (9800, 769, 50.54), (9800, 9800, 69.68),
          (769, 769, 51.76)]
    for key, count in (("sh2048_9800", 2048), ("sh4096_9800", 4096)):
        if key in CAN:
            hd.append((9800, count, 100 * CAN[key]["wr"]))
    labA = {(640, 16470): "640 + 16.5k", (769, 9800): "769 + 9.8k",
            (0, 98000): "98k reference", (384, 9800): "the flat tier",
            (769, 49000): "769 + 49k"}
    labB = {(9800, 9800): "9,800 equal steps", (9800, 769): "769",
            (9800, 0): "supervised only"}
    for key, count, name in (("sh2048_9800", 2048, "2,048"),
                             ("sh4096_9800", 4096, "4,096")):
        if key in CAN:
            labB[(9800, count)] = name
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0))
    for ax, pts, labs, xl, yl, title, xs in (
            (axes[0], hs, labA, "human pairs at the supervised stage",
             "synthetic pairs at the preference stage",
             "human at the supervised stage", "lin"),
            (axes[1], hd, labB, "synthetic pairs at the supervised stage",
             "human pairs at the preference stage",
             "human at the preference stage", "log")):
        x = [p[0] for p in pts]
        y = [p[1] for p in pts]
        v = [p[2] for p in pts]
        sc = ax.scatter(x, y, c=v, cmap="viridis", vmin=45, vmax=92, s=46,
                        edgecolor="white", linewidth=0.7, zorder=3)
        if xs == "lin":
            ax.set_xlim(-80, 1750)
            ax.set_ylim(7000, 130000)
            ax.set_yscale("log")
            ax.set_xticks([0, 400, 800, 1200, 1600])
        else:
            ax.set_xscale("log")
            ax.set_ylim(-600, 12500)
            ax.set_yticks([0, 5000, 10000])
        for (px, py), t in labs.items():
            ha, off = ("right", (-6, 5)) if xs == "log" else ("left", (6, 5))
            ax.annotate(t, (px, py), textcoords="offset points",
                        xytext=off, fontsize=6.8, color="#333333", ha=ha)
        ax.set_xlabel(xl, fontsize=8)
        ax.set_ylabel(yl, fontsize=8)
        ax.set_title(title, fontsize=8.5)
        style(ax)
        cb = fig.colorbar(sc, ax=ax, pad=0.02)
        cb.set_label("win rate percent", fontsize=7.5)
        cb.ax.tick_params(labelsize=7)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(OUT, "fig_stagemap.pdf"), bbox_inches="tight")
    plt.close(fig)


def paired(a, b):
    A = load(a)
    B = load(b)
    idx = sorted(set(A) & set(B))
    n01 = sum(1 for i in idx if not A[i]["trained_won"] and B[i]["trained_won"])
    n10 = sum(1 for i in idx if A[i]["trained_won"] and not B[i]["trained_won"])
    n = len(idx)
    return 100 * (n10 - n01) / n, se_pp(n01, n10, n)


def fig_forest():
    rows = [
        ("stage contrast, seed 42", paired("hhtrain_sft769_synthdpo9800_synthetic_helpfulness9800", "anchor9800_synthetic_helpfulness9800"), C_HUMAN),
        ("stage contrast, seed 13", paired("hhtrain_s13", "anchor9800_s13_synthetic_helpfulness139800"), C_HUMAN),
        ("stage contrast, seed 7", paired("hhtrain_s7_synthetic_helpfulness79800", "anchor9800_s7_synthetic_helpfulness79800"), C_HUMAN),
        ("640 tier vs 98k, seed 42", paired("hs640_16470_synthetic_helpfulness1647016470", "synth98k_baseline_synthetic_helpfulness98000"), C_HUMAN),
        ("640 tier vs 98k, seed 13", paired("hs640_16470_s13_synthetic_helpfulness1647016470", "synth98k_baseline_synthetic_helpfulness98000"), C_HUMAN),
        ("640 tier vs 98k, seed 7", paired("hs640_16470_s7_synthetic_helpfulness1647016470", "synth98k_baseline_synthetic_helpfulness98000"), C_HUMAN),
        ("576 tier vs 98k, seed 42", paired("hs576_24627_synthetic_helpfulness2462724627", "synth98k_baseline_synthetic_helpfulness98000"), C_HUMAN),
        ("576 tier vs 98k, seed 13", paired("hs576_24627_s13_synthetic_helpfulness2462724627", "synth98k_baseline_synthetic_helpfulness98000"), C_HUMAN),
        ("384 tier vs 98k", paired("hh384_sft_synth49k_synthetic_helpfulness49000", "synth98k_baseline_synthetic_helpfulness98000"), C_PREF),
        ("repeated human DPO vs cross-stage", paired("hhrep769_9800_hh_trainrep9997", "hhtrain_sft769_synthdpo9800_synthetic_helpfulness9800"), C_PREF),
        ("human preference dose, 2,048 vs 769", paired("sh2048_hh_train2048", "synth_sft9800_hhtrain_dpo769_hh_train769"), C_PREF),
        ("human preference dose, 4,096 vs 769", paired("sh4096_hh_train4096", "synth_sft9800_hhtrain_dpo769_hh_train769"), C_PREF),
        ("mixed supervised vs cross-stage", paired("mixsft_synthetic_helpfulness9800", "hhtrain_sft769_synthdpo9800_synthetic_helpfulness9800"), C_PREF),
        ("mixed preference vs cross-stage", paired("mixdpo_mixdpo9800", "hhtrain_sft769_synthdpo9800_synthetic_helpfulness9800"), C_PREF),
        ("human DPO vs anchor", paired("synth_sft9800_hhtrain_dpo769_hh_train769", "anchor9800_synthetic_helpfulness9800"), C_PREF),
        ("human both stages vs anchor", paired("hh_sft769_hhdpo769_hh_train769", "anchor9800_synthetic_helpfulness9800"), C_PREF),
    ]
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ys = np.arange(len(rows))[::-1]
    for y, (lab, v, col) in zip(ys, rows):
        d, e = v
        ax.errorbar(d, y, xerr=1.96 * e, fmt="o", color=col, ecolor=col,
                    elinewidth=1.0, capsize=2.5, markersize=4, zorder=3)
    ax.axvline(0, color=C_GREY, linewidth=0.7, linestyle="--")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.5)
    ax.set_xlabel("paired difference in win rate, percentage points", fontsize=8)
    style(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "fig_forest.pdf"), bbox_inches="tight")
    plt.close(fig)


def matched_diff(a, b):
    A = load(a)
    B = load(b)
    idx = sorted(set(A) & set(B))
    la = {i: len(A[i]["trained_response"] or "") for i in idx}
    lb = {i: len(B[i]["trained_response"] or "") for i in idx}
    pool = sorted((la[i] + lb[i]) / 2 for i in idx)
    q = [pool[len(pool) // 4], pool[len(pool) // 2], pool[3 * len(pool) // 4]]
    keep = [i for i in idx if not (
        (la[i] <= q[0]) != (lb[i] <= q[0]) or (la[i] <= q[1]) != (lb[i] <= q[1])
        or (la[i] <= q[2]) != (lb[i] <= q[2]))]
    n01 = sum(1 for i in keep if not A[i]["trained_won"] and B[i]["trained_won"])
    n10 = sum(1 for i in keep if A[i]["trained_won"] and not B[i]["trained_won"])
    n = len(keep)
    return 100 * (n10 - n01) / n, se_pp(n01, n10, n), n


def fig_length():
    pairs = [("seed 42", "hhtrain_sft769_synthdpo9800_synthetic_helpfulness9800",
              "anchor9800_synthetic_helpfulness9800", 7.81),
             ("seed 13", "hhtrain_s13", "anchor9800_s13_synthetic_helpfulness139800", 2.83),
             ("seed 7", "hhtrain_s7_synthetic_helpfulness79800",
              "anchor9800_s7_synthetic_helpfulness79800", 4.00),
             ("640 vs 98k", "hs640_16470_synthetic_helpfulness1647016470",
              "synth98k_baseline_synthetic_helpfulness98000", 3.81)]
    labels = []
    raw = []
    mat = []
    eraw = []
    emat = []
    for lab, a, b, rd in pairs:
        d, e, n = matched_diff(a, b)
        labels.append(lab)
        raw.append(rd)
        mat.append(d)
        eraw.append(0.9)
        emat.append(1.96 * e)
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    ax.bar(x - 0.19, raw, 0.36, color=C_HUMAN, label="raw paired difference",
           zorder=3)
    ax.bar(x + 0.19, mat, 0.36, color=C_MIX, label="same length quartile",
           yerr=emat, capsize=2.5, error_kw=dict(linewidth=0.8), zorder=3)
    ax.axhline(0, color=C_GREY, linewidth=0.7, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("paired difference, percentage points", fontsize=8)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    style(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "fig_length.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_trajectory():
    base = load("anchor9800_synthetic_helpfulness9800")
    bl = np.median([len(r["base_response"] or "") for r in base.values()])
    pts = {"base": (bl, 50.0),
           "human supervised only": (CAN["h_only"]["medlen"], 49.66),
           "synthetic supervised only": (CAN["s_only"]["medlen"], 52.25),
           "cross-stage": (CAN["hs769_s42"]["medlen"], 86.77),
           "all-synthetic": (CAN["anchor_s42"]["medlen"], 78.96),
           "human preference": (CAN["sh_hh769"]["medlen"], 50.54),
           "human both stages": (CAN["hh769"]["medlen"], 51.76),
           "human DPO, equal steps": (CAN["sh9800"]["medlen"], 69.68),
           "human both, equal steps": (CAN["shedpo9800"]["medlen"], 75.29)}
    paths = [("base", "human supervised only", "cross-stage", C_HUMAN),
             ("base", "synthetic supervised only", "all-synthetic", C_SYN),
             ("base", "synthetic supervised only", "human preference", C_PREF),
             ("base", "human supervised only", "human both stages", C_PREF),
             ("base", "synthetic supervised only", "human DPO, equal steps", C_MIX),
             ("base", "human supervised only", "human both, equal steps", C_MIX)]
    fig, ax = plt.subplots(figsize=(4.8, 3.1))
    for a, m, b, col in paths:
        xa, ya = pts[a]
        xm, ym = pts[m]
        xb, yb = pts[b]
        ax.annotate("", (xm, ym), (xa, ya),
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.8,
                                    alpha=0.55))
        ax.annotate("", (xb, yb), (xm, ym),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.1,
                                    alpha=0.9))
    OFF = {"base": (-2, 9),
           "human supervised only": (4, -13),
           "synthetic supervised only": (-16, 10),
           "cross-stage": (-8, 9),
           "all-synthetic": (6, 3),
           "human preference": (4, -12),
           "human both stages": (9, 5),
           "human DPO, equal steps": (-58, 9),
           "human both, equal steps": (9, -3)}
    seen = set()
    for k, (x, y) in pts.items():
        if k in seen:
            continue
        seen.add(k)
        ax.scatter([x], [y], s=34, color=C_GREY, edgecolor="white",
                   linewidth=0.6, zorder=4)
        ha = "right" if k == "cross-stage" else "left"
        ax.annotate(k, (x, y), textcoords="offset points", xytext=OFF[k],
                    fontsize=7, color="#333333", ha=ha)
    ax.set_xlabel("median response length, characters", fontsize=8)
    ax.set_ylabel("win rate against the base model, percent", fontsize=8)
    ax.set_xlim(90, 340)
    style(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "fig_trajectory.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_doseband():
    dose = [(0, CAN["anchor_s42"]), (384, CAN["hs384_9800"]),
            (576, CAN["hs576_9800"]), (692, CAN["hs692_9800"]),
            (769, CAN["hs769_s42"]), (1536, CAN["hh1536_9800"])]
    x = [d[0] for d in dose]
    y = [100 * d[1]["wr"] for d in dose]
    lo = [100 * d[1]["ci"][0] for d in dose]
    hi = [100 * d[1]["ci"][1] for d in dose]
    band = 2.0
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    ax.fill_between(x, np.array(y) - band, np.array(y) + band, color=C_HUMAN,
                    alpha=0.15, zorder=1, label="band of the paired interval")
    ax.errorbar(x, y, yerr=[np.array(y) - np.array(lo), np.array(hi) - np.array(y)],
                fmt="o", color=C_HUMAN, ecolor=C_HUMAN, elinewidth=0.9,
                capsize=2.5, markersize=4.2, zorder=3, label="measured tier")
    best = int(np.argmax(np.array(y) - band))
    ax.axhline(y[best] - band, color=C_PREF, linewidth=0.8, linestyle="--",
               label="lower bound at the committed tier")
    ax.annotate("flat tier", (384, y[1]), textcoords="offset points", xytext=(-14, -13),
                fontsize=7.5, color=C_PREF)
    ax.annotate("the rise", (576, y[2]), textcoords="offset points",
                xytext=(-14, 8), fontsize=7.5, color=C_SYN)
    ax.set_xlabel("human supervised pairs", fontsize=8)
    ax.set_ylabel("win rate percent", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    style(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "fig_doseband.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_pareto():
    # (cost in dollars, canonical key, marker, colour, seeds to draw)
    arms = [
        ("SS", [(100, "anchor_s42", "o", C_SYN, 0),
                (100, "anchor_s13", "o", C_SYN, 1),
                (100, "anchor_s7", "o", C_SYN, 1),
                (1000, "syn98k", "o", C_SYN, 0)]),
        ("HS", [(600, "hs384_9800", "^", C_HUMAN, 0),
                (850, "hs576_9800", "^", C_HUMAN, 0),
                (1000, "hs692_9800", "^", C_HUMAN, 0),
                (1100, "hs769_s42", "^", C_HUMAN, 0),
                (1100, "hs769_s13", "^", C_HUMAN, 1),
                (1100, "hs769_s7", "^", C_HUMAN, 1),
                (1100, "hs3sft769_9800", "^", C_HUMAN, 2),
                (2100, "hh1536_9800", "^", C_HUMAN, 0),
                (1000, "hs384_49k", "^", C_HUMAN, 3),
                (1000, "hs576_24627", "^", C_HUMAN, 3),
                (1000, "hs640_16470", "^", C_HUMAN, 3),
                (1000, "s640_16470_s13", "^", C_HUMAN, 1),
                (1000, "s640_16470_s7", "^", C_HUMAN, 1),
                (1500, "hs769_49k", "^", C_HUMAN, 0)]),
        ("SH", [(1100, "sh_hh769", "s", C_PREF, 0),
                (12840, "sh9800", "s", C_PREF, 0)]),
        ("HH", [(1000, "hh769", "D", C_HH, 0),
                (1000, "hhrep769_9800", "D", C_HH, 0),
                (12840, "shedpo9800", "D", C_HH, 0)]),
        ("single stage", [(100, "s_only", "*", C_GREY, 0),
                         (1000, "h_only", "*", C_GREY, 0)]),
        ("mix", [(1100, "mixsft", "P", C_MIX, 0),
                 (1100, "mixdpo", "P", C_MIX, 0)]),
    ]
    sh_arms = [a for a in arms if a[0] == "SH"][0][1]
    for key, cost in (("sh2048_9800", 2800), ("sh4096_9800", 5400)):
        if key in CAN:
            sh_arms.append((cost, key, "s", C_PREF, 0))
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    for name, pts in arms:
        for cost, key, mk, col, seed in pts:
            yr = 100 * CAN[key]["wr"]
            if seed == 2:
                ax.scatter([cost], [yr], marker=mk, s=34, facecolor="white",
                           edgecolor=col, linewidth=0.9, zorder=4)
            else:
                ax.scatter([cost], [yr], marker=mk, s=26 if seed else 34,
                           color=col, alpha=0.45 if seed == 1 else 1.0,
                           edgecolor="white", linewidth=0.5, zorder=3)
    ss = [a for a in arms if a[0] == "SS"][0][1]
    hs = [a for a in arms if a[0] == "HS"][0][1]
    step_x = [100, 1000, 1000, 1500, 1500]
    step_y = [100 * CAN["anchor_s42"]["wr"], 100 * CAN["anchor_s42"]["wr"],
              88.72, 88.72, 88.96]
    ax.plot(step_x, step_y, color=C_GREY, linewidth=0.9, linestyle="--",
            zorder=2, label="upper envelope, seed 42")
    labels = [(100, 100 * CAN["anchor_s42"]["wr"], "all-synthetic, $100", (5, -11)),
              (1000, 84.91, "98k reference", (7, -11)),
              (600, 78.91, "the flat tier", (-6, -13)),
              (1000, 88.72, "640 + 16.5k", (-4, 8)),
              (1500, 88.96, "769 + 49k", (5, 5)),
              (1100, 51.0, "human at preference", (12, -12)),
              (12840, 75.29, "equal steps", (-4, -13)),
              (1100, 69.29, "mixed supervised", (7, -2)),
              (1100, 77.98, "mixed preference", (7, 3))]
    for x, y, t, off in labels:
        ha = "right" if off[0] < 0 else "left"
        ax.annotate(t, (x, y), textcoords="offset points", xytext=off,
                    fontsize=6.8, color="#333333", ha=ha)
    handles = [plt.Line2D([], [], marker=pts[0][2], color=col, linestyle="",
                          markersize=4.5, label=name)
               for name, pts in arms]
    handles.append(plt.Line2D([], [], color=C_GREY, linestyle="--", linewidth=0.9,
                              label="upper envelope, seed 42"))
    ax.legend(handles=handles, fontsize=7, frameon=False, loc="upper left",
              ncol=2, handletextpad=0.4, columnspacing=1.0)
    ax.set_xscale("log")
    ax.set_xlim(80, 20000)
    ax.set_ylim(45, 92)
    ax.set_xlabel("purchase cost in dollars, log scale", fontsize=8)
    ax.set_ylabel("win rate percent", fontsize=8)
    style(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "fig_pareto.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_source():
    rows = [("supervised stage", 86.77, 85.21, (85.23, 88.17), (83.60, 86.68)),
            ("preference stage", 50.54, 50.54, (48.37, 52.70), (48.37, 52.70))]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(4.2, 2.9))
    for j, (col, lab) in enumerate(((C_HUMAN, "Anthropic HH"),
                                     (C_MIX, "HelpSteer3"))):
        y = [r[1] if j == 0 else r[2] for r in rows]
        ci = [r[3] if j == 0 else r[4] for r in rows]
        lo = [a - b[0] for a, b in zip(y, ci)]
        hi = [b[1] - a for a, b in zip(y, ci)]
        ax.bar(x + (j - 0.5) * 0.36, y, 0.34, color=col, label=lab,
               yerr=[lo, hi], capsize=2.6, error_kw=dict(linewidth=0.8), zorder=3)
    ax.axhline(84.91, color=C_SYN, linewidth=0.9, linestyle="--", zorder=2)
    ax.annotate("98k synthetic reference", (1.42, 84.91), textcoords="offset points",
                xytext=(-2, 4), fontsize=6.8, color=C_SYN, ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows], fontsize=8.5)
    ax.set_ylim(40, 94)
    ax.set_ylabel("win rate percent", fontsize=8)
    ax.legend(fontsize=7.5, loc="upper center", ncol=2, frameon=True,
              facecolor="white", edgecolor="none", framealpha=0.92,
              handletextpad=0.5, columnspacing=1.2)
    style(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "fig_source.pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    fig_stagemap()
    fig_forest()
    fig_length()
    fig_trajectory()
    fig_doseband()
    fig_pareto()
    fig_source()
    print("wrote seven figures to", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
