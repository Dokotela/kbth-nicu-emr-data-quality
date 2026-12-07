"""Corrected figures in the approved house style (2x2 vertical panels per domain,
% labels nudged OUTWARD from group center so blue/orange labels never collide,
thin 95% CI whiskers, top legend). Authoritative figure script — writes the
canonical fig1_completeness / fig2_validity / fig3_agreement / fig4_pooled PNGs.
Run from anywhere: `python analysis/plots.py` (paths are self-relative)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")

# ---- output profile -------------------------------------------------------
# "print"  : the canonical 300-dpi manuscript figures (unchanged).
# "portal" : JMIR's submission uploader rejects any PNG larger than 1200x1200
#            px.  Downscaling the 300-dpi rasters would blur every data label,
#            so the portal pack is RE-RENDERED: the canvas shrinks (S) by more
#            than the type does (FS), which makes the text proportionally
#            larger, and the dpi is then set so the long side lands on 1200 px.
PROFILE = os.environ.get("FIGPROFILE", "print")
if PROFILE == "portal":
    S, FS, MAXPX = 0.60, 0.80, 1200
    FIG = os.path.join(HERE, "figures_portal")
    # type is proportionally larger on the small canvas, so the margins, the
    # panel spacing and the outward label nudge all have to open up to match.
    # tuned against results/figure_label_overlaps_portal.tsv: this is the
    # largest data-label size that leaves zero colliding label pairs.
    ANNOT = 7.5   # "no values recorded" notes: bumped so they stay readable
    NUDGE = float(os.environ.get("FIGNUDGE", 0.07))
    LFS = float(os.environ.get("FIGLFS", 0.60))
    ADJ_GRID = dict(left=0.09, right=0.995, top=0.91, bottom=0.17,
                    hspace=0.62, wspace=0.22)
    ADJ_WIDE = dict(left=0.075, right=0.99, top=0.85, bottom=0.22, wspace=0.30)
else:
    S, FS, MAXPX = 1.0, 1.0, None
    ANNOT = 6.5
    NUDGE = 0.08
    LFS = 1.0
    ADJ_GRID = dict(left=0.06, right=0.99, top=0.94, bottom=0.14,
                    hspace=0.55, wspace=0.16)
    ADJ_WIDE = dict(left=0.05, right=0.99, top=0.90, bottom=0.16, wspace=0.22)
os.makedirs(FIG, exist_ok=True)

def F(pt):
    """Font size in points, scaled for the active profile."""
    return pt * FS


def L(pt):
    """Font size for the small in-plot data labels (own scale: these are the
    ones that collide first when the canvas shrinks)."""
    return pt * LFS

AUDIT = open(os.path.join(HERE, "results", f"figure_label_overlaps_{PROFILE}.tsv"), "w")
AUDIT.write("figure\tpanel\ttext_a\ttext_b\toverlap_px\n")
AUDIT.flush()


def audit_labels(fig, name, dpi):
    """Report every pair of data labels whose rendered boxes intersect.

    Shrinking the canvas makes the type proportionally larger, so collisions
    that do not exist at 300 dpi can appear in the portal pack.  Checking the
    real text extents beats eyeballing the PNG.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    hits = 0
    for pi, ax in enumerate(fig.axes):
        boxes = []
        for t in ax.texts:
            if not t.get_text().strip():
                continue
            boxes.append((t.get_text().replace("\n", " "), t.get_window_extent(renderer=r)))
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                (ta, ba), (tb, bb) = boxes[i], boxes[j]
                ox = min(ba.x1, bb.x1) - max(ba.x0, bb.x0)
                oy = min(ba.y1, bb.y1) - max(ba.y0, bb.y0)
                if ox > 0 and oy > 0:
                    scale = dpi / fig.dpi
                    AUDIT.write(f"{name}\t{pi}\t{ta}\t{tb}\t{round(ox * scale, 1)}\n")
                    AUDIT.flush()
                    hits += 1
    return hits


def save(fig, name):
    """Save at the profile's dpi and report the real pixel size."""
    w_in, h_in = fig.get_size_inches()
    dpi = 300 if MAXPX is None else MAXPX / max(w_in, h_in)
    hits = audit_labels(fig, name, dpi)
    path = os.path.join(FIG, name)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    flag = "OK" if hits == 0 else f"{hits} LABEL OVERLAP(S)"
    print(f"saved {name}  {round(w_in * dpi)}x{round(h_in * dpi)}px  dpi={dpi:.1f}  {flag}",
          flush=True)
DOMAINS = ["Delivery", "Maternal", "Neonatal", "Admission"]
BLUE, ORANGE, GREEN = "#3b6fb0", "#e08a1e", "#3a9d6b"
W = 0.4          # bar width
DX = NUDGE       # outward label nudge from each bar center

def whisker(ax, x, pct, lo, hi, color="#333"):
    ax.errorbar(x, pct, yerr=[[max(0, pct - lo)], [max(0, hi - pct)]],
                fmt="none", ecolor=color, elinewidth=0.9 * FS, capsize=2.5 * FS, zorder=3)

def paired_panel(ax, d, title, pcolL, ncolL, pctL, loL, hiL, pcolR, ncolR, pctR, loR, hiR,
                 dagger_col=None, sub_col=None):
    """Two-series (PBR blue / EMR orange) vertical bars for one domain."""
    for j, r in d.iterrows():
        # PBR (left bar), label nudged LEFT; EMR (right bar), label nudged RIGHT
        for off, col, pctc, loc, hic, ldx in [
            (-W/2, BLUE, pctL, loL, hiL, -DX),
            (+W/2, ORANGE, pctR, loR, hiR, +DX)]:
            pct = r[pctc]
            ax.bar(j + off, pct, W, color=col, zorder=2)
            whisker(ax, j + off, pct, r[loc], r[hic])
            lab = f"{pct:.1f}%"
            ax.text(j + off + ldx, r[hic] + 1.5, lab, ha="center", va="bottom", fontsize=L(8.5))
    labs = [str(v) + (" †" if (dagger_col is not None and r[dagger_col]) else "")
            for v, (_, r) in zip(d["variable"], d.iterrows())]
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels(labs, rotation=35, ha="right", fontsize=F(9.5))
    ax.set_ylim(0, 122)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlim(-0.7, len(d) - 0.3)
    ax.set_title(f"{title} data", fontsize=F(14), pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.6 * FS, zorder=0)

def top_legend(fig, labels_colors):
    fig.legend(handles=[Patch(color=c, label=l) for l, c in labels_colors],
               loc="upper center", ncol=len(labels_colors), frameon=False,
               fontsize=F(12), bbox_to_anchor=(0.5, 0.995))

def caption(fig, txt):
    # The portal pack carries no in-figure footnote: JMIR takes the caption from
    # the manuscript, so repeating it inside the image only costs plot area.
    if PROFILE == "portal":
        return
    fig.text(0.5, 0.005, txt, ha="center", fontsize=F(9), color="#555")

# ---------------- Figure 1: completeness ----------------
comp = pd.read_csv(os.path.join(RES, "completeness.csv"))
N = int(comp["n"].iloc[0])  # paired charts analysed
assert (comp["n"] == N).all()
comp["ns"] = comp["bh_q_midp"] >= 0.05
fig, axes = plt.subplots(2, 2, figsize=(15 * S, 11 * S))
for ax, dom in zip(axes.ravel(), DOMAINS):
    d = comp[comp["domain"] == dom].reset_index(drop=True)
    paired_panel(ax, d, dom, None, None, "pb_pct", "pb_lo", "pb_hi",
                 None, None, "emr_pct", "emr_lo", "emr_hi", dagger_col="ns")
    ax.set_ylabel("Completeness (%)", fontsize=F(11))
top_legend(fig, [("Paper record (PBR)", BLUE), ("EMR", ORANGE)])
caption(fig, "† PBR–EMR difference not statistically significant (Benjamini-Hochberg–adjusted "
             f"McNemar test).  Whiskers are 95% Wilson CIs.  n={N} per variable.")
fig.subplots_adjust(**ADJ_GRID)
save(fig, "fig1_completeness.png")

# ---------------- Figure 2: validity among present ----------------
val = pd.read_csv(os.path.join(RES, "validity.csv"))
fig, axes = plt.subplots(2, 2, figsize=(15 * S, 11 * S))
for ax, dom in zip(axes.ravel(), DOMAINS):
    d = val[val["domain"] == dom].reset_index(drop=True)
    for j, r in d.iterrows():
        for off, col, pctc, loc, hic, nc, ldx in [
            (-W/2, BLUE, "pb_pct", "pb_lo", "pb_hi", "pb_n_present", -DX),
            (+W/2, ORANGE, "emr_pct", "emr_lo", "emr_hi", "emr_n_present", +DX)]:
            pct = r[pctc]
            if pd.isna(pct) or int(r[nc]) == 0:
                ax.text(j + off, 3, "no values\nrecorded", rotation=90, ha="center",
                        va="bottom", fontsize=F(ANNOT), color="#999")
                continue
            ax.bar(j + off, pct, W, color=col, zorder=2)
            whisker(ax, j + off, pct, r[loc], r[hic])
            ax.text(j + off + ldx, r[hic] + 1.5, f"{pct:.0f}%\nn={int(r[nc])}",
                    ha="center", va="bottom", fontsize=L(7.5), linespacing=1.05)
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels(d["variable"], rotation=35, ha="right", fontsize=F(9.5))
    ax.set_ylim(0, 128); ax.set_yticks(range(0, 101, 20)); ax.set_xlim(-0.7, len(d) - 0.3)
    ax.set_ylabel("Validity among present (%)", fontsize=F(11))
    ax.set_title(f"{dom} data", fontsize=F(14), pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.6 * FS, zorder=0)
top_legend(fig, [("Paper record (PBR)", BLUE), ("EMR", ORANGE)])
caption(fig, "Validity assessed only among charts where the value was present; n is that per-source "
             "denominator (small n → wide CI).  Whiskers are 95% Wilson CIs.")
fig.subplots_adjust(**ADJ_GRID)
save(fig, "fig2_validity.png")

# ---------------- Figure 3: agreement with paper (co-present) ----------------
agr = pd.read_csv(os.path.join(RES, "agreement.csv"))
fig, axes = plt.subplots(2, 2, figsize=(15 * S, 11 * S))
for ax, dom in zip(axes.ravel(), DOMAINS):
    d = agr[agr["domain"] == dom].reset_index(drop=True)
    for j, r in d.iterrows():
        if int(r["n_both"]) == 0 or pd.isna(r["agree_pct"]):
            ax.text(j, 3, "no co-present\ncharts", rotation=90, ha="center",
                    va="bottom", fontsize=F(ANNOT), color="#999")
            continue
        pct = r["agree_pct"]
        ax.bar(j, pct, W*1.2, color=GREEN, zorder=2)
        whisker(ax, j, pct, r["agree_lo"], r["agree_hi"])
        # value + n
        ax.text(j, r["agree_hi"] + 1.5, f"{pct:.0f}%", ha="center", va="bottom", fontsize=L(8.5))
        # kappa annotation for categorical fields with a usable kappa
        if pd.notna(r["kappa"]) and str(r["kappa_note"]) == "ok":
            ax.text(j, 4, f"κ={r['kappa']:.2f}", ha="center", va="bottom",
                    fontsize=L(8), color="#222", rotation=90)
        ax.text(j, r["agree_hi"] + 8.5, f"n={int(r['n_both'])}", ha="center", va="bottom",
                fontsize=L(7), color="#666")
    small = d["n_both"] < 20
    labs = [str(v) + (" *" if s else "") for v, s in zip(d["variable"], small)]
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels(labs, rotation=35, ha="right", fontsize=F(9.5))
    ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); ax.set_xlim(-0.7, len(d) - 0.3)
    ax.set_ylabel("Agreement with paper (%)", fontsize=F(11))
    ax.set_title(f"{dom} data", fontsize=F(14), pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.6 * FS, zorder=0)
caption(fig, "Agreement among charts where BOTH sources recorded a value (n = co-present denominator).  "
             "κ = Cohen kappa (categorical fields).  * n<20, estimate imprecise.  Whiskers are 95% Wilson CIs.")
fig.subplots_adjust(**{**ADJ_GRID, "top": ADJ_GRID["top"] + 0.01})
save(fig, "fig3_agreement.png")

# ---------------- Figure 4: pooled by domain ----------------
pool = pd.read_csv(os.path.join(RES, "domain_pooled.csv"))
scopes = [s for s in ["Delivery", "Maternal", "Neonatal", "Admission", "Overall"]
          if s in set(pool["scope"])]
def prow(scope, metric, who):
    m = pool[(pool.scope == scope) & (pool.metric == metric) & (pool.pb_or_both == who)]
    return m.iloc[0] if len(m) else None

fig, axes = plt.subplots(1, 3, figsize=(17 * S, 6 * S))
x = np.arange(len(scopes))
# completeness + validity: paired; agreement: single
for ax, metric, ylab in [(axes[0], "completeness", "Completeness (%)"),
                         (axes[1], "validity", "Validity among present (%)")]:
    for off, who, col, ldx in [(-W/2, "PB", BLUE, -DX), (+W/2, "EMR", ORANGE, +DX)]:
        for i, sc in enumerate(scopes):
            r = prow(sc, metric, who)
            if r is None: continue
            ax.bar(i + off, r["pct"], W, color=col, zorder=2)
            whisker(ax, i + off, r["pct"], r["lo"], r["hi"])
            ax.text(i + off + ldx, r["hi"] + 1.5, f"{r['pct']:.0f}%", ha="center",
                    va="bottom", fontsize=L(8.5))
    ax.set_title(metric.capitalize() if metric == "completeness" else "Validity among present",
                 fontsize=F(13))
    ax.set_ylabel(ylab, fontsize=F(11))
axa = axes[2]
for i, sc in enumerate(scopes):
    r = prow(sc, "agreement", "both")
    if r is None: continue
    axa.bar(i, r["pct"], W*1.2, color=GREEN, zorder=2)
    whisker(axa, i, r["pct"], r["lo"], r["hi"])
    axa.text(i, r["hi"] + 1.5, f"{r['pct']:.0f}%", ha="center", va="bottom", fontsize=L(8.5))
axa.set_title("Agreement with paper", fontsize=F(13))
axa.set_ylabel("Agreement (%)", fontsize=F(11))
for ax in axes:
    ax.set_xticks(x); ax.set_xticklabels(scopes, rotation=25, ha="right", fontsize=F(10))
    ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.6 * FS, zorder=0)
top_legend(fig, [("Paper record (PBR)", BLUE), ("EMR", ORANGE)])
caption(fig, "Pooled proportions by domain (Σ successes / Σ opportunities) with 95% CIs.  "
             "Agreement is computed among co-present charts only.")
fig.subplots_adjust(**ADJ_WIDE)
save(fig, "fig4_pooled.png")
AUDIT.close()
print("ALL DONE", flush=True)
