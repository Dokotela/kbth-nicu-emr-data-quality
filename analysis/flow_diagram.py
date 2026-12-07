"""Figure 1 - record retrieval and selection flow diagram.

Visual style follows the study team's own slide version (dark navy boxes, white
bold text, small outlined month boxes, green terminal box, italic parentheticals).
Content follows STROBE/RECORD: exclusions are shown as side boxes with counts and
reasons, which the slide version lacked.

Numbers and their sources:
  893 admitted 1 Jul - 31 Dec 2022 = 1025 (1 Jun - 31 Dec) - 132 (June admissions).
      June was a contingency month in the sampling protocol and was not needed,
      because July alone yielded >37 retrievable folders. Source: study team, 2026-08-16.
  548 not retrieved = 893 - 345. Reasons from the study team: folder not located in
      department's storage; folder taken home by parents after review.
  345 retrieved, per month Jul 72 / Aug 51 / Sep 49 / Oct 58 / Nov 56 / Dec 59
      (sums to 345 - verified).
  222 selected = 37 per month x 6 months (verified against PB.csv / EMR.csv
      'Month Record': 37 charts in each of July-December).
  221 analysed = 222 - pair 072, excluded during data cleaning: its EMR extraction
      used another newborn's hospital ID (see pair_corrections.py).

Writes analysis/figures/fig0_flow_diagram.png and logs every derived number
incrementally to analysis/figures/flow_diagram_numbers.tsv.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrow, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
sys.path.insert(0, os.path.dirname(HERE))
import pair_corrections  # noqa: E402

# "portal" renders the same layout small enough for JMIR's uploader, which
# rejects any PNG over 1200x1200 px.  Only the dpi changes, so the diagram is
# re-rendered rather than resampled and every rule and glyph stays sharp.
PROFILE = os.environ.get("FIGPROFILE", "print")
MAXPX = 1200 if PROFILE == "portal" else None
if PROFILE == "portal":
    FIG = os.path.join(HERE, "figures_portal")
os.makedirs(FIG, exist_ok=True)

NAVY = "#1f3864"        # main boxes, matching the team's slide version
GREEN = "#2f7d5b"       # terminal box
MONTH_EDGE = "#2f6169"  # outlined month boxes
GREY_FILL, GREY_EDGE, INK = "#f5f5f5", "#9a9a9a", "#1a1a1a"

# ---------------- derived numbers (logged, not hard-coded twice) ----------------
ADM_JUN_DEC = 1025
ADM_JUNE = 132
ADM = ADM_JUN_DEC - ADM_JUNE            # 893
PER_MONTH = {"July": 72, "Aug": 51, "Sept": 49, "Oct": 58, "Nov": 56, "Dec": 59}
RETRIEVED = sum(PER_MONTH.values())      # 345
NOT_RETRIEVED = ADM - RETRIEVED          # 548
PER_MONTH_SEL, N_MONTHS = 37, 6
SELECTED = PER_MONTH_SEL * N_MONTHS      # 222
NOT_SELECTED = RETRIEVED - SELECTED      # 123
EXCLUDED = len(pair_corrections.DROP_PAIRS)  # 1
ANALYSED = SELECTED - EXCLUDED           # 221

log = open(os.path.join(FIG, "flow_diagram_numbers.tsv"), "w")
log.write("quantity\tvalue\tderivation\n")
log.flush()
for name, val, how in [
    ("admitted_jun_dec_2022", ADM_JUN_DEC, "study team"),
    ("admitted_june_2022", ADM_JUNE, "study team"),
    ("admitted_jul_dec_2022", ADM, f"{ADM_JUN_DEC} - {ADM_JUNE}"),
    ("folders_retrieved", RETRIEVED, "sum of per-month retrieved"),
    ("folders_not_retrieved", NOT_RETRIEVED, f"{ADM} - {RETRIEVED}"),
    ("selected", SELECTED, f"{PER_MONTH_SEL} x {N_MONTHS}"),
    ("not_selected", NOT_SELECTED, f"{RETRIEVED} - {SELECTED}"),
    ("excluded_data_cleaning", EXCLUDED, "pair_corrections.DROP_PAIRS"),
    ("analysed", ANALYSED, f"{SELECTED} - {EXCLUDED}"),
    ("retrieval_rate_pct", round(100 * RETRIEVED / ADM, 1), f"{RETRIEVED}/{ADM}"),
]:
    log.write(f"{name}\t{val}\t{how}\n")
    log.flush()
    print(f"{name} = {val}   [{how}]", flush=True)
log.close()

assert RETRIEVED == 345 and ADM == 893 and NOT_RETRIEVED == 548 and SELECTED == 222
assert ANALYSED == 221

# ---------------- layout ----------------
fig, ax = plt.subplots(figsize=(10.0, 13.1))
ax.set_xlim(0, 100)
ax.set_ylim(114, 0)          # y increases downward
ax.axis("off")

SPINE_X, MAIN_W = 33, 48
EXC_X0, EXC_W = 62, 36
LW = 1.3


def nbox(y0, h, main, fill=NAVY, sub=None, x0=None, w=None, fs=11.5):
    """Filled box: bold white main text, optional italic sub-line."""
    x0 = SPINE_X - MAIN_W / 2 if x0 is None else x0
    w = MAIN_W if w is None else w
    ax.add_patch(FancyBboxPatch((x0, y0), w, h,
                                boxstyle="round,pad=0,rounding_size=0.7",
                                linewidth=0, facecolor=fill, zorder=2))
    cy = y0 + h / 2 - (1.5 if sub else 0)
    ax.text(x0 + w / 2, cy, main, ha="center", va="center", color="white",
            fontsize=fs, fontweight="bold", linespacing=1.5, zorder=3)
    if sub:
        ax.text(x0 + w / 2, y0 + h - 2.4, sub, ha="center", va="center",
                color="white", fontsize=fs - 1.8, style="italic", zorder=3)
    return y0 + h


def ebox(y0, h, text):
    """Side exclusion box: light fill, grey border, dark left-aligned text."""
    ax.add_patch(FancyBboxPatch((EXC_X0, y0), EXC_W, h,
                                boxstyle="round,pad=0,rounding_size=0.7",
                                linewidth=1.0, facecolor=GREY_FILL,
                                edgecolor=GREY_EDGE, zorder=2))
    ax.text(EXC_X0 + 1.8, y0 + h / 2, text, ha="left", va="center", color=INK,
            fontsize=9.6, linespacing=1.5, zorder=3)


def down(y_from, y_to, x=None):
    x = SPINE_X if x is None else x
    ax.add_patch(FancyArrow(x, y_from, 0, y_to - y_from - 0.7,
                            width=0.10, head_width=1.15, head_length=0.7,
                            length_includes_head=True, color=INK, zorder=1))


def line(x0, y0, x1, y1):
    ax.plot([x0, x1], [y0, y1], color=INK, linewidth=LW, zorder=1,
            solid_capstyle="round")


def tee(y_at, y_box, h, text):
    """Horizontal branch off the spine into a side exclusion box."""
    line(SPINE_X, y_at, EXC_X0 - 1.1, y_at)
    ax.add_patch(FancyArrow(EXC_X0 - 1.1, y_at, 0.8, 0,
                            width=0.10, head_width=1.15, head_length=0.7,
                            length_includes_head=True, color=INK, zorder=1))
    ebox(y_box, h, text)


# ---- tier 1: admitted ----
nbox(3, 9.5, f"Number of newborns admitted from\n1st July to 31st December 2022\nN = {ADM}")
down(12.5, 23)
tee(17.5, 11.5, 11.5,
    f"Folders not retrieved (n = {NOT_RETRIEVED})\n"
    "•  Folder not located in department's storage\n"
    "•  Folder taken home by parents after\n     review rather than returned")

# ---- tier 2: retrieved ----
nbox(23, 9.5, "Total number of eligible newborns\nwhose records were retrieved\n"
     f"n = {RETRIEVED}")
down(32.5, 38)

# ---- tier 3: per-month header ----
nbox(38, 5.5, "Number retrieved per month", fs=11.5)
line(SPINE_X, 43.5, SPINE_X, 46.0)

# ---- tier 4: month boxes ----
MX0, MX1, MTOP, MH = 5.0, 61.0, 49.0, 7.0
n_m = len(PER_MONTH)
gap = 1.4
bw = (MX1 - MX0 - gap * (n_m - 1)) / n_m
centres = [MX0 + i * (bw + gap) + bw / 2 for i in range(n_m)]
line(centres[0], 46.0, centres[-1], 46.0)                      # distributor
for cx, (m, n) in zip(centres, PER_MONTH.items()):
    line(cx, 46.0, cx, MTOP - 0.2)
    ax.add_patch(FancyBboxPatch((cx - bw / 2, MTOP), bw, MH,
                                boxstyle="round,pad=0,rounding_size=0.6",
                                linewidth=1.2, facecolor="white",
                                edgecolor=MONTH_EDGE, zorder=2))
    ax.text(cx, MTOP + MH / 2, f"{m}\nn = {n}", ha="center", va="center",
            color=INK, fontsize=9.8, linespacing=1.5, zorder=3)
    line(cx, MTOP + MH, cx, 59.5)                              # into collector
line(centres[0], 59.5, centres[-1], 59.5)                      # collector
down(59.5, 65.5)

tee(62.5, 58.5, 8.5,
    f"Not selected (n = {NOT_SELECTED})\n"
    "Retrieved folders exceeded the 37 per\n"
    "month required by the sampling protocol")

# ---- tier 5: selected per month ----
nbox(65.5, 9.0, "Number randomly selected for\ninclusion in study, per month\n"
     f"n = {PER_MONTH_SEL}")
down(74.5, 80)

# ---- tier 6: total included ----
nbox(80, 8.0, f"Total number included in study\nn = {SELECTED}")
down(88, 99.5)

tee(93.5, 89.0, 9.0,
    f"Excluded during data cleaning (n = {EXCLUDED})\n"
    "EMR data were extracted under another\n"
    "newborn's hospital ID (duplicate record)")

# ---- tier 7: analysed ----
nbox(99.5, 9.5, f"Total number included in analyses\nn = {ANALYSED}", fill=GREEN,
     sub="(Each newborn contributed a PBR and an EMR)")

ax.text(SPINE_X - MAIN_W / 2, 111.5,
        f"A total of {ADM_JUN_DEC:,} newborns were admitted between 1 June and 31 December 2022. "
        f"The {ADM_JUNE} admitted in June fall outside the 6-month\n"
        "study period (July–December 2022) and are excluded from the denominator. June was retained "
        "in the sampling protocol only as a\ncontingency month, and was not required because July "
        f"alone yielded more retrievable folders than the {PER_MONTH_SEL} needed.",
        ha="left", va="top", fontsize=8.6, color="#555555", linespacing=1.5)

fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
out = os.path.join(FIG, "fig0_flow_diagram.png")
# matplotlib's tight bbox does not land on the visible ink, which left the diagram
# sitting off-centre. Crop to the actual ink and re-pad evenly.
import numpy as np
from PIL import Image


def render(dpi):
    """Write the PNG at `dpi`, cropped to the ink and evenly re-padded."""
    fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    pad = int(round(0.3 * dpi))  # 0.3 in of white margin on every side
    im = Image.open(out).convert("RGB")
    a = np.array(im.convert("L"))
    ink = a < 245
    cols, rows = ink.any(axis=0), ink.any(axis=1)
    l, r = int(cols.argmax()), int(len(cols) - 1 - cols[::-1].argmax())
    t, b = int(rows.argmax()), int(len(rows) - 1 - rows[::-1].argmax())
    cropped = im.crop((l, t, r + 1, b + 1))
    canvas = Image.new("RGB", (cropped.width + 2 * pad, cropped.height + 2 * pad), "white")
    canvas.paste(cropped, (pad, pad))
    canvas.save(out, dpi=(int(round(dpi)), int(round(dpi))))
    return canvas


if MAXPX is None:
    canvas = render(300)
else:
    # the tight bbox and the ink crop both move the final size, so converge on a
    # dpi that lands just inside the cap instead of guessing one.
    dpi = 100.0
    for _ in range(8):
        canvas = render(dpi)
        big = max(canvas.width, canvas.height)
        print(f"  fit pass: dpi={dpi:.1f} -> {canvas.width}x{canvas.height}", flush=True)
        if MAXPX - 15 <= big <= MAXPX:
            break
        dpi *= (MAXPX - 6) / big
    assert max(canvas.width, canvas.height) <= MAXPX, "flow diagram still over the cap"
plt.close(fig)

chk = np.array(Image.open(out).convert("L")) < 245
c = chk.any(axis=0)
lm = int(c.argmax())
rm = int(len(c) - 1 - c[::-1].argmax())
print(f"wrote {out} {os.path.getsize(out)} bytes  {canvas.width}x{canvas.height}", flush=True)
print(f"margins: left {lm}px  right {len(c) - 1 - rm}px", flush=True)
