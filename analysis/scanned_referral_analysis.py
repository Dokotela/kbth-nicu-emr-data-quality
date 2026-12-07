"""Scanned NICU Referral Form analysis (co-author request, 2026-08-17).

Q1. How many EMRs had a scanned NICU Referral Form attached?
Q2. Is it statistically significant?  -- "significant" needs a comparison, and the
    one that matters for reviewer comments CW#13/14 is: among charts WITH a scan
    attached, was the information any more likely to be captured in the STRUCTURED
    EMR fields?  If not, the information was retrievable but not recorded, which is
    the point the reviewer is probing.

Presence is defined exactly as in analysis.py (kbth.py's cleaned frames, .notna()),
so these numbers are consistent with the rest of the paper.

Outputs (all written incrementally) to analysis/results/:
  scan_summary.tsv          -- headline proportion + chart-level comparison
  scan_by_variable.tsv      -- per-variable EMR completeness, scan vs no-scan, Fisher + BH
  scan_by_domain.tsv        -- per-domain pooled EMR completeness, scan vs no-scan
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
from scipy import stats

import statlib as S

print("Importing kbth (vetted cleaning pipeline)...", flush=True)
import kbth  # noqa: E402
print("kbth imported.\n", flush=True)

OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

DOMAINS = [
    ("Delivery",  ["Mode of Delivery", "Presentation", "Apgar Score 1 min", "Apgar Score 5 min", "Resuscitation"]),
    ("Maternal",  ["Mother's Age (YRS)", "Mother's Parity", "ANC Attendance", "Marital Status", "ANC Steroids Given"]),
    ("Neonatal",  ["Time of Birth (00:00)", "Sex", "Birth Weight (Kg)", "Maturity by Date",
                   "Maturity by Assessment", "Length (cm)", "OFC (cm)"]),
    ("Admission", ["Date Arrive at NICU", "Admission Weight (Kg)", "Adm Blood Sugar (mmol/L)",
                   "Adm Temp (?C)", "Adm Outcome", "Date of Adm Outcome", "Insured"]),
]
ALL_VARS = [(d, v) for d, vs in DOMAINS for v in vs]
DISPLAY = {"Adm Temp (?C)": "Adm Temp (degC)"}

pb, emr = kbth.pb_initial, kbth.emr_initial
RESUS = kbth.resuscitation_cols
N = len(emr)

SCAN_COL = "For EMR is Scanned NICU Ref Present"


def present(df, var):
    """presence mask, matching analysis.py (Resuscitation spans several columns)"""
    if var == "Resuscitation":
        return ~df[RESUS].isna().all(axis=1)
    return df[var].notna()


# ---- the scan indicator: raw extraction value, taken from kbth.emr_initial so it follows
# the corrected pairing (pair_corrections.py); reading EMR.csv by row position would not ----
assert emr[SCAN_COL].notna().all(), "scan indicator missing for some charts"
scan_raw = emr[SCAN_COL].astype(str).str.strip().str.lower()
assert set(scan_raw.unique()) <= {"yes", "no"}, f"unexpected values: {scan_raw.unique()}"
scan = (scan_raw == "yes").to_numpy()

n_scan = int(scan.sum())
n_noscan = int((~scan).sum())
pct, lo, hi = [v * 100 for v in S.wilson_ci(n_scan, N)]
print(f"Scanned referral form attached: {n_scan}/{N} = {pct:.1f}% (95% CI {lo:.1f}-{hi:.1f})")
print(f"  no scan: {n_noscan}\n", flush=True)

# ---- chart-level EMR structured completeness, scan vs no-scan ----
pres = np.column_stack([present(emr, v).to_numpy() for _, v in ALL_VARS])   # N x 24
chart_comp = pres.mean(axis=1) * 100
a, b = chart_comp[scan], chart_comp[~scan]

diff = a.mean() - b.mean()
t_stat, t_p = stats.ttest_ind(a, b, equal_var=False)
u_stat, u_p = stats.mannwhitneyu(a, b, alternative="two-sided")
se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
dof = (a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) ** 2 / (
    (a.var(ddof=1) / len(a)) ** 2 / (len(a) - 1) + (b.var(ddof=1) / len(b)) ** 2 / (len(b) - 1))
tcrit = stats.t.ppf(0.975, dof)
ci_lo, ci_hi = diff - tcrit * se, diff + tcrit * se

# same, for the PAPER record (control: the scan is an EMR attribute, PBR should not differ much)
pres_pb = np.column_stack([present(pb, v).to_numpy() for _, v in ALL_VARS])
chart_pb = pres_pb.mean(axis=1) * 100
pa, pb_ = chart_pb[scan], chart_pb[~scan]
pdiff = pa.mean() - pb_.mean()
_, p_pb = stats.mannwhitneyu(pa, pb_, alternative="two-sided")

fh = open(os.path.join(OUT, "scan_summary.tsv"), "w")
fh.write("quantity\tvalue\n")
for k, v in [
    ("n_charts", N),
    ("scan_present", n_scan),
    ("scan_absent", n_noscan),
    ("scan_present_pct", f"{pct:.1f}"),
    ("scan_present_ci", f"{lo:.1f} to {hi:.1f}"),
    ("emr_completeness_scan_present_pct", f"{a.mean():.1f}"),
    ("emr_completeness_scan_absent_pct", f"{b.mean():.1f}"),
    ("emr_completeness_diff_pp", f"{diff:+.1f}"),
    ("emr_completeness_diff_ci", f"{ci_lo:+.1f} to {ci_hi:+.1f}"),
    ("emr_completeness_p_welch_t", f"{t_p:.4f}"),
    ("emr_completeness_p_mannwhitney", f"{u_p:.4f}"),
    ("pbr_completeness_scan_present_pct", f"{pa.mean():.1f}"),
    ("pbr_completeness_scan_absent_pct", f"{pb_.mean():.1f}"),
    ("pbr_completeness_diff_pp", f"{pdiff:+.1f}"),
    ("pbr_completeness_p_mannwhitney", f"{p_pb:.4f}"),
]:
    fh.write(f"{k}\t{v}\n")
    fh.flush()
fh.close()

print(f"EMR structured completeness  scan={a.mean():.1f}%  no-scan={b.mean():.1f}%  "
      f"diff={diff:+.1f}pp (95% CI {ci_lo:+.1f} to {ci_hi:+.1f})  "
      f"Welch p={t_p:.4f}  MWU p={u_p:.4f}")
print(f"PBR completeness (control)  scan={pa.mean():.1f}%  no-scan={pb_.mean():.1f}%  "
      f"diff={pdiff:+.1f}pp  MWU p={p_pb:.4f}\n", flush=True)

# ---- per-variable ----
rows = []
fh = open(os.path.join(OUT, "scan_by_variable.tsv"), "w")
fh.write("domain\tvariable\tscan_x\tscan_n\tscan_pct\tnoscan_x\tnoscan_n\tnoscan_pct\t"
         "diff_pp\tfisher_p\n")
for domain, var in ALL_VARS:
    m = present(emr, var).to_numpy()
    sx, nx = int(m[scan].sum()), n_scan
    ox, on = int(m[~scan].sum()), n_noscan
    sp, op = 100 * sx / nx, 100 * ox / on
    _, p = stats.fisher_exact([[sx, nx - sx], [ox, on - ox]])
    name = DISPLAY.get(var, var)
    fh.write(f"{domain}\t{name}\t{sx}\t{nx}\t{sp:.1f}\t{ox}\t{on}\t{op:.1f}\t{sp - op:+.1f}\t{p:.5f}\n")
    fh.flush()
    rows.append(dict(domain=domain, variable=name, p=p, diff=sp - op, sp=sp, op=op))
    print(f"[var] {name:26s} scan {sp:5.1f}%  no-scan {op:5.1f}%  diff {sp - op:+6.1f}  p={p:.4f}",
          flush=True)
fh.close()

q = S.benjamini_hochberg([r["p"] for r in rows])
df = pd.DataFrame(rows)
df["bh_q"] = q
df.to_csv(os.path.join(OUT, "scan_by_variable.tsv"), sep="\t", index=False)
n_sig = int((df["bh_q"] < 0.05).sum())
print(f"\nvariables differing after Benjamini-Hochberg: {n_sig}/{len(df)}", flush=True)
if n_sig:
    for _, r in df[df["bh_q"] < 0.05].iterrows():
        print(f"   {r['variable']}: {r['sp']:.1f}% vs {r['op']:.1f}%  q={r['bh_q']:.4f}", flush=True)

# ---- per-domain pooled ----
fh = open(os.path.join(OUT, "scan_by_domain.tsv"), "w")
fh.write("domain\tscan_x\tscan_n\tscan_pct\tnoscan_x\tnoscan_n\tnoscan_pct\tdiff_pp\tchi2_p\n")
for domain, vs in DOMAINS:
    mm = np.column_stack([present(emr, v).to_numpy() for v in vs])
    sx, nx = int(mm[scan].sum()), n_scan * len(vs)
    ox, on = int(mm[~scan].sum()), n_noscan * len(vs)
    sp, op = 100 * sx / nx, 100 * ox / on
    _, p, _, _ = stats.chi2_contingency([[sx, nx - sx], [ox, on - ox]])
    fh.write(f"{domain}\t{sx}\t{nx}\t{sp:.1f}\t{ox}\t{on}\t{op:.1f}\t{sp - op:+.1f}\t{p:.5f}\n")
    fh.flush()
    print(f"[domain] {domain:10s} scan {sp:5.1f}%  no-scan {op:5.1f}%  diff {sp - op:+6.1f}  p={p:.4f}",
          flush=True)
fh.close()

print(f"\n-> wrote scan_summary.tsv, scan_by_variable.tsv, scan_by_domain.tsv in {OUT}", flush=True)
