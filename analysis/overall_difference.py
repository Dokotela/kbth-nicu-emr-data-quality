"""Overall PBR-vs-EMR completeness DIFFERENCE with a defensible confidence interval.

Why this script exists: the pooled figures (81.3% vs 37.0%) come from 5,328 values,
but those values are CLUSTERED -- each of the 222 charts contributes 24 correlated
values. A CI computed on the pooled counts would be far too narrow, and a
significance test on them would violate independence.

Fix: make the CHART the unit of analysis. For each chart, completeness is the
fraction of the variable set present in PBR and in EMR; the per-chart difference
d_i is then an independent observation, and 222 of them give a proper paired CI.
The mean of d_i is arithmetically identical to the pooled difference (every chart
is assessed on the same variable set), so the point estimate does not change --
only the interval becomes honest.

Reported for two variable sets:
  (a) all 24 variables
  (b) the 20 variables with significantly higher completeness in the PBR

Writes incrementally to analysis/results/overall_difference.tsv.
Run: python analysis/overall_difference.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
REV = HERE
ROOT = HERE.parent
sys.path.insert(0, str(REV))
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)                          # kbth.py uses relative paths

print("Importing kbth (vetted cleaning pipeline)...", flush=True)
import kbth  # noqa: E402
print("kbth imported.\n", flush=True)

pb, emr = kbth.pb_initial, kbth.emr_initial

DOMAINS = [
    ("Delivery",  ["Mode of Delivery", "Presentation", "Apgar Score 1 min", "Apgar Score 5 min", "Resuscitation"]),
    ("Maternal",  ["Mother's Age (YRS)", "Mother's Parity", "ANC Attendance", "Marital Status", "ANC Steroids Given"]),
    ("Neonatal",  ["Time of Birth (00:00)", "Sex", "Birth Weight (Kg)", "Maturity by Date",
                   "Maturity by Assessment", "Length (cm)", "OFC (cm)"]),
    ("Admission", ["Date Arrive at NICU", "Admission Weight (Kg)", "Adm Blood Sugar (mmol/L)",
                   "Adm Temp (?C)", "Adm Outcome", "Date of Adm Outcome", "Insured"]),
]
ALL_VARS = [v for _, vs in DOMAINS for v in vs]
DISPLAY = {"Adm Temp (?C)": "Adm Temp (degC)"}
TO_RAW = {DISPLAY.get(v, v): v for v in ALL_VARS}

comp = pd.read_csv(REV / "results" / "completeness.csv")
sig_higher_pbr = comp[(comp.bh_q_midp < 0.05) & (comp.diff_pct > 0)]
SIG_VARS = [TO_RAW[v] for v in sig_higher_pbr.variable]
print(f"{len(SIG_VARS)} variables significantly more complete in PBR:", flush=True)
for v in sig_higher_pbr.variable:
    print(f"   - {v}", flush=True)
print("", flush=True)

out = HERE / "results" / "overall_difference.tsv"
fh = open(out, "w")
fh.write("variable_set\tk_vars\tn_charts\tpbr_pct\temr_pct\tdiff_pp\tci_lo\tci_hi\t"
         "method\tboot_lo\tboot_hi\tp_paired_t\tp_wilcoxon\n")
fh.flush()

rng = np.random.default_rng(12345)


def analyse(label, varlist):
    k = len(varlist)
    pres_pb = np.column_stack([pb[v].notna().to_numpy() for v in varlist])
    pres_emr = np.column_stack([emr[v].notna().to_numpy() for v in varlist])

    # per-chart completeness fractions and their paired difference
    f_pb = pres_pb.sum(axis=1) / k
    f_emr = pres_emr.sum(axis=1) / k
    d = (f_pb - f_emr) * 100          # percentage points, one value per chart
    n = len(d)

    mean_d = d.mean()
    se = d.std(ddof=1) / np.sqrt(n)
    tcrit = stats.t.ppf(0.975, n - 1)
    lo, hi = mean_d - tcrit * se, mean_d + tcrit * se

    # distribution-free sensitivity check (d is not normal), 10k chart-level resamples
    idx = rng.integers(0, n, size=(10000, n))
    boot = d[idx].mean(axis=1)
    blo, bhi = np.percentile(boot, [2.5, 97.5])

    # paired tests on the chart-level differences (chart = independent unit):
    # the paired t-test is the one reported in the manuscript Methods; Wilcoxon is a
    # distribution-free check
    t = stats.ttest_rel(f_pb, f_emr)
    w = stats.wilcoxon(f_pb, f_emr)

    pooled_pb = pres_pb.sum() / (n * k) * 100
    pooled_emr = pres_emr.sum() / (n * k) * 100

    fh.write(f"{label}\t{k}\t{n}\t{pooled_pb:.2f}\t{pooled_emr:.2f}\t{mean_d:.2f}\t"
             f"{lo:.2f}\t{hi:.2f}\tpaired t on chart-level diffs\t{blo:.2f}\t{bhi:.2f}\t"
             f"{t.pvalue:.3g}\t{w.pvalue:.3g}\n")
    fh.flush()

    print(f"=== {label} ({k} variables, {n} charts) ===", flush=True)
    print(f"  PBR {pooled_pb:.1f}%  vs  EMR {pooled_emr:.1f}%", flush=True)
    print(f"  difference {mean_d:.1f} pp   95% CI {lo:.1f} to {hi:.1f}   (t, chart-level)", flush=True)
    print(f"                              bootstrap {blo:.1f} to {bhi:.1f}", flush=True)
    print(f"  paired t P = {t.pvalue:.3g}   Wilcoxon signed-rank P = {w.pvalue:.3g}", flush=True)
    # confirm the point estimate equals the pooled difference exactly
    print(f"  check: mean per-chart diff {mean_d:.4f} vs pooled diff "
          f"{pooled_pb - pooled_emr:.4f}\n", flush=True)


analyse("all_24_variables", ALL_VARS)
analyse("20_sig_higher_in_PBR", SIG_VARS)

fh.close()
print(f"wrote {out}", flush=True)
