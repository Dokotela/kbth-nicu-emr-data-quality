"""Sensitivity analysis: what changes if Marital Status is dropped from the variable set?

Context (Reviewer BF comment 14 / ed#14): the EMR has a marital-status field on the
patient registration interface, but a NEWBORN's record has no "marital status of
mother" field. So the 0/222 EMR completeness for that variable reflects an absent
field, not unrecorded data. This script quantifies what the headline numbers become
if the variable is excluded, so the decision to keep or drop it is made on numbers.

Reports, for the 24-variable set and the 23-variable set (Marital Status dropped):
  - Overall pooled completeness, PBR and EMR, with Wilson CIs
  - Maternal-domain pooled completeness, PBR and EMR, with Wilson CIs
  - Overall difference with the CHART as unit of analysis (t CI + Wilcoxon), the
    same defensible method used in analysis/overall_difference.py

Writes incrementally to analysis/results/marital_sensitivity.tsv.
Run: python analysis/marital_sensitivity.py
"""
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
os.chdir(HERE.parent)                    # kbth.py uses relative paths

print("Importing kbth (vetted cleaning pipeline)...", flush=True)
import kbth                              # noqa: E402
from statlib import wilson_ci            # noqa: E402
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
DROP = "Marital Status"

out = HERE / "results" / "marital_sensitivity.tsv"
out.parent.mkdir(parents=True, exist_ok=True)
fh = open(out, "w")
fh.write("variable_set\tscope\tk_vars\tn_charts\tsource\tx\tn\tpct\tci_lo\tci_hi\n")
fh.flush()

fh2 = open(HERE / "results" / "marital_sensitivity_diff.tsv", "w")
fh2.write("variable_set\tk_vars\tn_charts\tpbr_pct\temr_pct\tdiff_pp\tci_lo\tci_hi\tp_wilcoxon\n")
fh2.flush()


def present(df, varlist):
    return np.column_stack([df[v].notna().to_numpy() for v in varlist])


def pooled(setlabel, scope, varlist):
    k = len(varlist)
    for src, df in (("PBR", pb), ("EMR", emr)):
        p = present(df, varlist)
        x, n = int(p.sum()), p.size
        pct, lo, hi = [100 * v for v in wilson_ci(x, n)]
        fh.write(f"{setlabel}\t{scope}\t{k}\t{len(df)}\t{src}\t{x}\t{n}\t"
                 f"{pct:.2f}\t{lo:.2f}\t{hi:.2f}\n")
        fh.flush()
        print(f"  {setlabel:12s} {scope:9s} {src}: {x}/{n} = {pct:.2f}% "
              f"({lo:.2f}-{hi:.2f})", flush=True)


def chart_level(setlabel, varlist):
    k = len(varlist)
    f_pb = present(pb, varlist).sum(axis=1) / k
    f_emr = present(emr, varlist).sum(axis=1) / k
    d = (f_pb - f_emr) * 100
    n = len(d)
    mean_d = d.mean()
    se = d.std(ddof=1) / np.sqrt(n)
    tcrit = stats.t.ppf(0.975, n - 1)
    lo, hi = mean_d - tcrit * se, mean_d + tcrit * se
    w = stats.wilcoxon(f_pb, f_emr)
    pooled_pb = present(pb, varlist).sum() / (n * k) * 100
    pooled_emr = present(emr, varlist).sum() / (n * k) * 100
    fh2.write(f"{setlabel}\t{k}\t{n}\t{pooled_pb:.2f}\t{pooled_emr:.2f}\t{mean_d:.2f}\t"
              f"{lo:.2f}\t{hi:.2f}\t{w.pvalue:.3g}\n")
    fh2.flush()
    print(f"  {setlabel:12s} overall diff {mean_d:.2f} pp "
          f"(95% CI {lo:.2f} to {hi:.2f}), Wilcoxon P={w.pvalue:.3g}", flush=True)


for label, dropit in (("with_marital", False), ("without_marital", True)):
    varlist_all = [v for _, vs in DOMAINS for v in vs if not (dropit and v == DROP)]
    maternal = [v for name, vs in DOMAINS if name == "Maternal"
                for v in vs if not (dropit and v == DROP)]
    print(f"=== {label} ({len(varlist_all)} variables) ===", flush=True)
    pooled(label, "Overall", varlist_all)
    pooled(label, "Maternal", maternal)
    chart_level(label, varlist_all)
    print("", flush=True)

fh.close()
fh2.close()
print(f"wrote {out}", flush=True)
