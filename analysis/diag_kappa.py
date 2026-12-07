"""Diagnostic: show the value cross-tabulation (among co-present charts) behind the
agreement/kappa for the skewed categorical variables, to see what drives the kappa paradox.
Writes incrementally."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
os.chdir(ROOT); sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import pandas as pd  # noqa
import kbth  # noqa
import statlib as S  # noqa

out = os.path.join(HERE, "results", "kappa_crosstabs.txt")
fh = open(out, "w")

def dump(var):
    pb_pres = kbth.pb_initial[var].notna()
    emr_pres = kbth.emr_initial[var].notna()
    co = pb_pres & emr_pres
    pbv = kbth.pb_clean.loc[co, f"{var}_clean"].astype(str).str.strip()
    emrv = kbth.emr_clean.loc[co, f"{var}_clean"].astype(str).str.strip()
    fh.write(f"\n=== {var} ===\n")
    fh.write(f"PB present: {int(pb_pres.sum())}/{len(pb_pres)}   EMR present: {int(emr_pres.sum())}/{len(emr_pres)}   "
             f"co-present (n_both): {int(co.sum())}\n")
    ct = pd.crosstab(pbv, emrv, dropna=False)
    fh.write("cross-tab  rows=PB value, cols=EMR value:\n")
    fh.write(ct.to_string() + "\n")
    res = S.categorical_agreement(pbv.tolist(), emrv.tolist())
    fh.write(f"observed agreement po={res['po']:.3f}  kappa={res['kappa']:.3f}  "
             f"pabak={res['pabak']:.3f}  k={res['k']}\n")
    fh.write(f"PB value counts (co-present): {pbv.value_counts().to_dict()}\n")
    fh.write(f"EMR value counts (co-present): {emrv.value_counts().to_dict()}\n")
    fh.flush()
    print(f"{var}: n_both={int(co.sum())} po={res['po']:.3f} kappa={res['kappa']:.3f} "
          f"pabak={res['pabak']:.3f}", flush=True)

for v in ["Insured", "ANC Attendance", "Sex", "Adm Outcome"]:
    dump(v)

fh.close()
print(f"\nwrote {out}", flush=True)
