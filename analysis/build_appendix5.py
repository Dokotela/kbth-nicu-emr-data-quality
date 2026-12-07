"""Multimedia Appendix 5 (Reviewer CW comment 16): variable-by-variable table of
which metrics each variable entered, the validity rule applied to it, and which
extracted variables were not reported.

Content is derived, not hand-typed: validity rules come from
analysis/tables/variable_accounting.tsv (which is itself built from kbth.py's rule
dicts), domains and denominators from analysis/results/*.csv. Regenerate the source
table first with analysis/make_variable_accounting.py if kbth.py's rules change.

Writes incrementally to analysis/tables/appendix5_variables.md, then renders
appendix5_variables.html for pasting into Word.
Run: python analysis/build_appendix5.py
"""
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
TABLES = HERE / "tables"
RESULTS = HERE / "results"

va = pd.read_csv(TABLES / "variable_accounting.tsv", sep="\t").fillna("")
comp = pd.read_csv(RESULTS / "completeness.csv")
N = int(comp["n"].iloc[0])  # paired charts analysed
assert (comp["n"] == N).all()
agree = pd.read_csv(RESULTS / "agreement.csv")
valid = pd.read_csv(RESULTS / "validity.csv")

RENAMES = {"Adm Temp (?C)": "Adm Temp (degC)"}
DOMAIN_ORDER = ["Delivery", "Maternal", "Neonatal", "Admission"]

kappa_by_var = dict(zip(agree.variable, agree.kappa))
comp_by_var = dict(zip(comp.variable, zip(comp.pb_x, comp.emr_x)))
n_both = dict(zip(agree.variable, agree.n_both))

# reported rows, plus Resuscitation (collapsed from 4 component columns)
rows = []
for _, r in va[va.status.str.startswith("reported")].iterrows():
    name = RENAMES.get(r.raw_column, r.raw_column)
    rows.append((r.domain, name, r.validity_rule))
resus = va[va.status.str.startswith("component")].iloc[0]
rows.append(("Delivery", "Resuscitation", resus.validity_rule))

missing = [v for v in comp.variable if v not in [x[1] for x in rows]]
if missing:
    sys.exit(f"reported variables missing from appendix: {missing}")

md = TABLES / "appendix5_variables.md"
fh = open(md, "w")


def w(s=""):
    fh.write(s + "\n")
    fh.flush()


w("Multimedia Appendix 5. Study variables, the metrics applied to each, and the "
  "validity rule used")
w()
w("All 24 reported variables entered all three metrics. Completeness was assessed "
  f"in all {N} paired charts for each source. Validity was assessed only among "
  "values that were recorded, so its denominator is the number of recorded values "
  "and differs between sources. Agreement was assessed only among charts in which "
  "both sources recorded a value; for categorical variables, chance-corrected "
  "agreement (Cohen κ) is also reported. Denominators for every estimate are "
  "given in Multimedia Appendices 2, 3 and 4. No variable was excluded from a "
  "metric it was eligible for.")
w()
w("| Domain | Variable | Validity rule applied | Charts with a value in both "
  "sources (agreement denominator) | Cohen κ reported |")
w("|---|---|---|---|---|")
for domain in DOMAIN_ORDER:
    for dom, name, rule in rows:
        if dom != domain:
            continue
        k = kappa_by_var.get(name)
        kap = "Yes" if pd.notna(k) and k != "" else "No"
        w(f"| {domain} | {name} | {rule} | {n_both.get(name, '')} | {kap} |")
        print(f"{domain}: {name}", flush=True)
w()
w("Cohen κ is reported for categorical variables only, and is undefined where too "
  "few charts recorded a value in both sources or where only one category was "
  "observed; those variables are marked No.")
w()

notrep = va[va.status.str.startswith("extracted, not reported")]
w(f"The extraction form carried {len(va)} named columns, identical for the "
  f"paper-based record and the EMR. Five were administrative or linkage fields "
  f"(study identifier, paired identifier, record type, record month, and whether "
  f"the newborn was delivered at the hospital) and one recorded whether a scanned "
  f"NICU referral form was attached to the EMR; none of these are clinical "
  f"variables and none entered any metric. Four columns recorded components of "
  f"resuscitation and were collapsed into the single reported Resuscitation "
  f"variable. The remaining {len(notrep)} columns below were extracted but not "
  f"reported: they were secondary maternal history, obstetric detail and free-text "
  f"fields that the research team decided would not be among the variables focused "
  f"on for the analysis, deciding to focus on variables deemed most relevant to "
  f"clinical care. They were excluded from all three metrics.")
w()
w("| Extracted but not reported |")
w("|---|")
for _, r in notrep.iterrows():
    w(f"| {r.raw_column} |")
    print(f"not reported: {r.raw_column}", flush=True)
# Editor comment 2 (round 2): account for 46 checklist items vs 24 + 20 = 44 listed variables.
n_rep = int(va.status.str.startswith("reported").sum()) + 1  # + Resuscitation, collapsed from its components
assert n_rep + len(notrep) == 44, (n_rep, len(notrep))
w()
w(f"Of the 46 checklist items (Multimedia Appendix 1), date of birth (item 1) was not carried as an "
  f"extraction column. Item 46 (scanned NICU Referral Form attached to the EMR) is a record-level flag, "
  f"not a clinical variable. The remaining 44 are the {n_rep} reported and {len(notrep)} unreported "
  f"variables listed here.")
fh.close()
print(f"\nwrote {md}", flush=True)

html = TABLES / "appendix5_variables.html"
subprocess.run([sys.executable, str(HERE / "md_to_html.py"), str(md), str(html),
                "10%,20%,45%,15%,10%"], check=True)
print(f"wrote {html}", flush=True)
