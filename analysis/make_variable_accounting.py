"""Variable-accounting table (ed#6, CW#15, CW#16): reconcile raw extraction
columns <-> checklist items <-> the 24 reported variables, and state the
validity rule applied to each — pulled from kbth.py's actual rule dicts so the
table cannot drift from the code. Writes incrementally to
analysis/tables/variable_accounting.tsv, then renders .md.
Run: python analysis/make_variable_accounting.py
"""
import os
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent          # analysis/
ROOT = HERE.parent                              # repository root
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

out_dir = HERE / "tables"
out_dir.mkdir(parents=True, exist_ok=True)
tsv_path = out_dir / "variable_accounting.tsv"
fh = open(tsv_path, "w")
fh.write("raw_column\tin_pb\tin_emr\tstatus\treported_as\tdomain\tvalidity_rule\n")

print("importing kbth (runs its pipeline once)...", flush=True)
import kbth  # noqa: E402  — executes the analysis; we want its rule dicts

# Raw headers straight from the CSVs (kbth.pb_initial gets extra derived columns
# appended by the pipeline, e.g. 'Resuscitation' — do NOT use it for the census)
def raw_cols(path):
    hdr = pd.read_csv(path, encoding="latin1", nrows=1)
    return [c for c in hdr.columns if not c.startswith("Unnamed")]
pb_cols = raw_cols("PB.csv")
emr_cols = raw_cols("EMR.csv")
all_cols = list(dict.fromkeys(pb_cols + emr_cols))  # ordered union
print(f"PB named columns: {len(pb_cols)}; EMR named columns: {len(emr_cols)}; "
      f"union: {len(all_cols)}", flush=True)

# The 24 reported variables + domains (authoritative: corrected results)
comp = pd.read_csv(HERE / "results" / "completeness.csv")
reported = dict(zip(comp["variable"], comp["domain"]))  # name -> domain
print(f"reported variables: {len(reported)}", flush=True)

ADMIN = {"Study ID", "Paird ID", "Type of Record", "Month Record", "KBTH Born"}
SCANREF = "For EMR is Scanned NICU Ref Present"  # checklist item 46, EMR meta-field
RESUS_COLS = set(kbth.resuscitation_cols)
# analysis.py renamed the mojibake temp column for reporting
RENAMES = {"Adm Temp (?C)": "Adm Temp (degC)"}

def rule_for(col):
    """Validity rule as implemented in kbth.py, human-readable."""
    if col in kbth.special_categorical_columns:
        d = kbth.special_categorical_columns[col]
        return ("Categorical after normalizing spelling variants; valid values: "
                + ", ".join(d["valid_values"]))
    if col in kbth.categorical_columns:
        return "Categorical; valid values: " + ", ".join(kbth.categorical_columns[col])
    if col in kbth.numeric_columns_with_units:
        units = kbth.numeric_columns_with_units[col]
        return ("Numeric" + (f", optional unit ({'/'.join(units)})" if units else " (unitless)"))
    if col in ("Date Arrive at NICU", "Date of Adm Outcome"):
        return "Date, DD/MM/YY or DD/MM/YYYY"
    if col == "Time of Birth (00:00)":
        return "Clock time, H:MM am/pm"
    if col == "Mother's Parity":
        # kbth.validate_parity (G. Lomotey 2025-07-17): P0 valid; 0-19 plausible; letter for number invalid
        return "Integer 0–19, including 'Para n' / 'Pn' notation; a letter in place of the number is invalid"
    if col in ("Maturity by Date", "Maturity by Assessment"):
        return ("Gestational age as weeks (+days); numeric days; entries with '+'/'>' "
                "prefixes or expressed as a week range treated as invalid")
    return "Completeness only (no validity rule applied)"

n_status = {}
for col in all_cols:
    in_pb = "yes" if col in pb_cols else "no"
    in_emr = "yes" if col in emr_cols else "no"
    if col in ADMIN:
        status, rep, dom, rule = "administrative/linkage (not a study variable)", "", "", ""
    elif col == SCANREF:
        status, rep, dom, rule = ("checklist item 46 (EMR referral-scan meta-field); not reported",
                                  "", "", "Categorical; valid values: Yes, No")
    elif col in RESUS_COLS:
        status = "component column, collapsed into reported variable"
        rep, dom = "Resuscitation", "Delivery"
        rule = ("Row-level: complete if any of the 4 resuscitation columns recorded; "
                "valid if all recorded values in {Yes, No, None}")
    elif RENAMES.get(col, col) in reported:
        rep = RENAMES.get(col, col)
        status, dom, rule = "reported (one of the 24)", reported[rep], rule_for(col)
    else:
        status, rep, dom, rule = "extracted, not reported (not clinically prioritized)", "", "", rule_for(col)
    n_status[status.split(" (")[0]] = n_status.get(status.split(" (")[0], 0) + 1
    fh.write(f"{col}\t{in_pb}\t{in_emr}\t{status}\t{rep}\t{dom}\t{rule}\n")
    fh.flush()
    print(f"{col!r}: {status}", flush=True)

# Resuscitation is reported but not a raw column name — account for it explicitly
missing_reported = [v for v in reported if v not in all_cols]
print(f"reported variables not matching a raw column (expect ['Resuscitation']): "
      f"{missing_reported}", flush=True)

fh.close()
print(f"\nwrote {tsv_path}", flush=True)
print("status counts:", n_status, flush=True)

# ---- render markdown ----
df = pd.read_csv(tsv_path, sep="\t").fillna("")
md_path = out_dir / "variable_accounting.md"
with open(md_path, "w") as mh:
    mh.write("### Variable accounting: extraction columns, checklist items, and the "
             "24 reported variables (ed#6, CW#15, CW#16)\n\n")
    n_raw = len(df)
    n_admin = (df.status.str.startswith("administrative")).sum()
    n_scan = (df.status.str.startswith("checklist item 46")).sum()
    n_comp = (df.status.str.startswith("component")).sum()
    n_rep = (df.status.str.startswith("reported")).sum()
    n_not = (df.status.str.startswith("extracted, not reported")).sum()
    mh.write(f"Raw extraction columns (identical on PBR and EMR forms): **{n_raw}** = "
             f"{n_admin} administrative/linkage + {n_scan} EMR referral-scan meta-field + "
             f"{n_comp} resuscitation component columns (collapsed into 1 reported variable) + "
             f"{n_rep} directly reported + {n_not} extracted but not reported.\n"
             f"Reported variables: **{n_rep} directly + 1 collapsed (Resuscitation) = "
             f"{n_rep + 1}**.\n\n")
    mh.write("**Reconciliation of the reported variable counts (ed#6, CW#15), verified against "
             "the study checklist (Appendix I of the submitted manuscript) and the raw CSVs:**\n\n"
             "- **46** — total items on the study checklist. The numbered table lists items 1–45; "
             "item 46 (\"For the EMR, is a scanned NICU referral form present?\") is a standalone "
             "yes/no question printed below the table. Counting only the table rows gives **45** — "
             "this is the 45-vs-46 discrepancy.\n"
             "- **53** — named data-extraction columns per form (verified in PB.csv / EMR.csv). "
             "Of the 46 checklist items, 45 map to extraction columns; checklist item 1 "
             "(\"Date of birth\") was not extracted as its own column. Item 15 (Resuscitation) "
             "expands into 4 component columns. Adding the 5 administrative/linkage columns "
             "(Study ID, Paired ID, Type of Record, Month Record, KBTH Born) gives 53.\n"
             "- **54** — the \"54 variables initially analyzed\" in the submitted text is an "
             "over-count by one relative to the 53 actual extraction columns; the number "
             "defensible from the data is 53. (Team to confirm the origin of 54 before final text.)\n"
             "- **24** — clinically prioritized variables reported here (verified: 24 rows in "
             "completeness.csv), selected from the extracted set as most relevant to clinical "
             "outcomes and grouped by information type and collection timing (Table 1).\n\n")
    mh.write("| Raw column | PBR | EMR | Status | Reported as | Domain | Validity rule |\n")
    mh.write("|---|---|---|---|---|---|---|\n")
    for _, r in df.iterrows():
        mh.write(f"| {r.raw_column} | {r.in_pb} | {r.in_emr} | {r.status} | "
                 f"{r.reported_as} | {r.domain} | {r.validity_rule} |\n")
    mh.flush()
print(f"wrote {md_path}", flush=True)
