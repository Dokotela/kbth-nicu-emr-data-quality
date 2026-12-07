import csv
from pathlib import Path

HERE = Path(__file__).parent
RES = HERE / "results"
OUT = HERE / "tables"
OUT.mkdir(exist_ok=True)

# tidy display names
RENAME = {
    "Adm Temp (degC)": "Admission temperature (°C)",
    "Adm Blood Sugar (mmol/L)": "Admission blood sugar (mmol/L)",
    "Date Arrive at NICU": "Date of arrival at NICU",
    "Date of Adm Outcome": "Date of admission outcome",
    "Adm Outcome": "Admission outcome",
    "Admission Weight (Kg)": "Admission weight (kg)",
    "Birth Weight (Kg)": "Birth weight (kg)",
    "Mother's Age (YRS)": "Mother's age (years)",
    "Time of Birth (00:00)": "Time of birth",
    "OFC (cm)": "OFC (cm)",
    "Insured": "Insurance status",
}
def name(v): return RENAME.get(v, v)

def rd(f):
    with open(RES/f) as fh: return list(csv.DictReader(fh))

def pctcell(x, n, force_dp=None):
    x = int(round(float(x))); n = int(round(float(n)))
    if n == 0: return "—"
    p = 100.0*x/n
    dp = force_dp if force_dp is not None else (1 if n >= 100 else 0)
    return f"{x}/{n} ({p:.{dp}f}%)"

def ci(lo, hi):
    lo, hi = float(lo), float(hi)
    def f(v): return f"{v:.1f}".replace("-", "−")
    return f"{f(lo)} to {f(hi)}"

def diffcell(d):
    d = float(d)
    return (f"{d:.1f}").replace("-", "−")

def pval(p):
    p = float(p)
    if p < .001: return "<.001"
    s = f"{p:.2f}"
    return s.lstrip("0")

def pabakcell(row):
    note = row["kappa_note"]
    if row["pabak"] == "" or note.startswith("n/a_continuous"):
        return "—"
    if note.startswith("not_interpretable"):
        return "NA"
    k = f"{float(row['pabak']):.2f}".replace("-", "−")
    if int(float(row["n_both"])) < 20:
        k += "^c^"
    return k

def kcell(row):
    note = row["kappa_note"]
    if row["kappa"] == "" or note.startswith("n/a_continuous"):
        return "—"
    if note.startswith("not_interpretable"):
        return "NA"
    k = f"{float(row['kappa']):.2f}".replace("-", "−")
    n = int(float(row["n_both"]))
    if n < 20:
        k += "^c^"   # imprecise, small n
    return k

DOMORDER = ["Delivery","Maternal","Neonatal","Admission"]
def bydom(rows):
    d = {k: [] for k in DOMORDER}
    for r in rows: d[r["domain"]].append(r)
    return d

# ---- Appendix 2: Completeness ----
_comp_rows = rd("completeness.csv")
N = int(float(_comp_rows[0]["n"]))  # paired charts analysed
assert all(int(float(r["n"])) == N for r in _comp_rows)
comp = bydom(_comp_rows)
p = OUT/"appendix2_completeness.md"
fh = open(p, "w"); 
fh.write(f"### Multimedia Appendix 2. Completeness of each variable in paper-based records (PBR) and the electronic medical record (EMR), n={N} paired charts.\n\n")
fh.write("| Variable | PBR, n/N (%) | EMR, n/N (%) | Difference (pp) | 95% CI | *P* value |\n")
fh.write("|---|---|---|---|---|---|\n"); fh.flush()
nonsig = []
for dom in DOMORDER:
    fh.write(f"| **{dom} data** | | | | | |\n")
    for r in comp[dom]:
        pv = pval(r["bh_q_midp"])
        if pv not in ("<.001",) and float(r["bh_q_midp"])>=.05: nonsig.append(name(r["variable"]))
        star = "^a^" if float(r["bh_q_midp"])>=.05 else ""
        fh.write(f"| {name(r['variable'])}{star} | {pctcell(r['pb_x'],N)} | {pctcell(r['emr_x'],N)} | {diffcell(r['diff_pct'])} | {ci(r['diff_lo'],r['diff_hi'])} | {pv} |\n")
        fh.flush()
fh.write("\n^a^No statistically significant difference between sources after Benjamini-Hochberg adjustment.\n")
fh.write(f"\npp: percentage points. Completeness = proportion of the {N} charts with any non-missing value. Paired difference (PBR−EMR) tested with McNemar mid-P; 95% CI by the Newcombe paired method. *P* values are Benjamini-Hochberg adjusted across the 24 variables (unadjusted values are lower).\n")
fh.close()
print("wrote", p)

# ---- Appendix 3: Validity ----
val = bydom(rd("validity.csv"))
p = OUT/"appendix3_validity.md"
fh = open(p, "w")
fh.write("### Multimedia Appendix 3. Validity of present values (proportion of recorded values conforming to predefined rules), by source.\n\n")
fh.write("| Variable | PBR valid/present (%) | PBR 95% CI | EMR valid/present (%) | EMR 95% CI |\n")
fh.write("|---|---|---|---|---|\n"); fh.flush()
for dom in DOMORDER:
    fh.write(f"| **{dom} data** | | | | |\n")
    for r in val[dom]:
        pbn = int(float(r["pb_n_present"])); emn = int(float(r["emr_n_present"]))
        pbc = pctcell(r["pb_valid_x"], pbn)
        pbci = ci(r["pb_lo"], r["pb_hi"]) if pbn>0 else "—"
        if emn == 0:
            emc, emci = "—^a^", "—"
        else:
            emc = pctcell(r["emr_valid_x"], emn); emci = ci(r["emr_lo"], r["emr_hi"])
        fh.write(f"| {name(r['variable'])} | {pbc} | {pbci} | {emc} | {emci} |\n"); fh.flush()
fh.write(f"\n^a^No values were entered for marital status in the EMR (0/{N} complete), so validity is undefined.\n")
fh.write("\nValidity is conditioned on presence; the denominator is the number of present values for that source. 95% CI by the Wilson method. Where the EMR denominator is small, the percentage rests on few records.\n")
fh.close()
print("wrote", p)

# ---- Appendix 4: Agreement ----
agr = bydom(rd("agreement.csv"))
p = OUT/"appendix4_agreement.md"
fh = open(p, "w")
fh.write("### Multimedia Appendix 4. Agreement of EMR values with the paper-based record (PBR), among charts where both sources recorded a value.\n\n")
fh.write("| Variable | Co-present, N | Agreement, n (%) | 95% CI | Cohen κ | PABAK |\n")
fh.write("|---|---|---|---|---|---|\n"); fh.flush()
for dom in DOMORDER:
    fh.write(f"| **{dom} data** | | | | | |\n")
    for r in agr[dom]:
        n = int(float(r["n_both"]))
        if n == 0:
            fh.write(f"| {name(r['variable'])}^a^ | 0 | — | — | — | — |\n"); fh.flush(); continue
        agc = pctcell(r["match_x"], n)
        agci = ci(r["agree_lo"], r["agree_hi"])
        vname = name(r["variable"])
        if r["variable"] == "Insured": vname += "^b^"
        fh.write(f"| {vname} | {n} | {agc} | {agci} | {kcell(r)} | {pabakcell(r)} |\n"); fh.flush()
fh.write("\n^a^Marital status had no charts in which both sources recorded a value.\n")
fh.write("\n^b^Of the 42 co-present charts, 38 paper records and 31 EMR records recorded \"insured\". With that skewed prevalence, agreement expected by chance alone is 69%, equal to the observed 29/42 (69%), so κ is near zero; PABAK, which adjusts for prevalence and bias, is 0.38.\n")
fh.write("\n^c^κ estimate imprecise (fewer than 20 co-present charts).\n")
# Editor round 3 comment 9: define "NA" only when a table row actually shows it.
any_na = any(r["kappa_note"].startswith("not_interpretable") for d in agr for r in agr[d])
fh.write("\nAgreement = proportion of co-present charts in which the EMR value matched the PBR reference. 95% CI by the Wilson method. Cohen κ and the prevalence-adjusted bias-adjusted κ (PABAK; k-category form for variables with more than two categories) are shown for categorical variables; “—” for continuous variables (exact-value agreement shown, κ not applicable)"
         + (" and “NA” where one source recorded a single constant value (κ undefined)" if any_na else "") + ".\n")
fh.close()
print("wrote", p)
