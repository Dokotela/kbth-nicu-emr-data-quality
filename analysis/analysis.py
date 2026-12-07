"""
Corrected statistical analysis for the KBTH NICU EMR-vs-PBR revision.

Reuses the existing clinically-vetted cleaning + per-variable validity rules by importing
kbth.py as a module (nothing about the cleaning changes). Replaces ONLY the inferential layer:

  Completeness  -> per-source % present (n=221 after pair_corrections) with Wilson CI; paired PBR-vs-EMR difference
                   with Newcombe CI; McNemar mid-p (primary) + exact + asymptotic; BH q-values.
  Validity      -> per-source % valid AMONG PRESENT, with Wilson CI and explicit n (denominator).
  Agreement     -> among CO-PRESENT charts, % EMR matches PBR (Wilson CI, n); Cohen's kappa +
                   PABAK (+ specific agreement) for categorical variables; kappa N/A for numeric.
  Domains       -> POOLED proportions (Sigma x / Sigma n), not mean-of-means.

All outputs written incrementally to analysis/results/ (header first, flush per variable).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)            # repository root (where PB.csv, EMR.csv, results/ live)
os.chdir(ROOT)                          # so kbth.py's relative paths resolve
sys.path.insert(0, HERE)                # for statlib
sys.path.insert(0, ROOT)                # for kbth

import numpy as np
import pandas as pd
import statlib as S

print("Importing kbth (runs the vetted cleaning/validity pipeline)...", flush=True)
import kbth  # noqa: E402  -- runs once; writes to results/ (already snapshotted)
print("kbth imported.\n", flush=True)

OUT = os.path.join(HERE, "results")
# Sensitivity runs: KBTH_EXCLUDE_ROWS="80,81" drops those chart rows (0-based) from every
# frame and writes to results_exclude/ instead, leaving the primary results untouched.
_EXCL = [int(x) for x in os.environ.get("KBTH_EXCLUDE_ROWS", "").split(",") if x.strip()]
if _EXCL:
    for _name in ("pb_initial", "emr_initial", "pb_clean", "emr_clean", "pb_valid_w_na", "emr_valid_w_na"):
        setattr(kbth, _name, getattr(kbth, _name).drop(index=_EXCL))
    kbth.con_wo_na = kbth.con_wo_na.drop(index=[r for r in _EXCL if r in kbth.con_wo_na.index])
    OUT = os.path.join(HERE, "results_exclude")
    print(f"SENSITIVITY: excluded rows {_EXCL}", flush=True)
os.makedirs(OUT, exist_ok=True)

# ---- Variable groups -----------------------------------------
DOMAINS = [
    ("Delivery",  ["Mode of Delivery", "Presentation", "Apgar Score 1 min", "Apgar Score 5 min", "Resuscitation"]),
    ("Maternal",  ["Mother's Age (YRS)", "Mother's Parity", "ANC Attendance", "Marital Status", "ANC Steroids Given"]),
    ("Neonatal",  ["Time of Birth (00:00)", "Sex", "Birth Weight (Kg)", "Maturity by Date",
                   "Maturity by Assessment", "Length (cm)", "OFC (cm)"]),
    ("Admission", ["Date Arrive at NICU", "Admission Weight (Kg)", "Adm Blood Sugar (mmol/L)",
                   "Adm Temp (?C)", "Adm Outcome", "Date of Adm Outcome", "Insured"]),
]
ALL_VARS = [(d, v) for d, vs in DOMAINS for v in vs]

CATEGORICAL = {"Mode of Delivery", "Presentation", "Resuscitation", "ANC Attendance",
               "Marital Status", "ANC Steroids Given", "Sex", "Adm Outcome", "Insured"}

DISPLAY = {"Adm Temp (?C)": "Adm Temp (degC)"}
def disp(v):
    return DISPLAY.get(v, v)

pb, emr = kbth.pb_initial, kbth.emr_initial
N = len(pb)  # 221: 222 selected minus pair 072 (pair_corrections.py)
RESUS = kbth.resuscitation_cols


def present_mask(df, var):
    return df[var].notna()


def completeness_2x2(var):
    pp = present_mask(pb, var).to_numpy()
    pe = present_mask(emr, var).to_numpy()
    a = int(np.sum(pp & pe))
    b = int(np.sum(pp & ~pe))
    c = int(np.sum(~pp & pe))
    d = int(np.sum(~pp & ~pe))
    return a, b, c, d


def validity_among_present(valid_w_na_df, present, var):
    """% valid among present (numerator/denominator) using the w_NA validity frame:
    among present rows, w_NA validity == the rule result."""
    pres = present.to_numpy()
    vals = valid_w_na_df[var].astype("boolean").to_numpy()
    n = int(pres.sum())
    if n == 0:
        return 0, 0
    x = int(np.nansum((vals & pres).astype(float)))
    return x, n


def resus_level_label(row):
    """Highest resuscitation level present in a chart, mirroring kbth's highest-yes logic.
    Returns 'None' (no Yes), a level name, or None if the row is entirely missing."""
    if row.isna().all():
        return None
    for i in range(len(RESUS) - 1, -1, -1):
        v = row.iloc[i]
        if pd.isna(v):
            continue
        if v == "Yes":
            return RESUS[i]
    # no Yes anywhere -> 'None' category if "Resuscitation Done" == "None"
    return "None"


# =========================================================================================
# 1) COMPLETENESS  (paired PBR vs EMR)
# =========================================================================================
rows = []
raw_path = os.path.join(OUT, "completeness_raw.csv")
fh = open(raw_path, "w")
fh.write("domain,variable,pb_x,pb_pct,pb_lo,pb_hi,emr_x,emr_pct,emr_lo,emr_hi,"
         "n,diff_pct,diff_lo,diff_hi,mcnemar_midp,mcnemar_exact,mcnemar_asym,b_disc,c_disc\n")
for domain, var in ALL_VARS:
    a, b, c, d = completeness_2x2(var)
    n = a + b + c + d
    pb_x, emr_x = a + b, a + c
    pb_pct, pb_lo, pb_hi = [v * 100 for v in S.wilson_ci(pb_x, n)]
    emr_pct, emr_lo, emr_hi = [v * 100 for v in S.wilson_ci(emr_x, n)]
    diff, dlo, dhi = [v * 100 for v in S.newcombe_paired_diff_ci(a, b, c, d)]
    p_mid = S.mcnemar_midp(b, c)
    p_exact = S.mcnemar_exact(b, c)
    p_asym = S.mcnemar_asymptotic(b, c)
    fh.write(f"{domain},{disp(var)},{pb_x},{pb_pct:.2f},{pb_lo:.2f},{pb_hi:.2f},"
             f"{emr_x},{emr_pct:.2f},{emr_lo:.2f},{emr_hi:.2f},{n},"
             f"{diff:.2f},{dlo:.2f},{dhi:.2f},{p_mid:.5f},{p_exact:.5f},{p_asym:.5f},{b},{c}\n")
    fh.flush()
    rows.append(dict(domain=domain, variable=disp(var), pb_x=pb_x, pb_pct=pb_pct, pb_lo=pb_lo, pb_hi=pb_hi,
                     emr_x=emr_x, emr_pct=emr_pct, emr_lo=emr_lo, emr_hi=emr_hi, n=n,
                     diff_pct=diff, diff_lo=dlo, diff_hi=dhi,
                     mcnemar_midp=p_mid, mcnemar_exact=p_exact, mcnemar_asym=p_asym))
    print(f"[completeness] {var:28s} PB={pb_pct:5.1f}% EMR={emr_pct:5.1f}% "
          f"diff={diff:+6.1f} ({dlo:+.1f},{dhi:+.1f}) midp={p_mid:.4f}", flush=True)
fh.close()

# Benjamini-Hochberg across the 24 completeness tests (mid-p), then write final table.
q = S.benjamini_hochberg([r["mcnemar_midp"] for r in rows])
for r, qv in zip(rows, q):
    r["bh_q_midp"] = qv
pd.DataFrame(rows).to_csv(os.path.join(OUT, "completeness.csv"), index=False)
print(f"\n-> wrote completeness.csv ({len(rows)} variables)\n", flush=True)

# =========================================================================================
# 2) VALIDITY  (per source, among present; descriptive with explicit n)
# =========================================================================================
vrows = []
vpath = os.path.join(OUT, "validity.csv")
fh = open(vpath, "w")
fh.write("domain,variable,pb_valid_x,pb_n_present,pb_pct,pb_lo,pb_hi,"
         "emr_valid_x,emr_n_present,emr_pct,emr_lo,emr_hi\n")
for domain, var in ALL_VARS:
    pb_x, pb_n = validity_among_present(kbth.pb_valid_w_na, present_mask(pb, var), var)
    emr_x, emr_n = validity_among_present(kbth.emr_valid_w_na, present_mask(emr, var), var)
    pb_pct, pb_lo, pb_hi = [x * 100 for x in S.wilson_ci(pb_x, pb_n)]
    emr_pct, emr_lo, emr_hi = [x * 100 for x in S.wilson_ci(emr_x, emr_n)]
    fh.write(f"{domain},{disp(var)},{pb_x},{pb_n},{pb_pct:.2f},{pb_lo:.2f},{pb_hi:.2f},"
             f"{emr_x},{emr_n},{emr_pct:.2f},{emr_lo:.2f},{emr_hi:.2f}\n")
    fh.flush()
    vrows.append(dict(domain=domain, variable=disp(var), pb_valid_x=pb_x, pb_n_present=pb_n,
                      pb_pct=pb_pct, emr_valid_x=emr_x, emr_n_present=emr_n, emr_pct=emr_pct))
    print(f"[validity]     {var:28s} PB={pb_pct:5.1f}% (n={pb_n:3d})  "
          f"EMR={emr_pct:5.1f}% (n={emr_n:3d})", flush=True)
fh.close()
print(f"\n-> wrote validity.csv\n", flush=True)

# =========================================================================================
# 3) AGREEMENT WITH PBR  (among co-present charts) + kappa/PABAK for categorical
# =========================================================================================
arows = []
apath = os.path.join(OUT, "agreement.csv")
fh = open(apath, "w")
fh.write("domain,variable,n_both,match_x,agree_pct,agree_lo,agree_hi,"
         "kappa,pabak,pos_agr,neg_agr,k_cats,kappa_note\n")

# precompute resuscitation co-present labels once
resus_pb_lab = pb[RESUS].apply(resus_level_label, axis=1)
resus_emr_lab = emr[RESUS].apply(resus_level_label, axis=1)

for domain, var in ALL_VARS:
    is_cat = var in CATEGORICAL
    if var == "Resuscitation":
        co = (~(pb[RESUS].isna().all(axis=1) | emr[RESUS].isna().all(axis=1)))
        n_both = int(co.sum())
        match_x = int(kbth.con_wo_na.sum()) if n_both else 0
        lab_pb = resus_pb_lab[co].tolist()
        lab_emr = resus_emr_lab[co].tolist()
    else:
        # Co-present = both raw values actually present (consistent with completeness),
        # NOT the cleaned-composite-string test, which mis-flags maturity's "NA-NA-NA".
        co = present_mask(pb, var) & present_mask(emr, var)
        n_both = int(co.sum())
        pbv = kbth.pb_clean.loc[co, f"{var}_clean"].astype(str).str.strip()
        emrv = kbth.emr_clean.loc[co, f"{var}_clean"].astype(str).str.strip()
        match_x = int((pbv.values == emrv.values).sum()) if n_both else 0
        lab_pb = pbv.tolist()
        lab_emr = emrv.tolist()

    if n_both == 0:
        ag_pct = ag_lo = ag_hi = float("nan")
    else:
        ag_pct, ag_lo, ag_hi = [x * 100 for x in S.wilson_ci(match_x, n_both)]

    kappa = pabak = pos = neg = float("nan")
    kcats = ""
    if not is_cat:
        knote = "n/a_continuous(use_ICC/BlandAltman)"
    elif n_both == 0:
        knote = "n/a_no_copresent"
    else:
        res = S.categorical_agreement(lab_pb, lab_emr)
        kappa, pabak, kcats = res["kappa"], res["pabak"], res["k"]
        # kappa and percent agreement must come from the same pairs (JMIR round-2 ed. comment 4)
        assert res["n"] == n_both, f"{var}: kappa used {res['n']} of {n_both} co-present pairs"
        assert not (kappa == kappa) or kappa <= match_x / n_both + 1e-12, f"{var}: kappa > observed agreement"
        pos, neg = res.get("pos_agr", float("nan")), res.get("neg_agr", float("nan"))
        d_pb = len({str(x).strip().lower() for x in lab_pb if not S._is_missing_label(x)})
        d_emr = len({str(x).strip().lower() for x in lab_emr if not S._is_missing_label(x)})
        if d_pb < 2 or d_emr < 2:
            knote = "not_interpretable_constant_rater"   # e.g. EMR all one value
        elif n_both < 10:
            knote = "unstable_small_n"
        else:
            knote = "ok"

    fh.write(f"{domain},{disp(var)},{n_both},{match_x},"
             f"{ag_pct:.2f},{ag_lo:.2f},{ag_hi:.2f},"
             f"{kappa if kappa==kappa else ''},{pabak if pabak==pabak else ''},"
             f"{pos if pos==pos else ''},{neg if neg==neg else ''},{kcats},{knote}\n")
    fh.flush()
    arows.append(dict(domain=domain, variable=disp(var), n_both=n_both, match_x=match_x,
                      agree_pct=ag_pct, kappa=kappa, pabak=pabak))
    ks = f"k={kappa:.2f}" if kappa == kappa else "k=n/a"
    print(f"[agreement]    {var:28s} {ag_pct:5.1f}% (n={n_both:3d})  {ks}", flush=True)
fh.close()
print(f"\n-> wrote agreement.csv\n", flush=True)

# =========================================================================================
# 4) DOMAIN-LEVEL POOLED PROPORTIONS  (Sigma x / Sigma n) -- replaces mean-of-means
# =========================================================================================
comp = {r["variable"]: r for r in rows}
val = {r["variable"]: r for r in vrows}
agr = {r["variable"]: r for r in arows}

dpath = os.path.join(OUT, "domain_pooled.csv")
fh = open(dpath, "w")
fh.write("scope,metric,pb_or_both,x,n,pct,lo,hi\n")

def emit_pool(scope, metric, who, x, n):
    pct, lo, hi, _ = S.pooled_proportion(x, n)
    fh.write(f"{scope},{metric},{who},{x},{n},{pct:.2f},{lo:.2f},{hi:.2f}\n")
    fh.flush()
    print(f"[pooled] {scope:10s} {metric:12s} {who:5s}: {pct:5.1f}% ({x}/{n})", flush=True)

scopes = [(d, vs) for d, vs in DOMAINS] + [("Overall", [v for _, v in ALL_VARS])]
for scope, vlist in scopes:
    dv = [disp(v) for v in vlist]
    # completeness pooled (per source)
    emit_pool(scope, "completeness", "PB",  sum(comp[v]["pb_x"] for v in dv),  sum(comp[v]["n"] for v in dv))
    emit_pool(scope, "completeness", "EMR", sum(comp[v]["emr_x"] for v in dv), sum(comp[v]["n"] for v in dv))
    # validity pooled (among present, per source)
    emit_pool(scope, "validity", "PB",  sum(val[v]["pb_valid_x"] for v in dv),  sum(val[v]["pb_n_present"] for v in dv))
    emit_pool(scope, "validity", "EMR", sum(val[v]["emr_valid_x"] for v in dv), sum(val[v]["emr_n_present"] for v in dv))
    # agreement pooled (among co-present)
    emit_pool(scope, "agreement", "both", sum(agr[v]["match_x"] for v in dv), sum(agr[v]["n_both"] for v in dv))
fh.close()
print(f"\n-> wrote domain_pooled.csv\n", flush=True)

# =========================================================================================
# 5) Quick before/after sanity vs submitted abstract numbers
# =========================================================================================
ov_pb = sum(comp[disp(v)]["pb_x"] for _, v in ALL_VARS)
ov_emr = sum(comp[disp(v)]["emr_x"] for _, v in ALL_VARS)
ov_n = sum(comp[disp(v)]["n"] for _, v in ALL_VARS)
mean_pb = np.mean([comp[disp(v)]["pb_pct"] for _, v in ALL_VARS])
mean_emr = np.mean([comp[disp(v)]["emr_pct"] for _, v in ALL_VARS])
print("=" * 78, flush=True)
print("OVERALL COMPLETENESS  (the abstract's 81.3% vs 37.0%)", flush=True)
print(f"  submitted (mean-of-means):   PB {mean_pb:.1f}%   EMR {mean_emr:.1f}%", flush=True)
print(f"  corrected (pooled x/n):      PB {ov_pb/ov_n*100:.1f}%   EMR {ov_emr/ov_n*100:.1f}%   "
      f"(PB {ov_pb}/{ov_n}, EMR {ov_emr}/{ov_n})", flush=True)
print("=" * 78, flush=True)
print("Done. Outputs in analysis/results/: completeness.csv, validity.csv, agreement.csv, domain_pooled.csv", flush=True)
