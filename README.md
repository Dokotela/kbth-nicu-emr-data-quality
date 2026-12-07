# Analysis code: EMR vs paper records in a neonatal intensive care unit

Analysis code for *Data Quality of an Electronic Medical Record System in a
Resource-Limited Neonatal Intensive Care Unit: Retrospective Comparison With Paper
Records* (JMIR Medical Informatics, manuscript 94976).

The study compared the electronic medical record (EMR) with the paper-based record
(PBR) for 221 newborns admitted to the Korle Bu Teaching Hospital (KBTH) NICU,
Accra, Ghana, July–December 2022, on completeness, validity and agreement.

## No data in this repository

This repository holds code only. The study data are not public; the study team
reviews each request. Requests go by email to the corresponding and first
authors, stating who is requesting the data and the intended use (see the
article's Data Availability statement). `.gitignore` excludes every data file and
every output directory, because some outputs are chart-level.

## Reproducing the results

1. Python 3.12 or later (results were checked identical on 3.14.4).
   `pip install -r requirements.txt`
2. Put the two extraction files, `PB.csv` (paper records) and `EMR.csv`, in the
   repository root.
3. `bash run_all.sh` (set `PYTHON=/path/to/python` to choose an interpreter).

Outputs go to `analysis/results/`, `analysis/tables/` and `analysis/figures/`
(`analysis/figures_portal/` holds the same figures at 1200 px). The script ends by
checking that every output uses the 221 analysed pairs.

## What each file does

| File | Produces |
|---|---|
| `kbth.py` | Loads both files, applies the pairing corrections, cleans values and applies the per-variable validity rules |
| `pair_corrections.py` | Re-pairs nine September records and drops one duplicate pair (222 selected → 221 analysed) |
| `analysis/statlib.py` | Wilson and Newcombe CIs, McNemar mid-P, Benjamini-Hochberg, Cohen κ, PABAK; `python analysis/statlib.py` runs a self-test |
| `analysis/analysis.py` | Per-variable completeness, validity and agreement, and pooled domain proportions (Figures 2–5, Appendices 2–4) |
| `analysis/overall_difference.py` | Overall PBR–EMR completeness difference with the chart as the unit of analysis (paired t-test and 95% CI) |
| `analysis/marital_sensitivity.py` | Sensitivity analysis excluding marital status |
| `analysis/diag_kappa.py` | Value cross-tabulations behind κ for skewed categorical variables (insurance) |
| `analysis/scanned_referral_analysis.py` | EMR completeness by whether a scanned NICU referral form was attached |
| `analysis/make_tables.py` | Multimedia Appendices 2–4 |
| `analysis/make_variable_accounting.py`, `analysis/build_appendix5.py`, `analysis/md_to_html.py` | Multimedia Appendix 5 (variables and validity rules) |
| `analysis/flow_diagram.py` | Figure 1 (record flow) |
| `analysis/plots.py` | Figures 2–5 |
