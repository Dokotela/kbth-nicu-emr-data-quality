#!/usr/bin/env bash
# Reproduce every number, table and figure in the manuscript from PB.csv and EMR.csv.
# The two data files are not in this repository; place them in the repository root first.
# Run from anywhere:  bash run_all.sh        (uses $PYTHON, default: python3)
# Each step logs to analysis/logs/<step>.log; the script stops on the first failure.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
for f in PB.csv EMR.csv; do
    [[ -f $f ]] || { echo "missing $f in $(pwd): the data are available from the authors on request" >&2; exit 1; }
done
mkdir -p results analysis/results analysis/logs

run() {  # run <log name> <script> [env assignments...]
    local name=$1 script=$2; shift 2
    echo "== $name" >&2
    if ! env "$@" "$PY" "$script" > "analysis/logs/$name.log" 2>&1; then
        echo "FAILED: $name (see analysis/logs/$name.log)" >&2
        exit 1
    fi
}

run statlib_selftest        analysis/statlib.py
run analysis                analysis/analysis.py
run diag_kappa              analysis/diag_kappa.py
run scanned_referral        analysis/scanned_referral_analysis.py
run marital_sensitivity     analysis/marital_sensitivity.py
run overall_difference      analysis/overall_difference.py
run make_tables             analysis/make_tables.py
run variable_accounting     analysis/make_variable_accounting.py
run appendix5               analysis/build_appendix5.py
for prof in print portal; do
    run "flow_$prof"   analysis/flow_diagram.py   FIGPROFILE=$prof
    run "plots_$prof"  analysis/plots.py          FIGPROFILE=$prof
done

# ---- verification: every output must use the analysed count (221), never the 222 selected ----
"$PY" - <<'PYEOF'
import re, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, ".")
import pair_corrections as PC
N = 222 - len(PC.DROP_PAIRS)
comp = pd.read_csv("analysis/results/completeness.csv")
assert (comp["n"] == N).all(), f"completeness n != {N}"
bad = []
for f in sorted(Path("analysis/tables").glob("*")):
    for i, line in enumerate(f.read_text().splitlines(), 1):
        if re.search(r"\b222\b", line) and "selected" not in line:
            bad.append(f"{f}:{i}: {line.strip()[:120]}")
flow = dict(l.split("\t")[:2] for l in Path("analysis/figures/flow_diagram_numbers.tsv").read_text().splitlines()[1:])
assert int(flow["analysed"]) == N, flow
od = pd.read_csv("analysis/results/overall_difference.tsv", sep="\t")
assert (od["n_charts"] == N).all(), "overall_difference.tsv n_charts"
if bad:
    print("Stale 222 in outputs:\n" + "\n".join(bad)); sys.exit(1)
print(f"verified: n = {N} in completeness.csv, tables and flow diagram")
PYEOF
