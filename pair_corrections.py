"""Record-pairing corrections confirmed by the KBTH site team (Lomotey, email to the
authors, October 2026; exact date unknown). Matching was done on the hospital
(LHIMS) ID number and date of birth, which are not in PB.csv / EMR.csv.

EMR_TO_PB: the EMR row with this Study ID holds the data for the paper record with
that Study ID. Paper charts in this September block were renumbered by hand, which
is where the error came from. The map is a permutation of the same nine IDs.

DROP_PAIRS: EMR 072 was extracted under another newborn's hospital ID, so it duplicates
EMR 046. Paper 072 has no EMR extraction of its own and the paper chart cannot be
re-retrieved, so the pair is excluded (flow diagram: extraction error found during
data cleaning).
"""
import pandas as pd

EMR_TO_PB = {81: 94, 82: 81, 83: 82, 84: 83, 85: 84, 86: 87, 87: 86, 91: 85, 94: 91}
DROP_PAIRS = [72]

assert sorted(EMR_TO_PB) == sorted(EMR_TO_PB.values())


def apply(pb: pd.DataFrame, emr: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (pb, emr) aligned row for row by paper Study ID, with DROP_PAIRS removed.

    EMR 'Study ID' is rewritten to the paired paper ID; 'Paird ID' keeps the original
    EMR label (e.g. ER081) so every row stays traceable to EMR.csv.
    """
    pb, emr = pb.copy(), emr.copy()
    for df in (pb, emr):
        df["Study ID"] = df["Study ID"].astype(int)
    emr["Study ID"] = emr["Study ID"].map(lambda s: EMR_TO_PB.get(s, s))
    pb = pb[~pb["Study ID"].isin(DROP_PAIRS)].sort_values("Study ID").reset_index(drop=True)
    emr = emr[~emr["Study ID"].isin(DROP_PAIRS)].sort_values("Study ID").reset_index(drop=True)
    assert pb["Study ID"].is_unique and emr["Study ID"].is_unique
    assert pb["Study ID"].tolist() == emr["Study ID"].tolist()
    return pb, emr
