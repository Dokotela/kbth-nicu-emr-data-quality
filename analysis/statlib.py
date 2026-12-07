"""
Statistical primitives for the KBTH revision, built to address reviewer comments:
  - McNemar's test for paired binary outcomes        (ed#9, CW#6)
  - Newcombe MOVER-Wilson CI for paired-proportion difference, bounded to [-1,1]
    so estimate and CI are always consistent and never escape logical range  (ed#8, CW#9)
  - Wilson score CI for a single proportion (used for per-source rates + pooled)  (A3)
  - Cohen's kappa, chance-corrected agreement                                 (CW#8)
  - Pooled proportion across variables (Σx/Σn), not mean-of-means             (ed#16, CW#16)

No external dependency beyond scipy (statsmodels not required).
All percentages are returned on the 0-100 scale unless noted.
"""
import math
from scipy import stats


def wilson_ci(x, n, conf=0.95):
    """Wilson score interval for a single proportion. Returns (p, lo, hi) on 0-1 scale."""
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    z = stats.norm.ppf(1 - (1 - conf) / 2)
    p = x / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (p, centre - half, centre + half)


def mcnemar_exact(b, c):
    """
    Exact (binomial, conditional) McNemar two-sided p-value from the two discordant counts:
      b = PB-positive / EMR-negative, c = PB-negative / EMR-positive.
    Concordant cells (a, d) carry no information and are not used.
    Returns p-value; 1.0 when there are no discordant pairs.
    NOTE: the exact conditional test is CONSERVATIVE (low power); Fagerland et al. (2013)
    recommend mid-p or asymptotic instead. Kept here as a conservative sensitivity value.
    """
    n = b + c
    if n == 0:
        return 1.0
    return float(stats.binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)


def mcnemar_midp(b, c):
    """
    Mid-p McNemar two-sided p-value (Fagerland, Lydersen & Laake 2013) — the recommended
    PRIMARY test for paired binary data: valid for small discordant counts yet not
    conservative like the exact conditional test.
      mid-p = exact_two_sided - P(X = min(b,c))  under X ~ Binomial(b+c, 0.5).
    Returns p-value; 1.0 when there are no discordant pairs.
    """
    n = b + c
    if n == 0:
        return 1.0
    x = min(b, c)
    p_le = stats.binom.cdf(x, n, 0.5)
    p_eq = stats.binom.pmf(x, n, 0.5)
    return float(min(1.0, 2 * (p_le - 0.5 * p_eq)))


def mcnemar_asymptotic(b, c, continuity=False):
    """
    Asymptotic McNemar chi-square two-sided p-value (1 df). Reliable when b+c is not tiny.
    continuity=True applies Edwards' continuity correction.
    """
    n = b + c
    if n == 0:
        return 1.0
    stat = (abs(b - c) - (1 if continuity else 0)) ** 2 / n
    return float(stats.chi2.sf(stat, 1))


def benjamini_hochberg(pvals):
    """
    Benjamini-Hochberg FDR adjustment. Input: list of p-values (NaNs allowed, passed through).
    Returns list of q-values in the original order. Controls the false discovery rate across
    the family of per-variable tests (multiple-comparisons concern raised by external review).
    """
    indexed = [(i, p) for i, p in enumerate(pvals) if p is not None and not (isinstance(p, float) and math.isnan(p))]
    m = len(indexed)
    q = [float("nan")] * len(pvals)
    if m == 0:
        return q
    indexed.sort(key=lambda t: t[1])
    prev = 1.0
    # step-up from largest p to smallest, enforcing monotonicity
    for rank in range(m, 0, -1):
        i, p = indexed[rank - 1]
        val = min(prev, p * m / rank)
        q[i] = val
        prev = val
    return q


def pabak(a, b, c, d):
    """Prevalence-Adjusted Bias-Adjusted Kappa = 2*po - 1. Robust to the 'kappa paradox'
    on highly skewed variables (e.g. Sex, Insurance) where Cohen's kappa misleads."""
    n = a + b + c + d
    if n == 0:
        return float("nan")
    po = (a + d) / n
    return 2 * po - 1


def specific_agreement(a, b, c, d):
    """Positive and negative specific agreement (Cicchetti & Feinstein) for a 2x2 table.
    Reported alongside kappa for skewed variables. Returns (pos, neg)."""
    pos_den = 2 * a + b + c
    neg_den = 2 * d + b + c
    pos = (2 * a / pos_den) if pos_den else float("nan")
    neg = (2 * d / neg_den) if neg_den else float("nan")
    return (pos, neg)


def newcombe_paired_diff_ci(a, b, c, d, conf=0.95):
    """
    Newcombe (1998) MOVER-Wilson confidence interval for the difference of two
    PAIRED proportions, from the 2x2 table of paired binary outcomes:
        a = both positive
        b = source1 positive, source2 negative
        c = source1 negative, source2 positive
        d = both negative
    Difference = p1 - p2 = (b - c)/n, where p1=(a+b)/n is source1's rate.
    Returns (diff, lo, hi) on 0-1 scale; bounds are guaranteed within [-1, 1].
    """
    n = a + b + c + d
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p1 = (a + b) / n
    p2 = (a + c) / n
    diff = p1 - p2
    _, l1, u1 = wilson_ci(a + b, n, conf)
    _, l2, u2 = wilson_ci(a + c, n, conf)

    # Estimated correlation (phi) between the two marginals; 0 if a margin is degenerate.
    denom = (a + b) * (c + d) * (a + c) * (b + d)
    if denom <= 0:
        phi = 0.0
    else:
        phi = (a * d - b * c) / math.sqrt(denom)

    lo = diff - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    hi = diff + math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return (diff, lo, hi)


def cohen_kappa(a, b, c, d):
    """
    Cohen's kappa for a 2x2 paired-agreement table (chance-corrected agreement).
      a,d = agreement cells; b,c = disagreement cells.
    Returns kappa (or nan if undefined).
    """
    n = a + b + c + d
    if n == 0:
        return float("nan")
    po = (a + d) / n
    p_pos = ((a + b) / n) * ((a + c) / n)
    p_neg = ((c + d) / n) * ((b + d) / n)
    pe = p_pos + p_neg
    if pe == 1:
        return float("nan")
    return (po - pe) / (1 - pe)


def pooled_proportion(x_total, n_total, conf=0.95):
    """Pooled proportion Σx/Σn with Wilson CI. Returns (pct, lo_pct, hi_pct, n) on 0-100 scale."""
    if n_total == 0:
        return (float("nan"), float("nan"), float("nan"), 0)
    p, lo, hi = wilson_ci(x_total, n_total, conf)
    return (p * 100, lo * 100, hi * 100, n_total)


def paired_binary_2x2(s1, s2):
    """
    Build the paired 2x2 (a,b,c,d) from two aligned boolean iterables (source1, source2).
    Rows with either value None/NaN are dropped (caller controls inclusion upstream).
    a=both True, b=s1 True/s2 False, c=s1 False/s2 True, d=both False.
    """
    a = b = c = d = 0
    for x, y in zip(s1, s2):
        if x is None or y is None or (isinstance(x, float) and math.isnan(x)) or (isinstance(y, float) and math.isnan(y)):
            continue
        x, y = bool(x), bool(y)
        if x and y:
            a += 1
        elif x and not y:
            b += 1
        elif not x and y:
            c += 1
        else:
            d += 1
    return a, b, c, d


def _is_missing_label(x):
    if x is None:
        return True
    if isinstance(x, float) and math.isnan(x):
        return True
    # "None" is NOT missing: it is a real category (e.g. Resuscitation = None, i.e. no
    # resuscitation). Treating it as missing silently dropped 31 of 81 resuscitation pairs
    # and inflated kappa from 0.64 to 0.82 (JMIR round-2 editorial comment 4).
    s = str(x).strip().lower()
    return s in ("", "na", "nan", "<na>")


def categorical_agreement(labels1, labels2):
    """
    Chance-corrected agreement for two aligned label sequences (the value cross-tabulation),
    used for CATEGORICAL agreement-with-PBR. Pairs with a missing label on either side are dropped.
    Returns dict: n, po (observed agreement), kappa (Cohen), pabak (k-category PABAK), k (#categories).
    For binary (k=2) also returns pos/neg specific agreement.
    """
    pairs = [(a, b) for a, b in zip(labels1, labels2)
             if not _is_missing_label(a) and not _is_missing_label(b)]
    n = len(pairs)
    if n == 0:
        return {"n": 0, "po": float("nan"), "kappa": float("nan"), "pabak": float("nan"), "k": 0}
    cats = sorted({str(x) for p in pairs for x in p})
    idx = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    m = [[0] * k for _ in range(k)]
    for a, b in pairs:
        m[idx[str(a)]][idx[str(b)]] += 1
    po = sum(m[i][i] for i in range(k)) / n
    row = [sum(m[i]) / n for i in range(k)]
    col = [sum(m[i][j] for i in range(k)) / n for j in range(k)]
    pe = sum(row[i] * col[i] for i in range(k))
    kappa = (po - pe) / (1 - pe) if pe != 1 else float("nan")
    pabak = (k * po - 1) / (k - 1) if k > 1 else float("nan")
    out = {"n": n, "po": po, "kappa": kappa, "pabak": pabak, "k": k}
    if k == 2:
        a, b, c, d = m[0][0], m[0][1], m[1][0], m[1][1]
        out["pos_agr"], out["neg_agr"] = specific_agreement(a, b, c, d)
    return out


if __name__ == "__main__":
    # Self-test: write results incrementally so partial output survives any crash.
    import os
    out = os.path.join(os.path.dirname(__file__), "statlib_selftest.tsv")
    fh = open(out, "w")
    fh.write("check\tresult\texpected\n")

    def emit(name, got, exp):
        fh.write(f"{name}\t{got}\t{exp}\n")
        fh.flush()
        print(f"{name}: {got}  (expected {exp})", flush=True)

    # Wilson: 81/100 -> ~ (0.721, 0.875)  (known reference)
    p, lo, hi = wilson_ci(81, 100)
    emit("wilson(81,100)", f"p={p:.3f} ci=({lo:.3f},{hi:.3f})", "p=0.810 ci~(0.721,0.875)")

    # McNemar exact, b=12,c=5 discordant -> two-sided exact p ~ 0.1435
    emit("mcnemar_exact(12,5)", f"{mcnemar_exact(12,5):.4f}", "~0.1435 (conservative)")
    emit("mcnemar_midp(12,5)", f"{mcnemar_midp(12,5):.4f}", "< exact, ~0.108 (primary)")
    emit("mcnemar_asymptotic(12,5)", f"{mcnemar_asymptotic(12,5):.4f}", "~0.0896 (no CC)")
    emit("mcnemar_asymptotic(12,5,CC)", f"{mcnemar_asymptotic(12,5,True):.4f}", "~0.1456 (with CC)")
    emit("mcnemar_exact(0,0)", f"{mcnemar_exact(0,0):.4f}", "1.0 (no discordant)")

    # Benjamini-Hochberg q-values for a small family
    emit("bh([.001,.04,.5])", f"{[round(x,4) for x in benjamini_hochberg([.001,.04,.5])]}", "[0.003, 0.06, 0.5]")

    # PABAK & specific agreement: skewed near-perfect agreement (Sex-like) a=220,d=0,b=1,c=1
    emit("pabak(220,1,1,0)", f"{pabak(220,1,1,0):.3f}", "~0.982 (high, unlike paradoxical kappa)")
    emit("kappa(220,1,1,0)", f"{cohen_kappa(220,1,1,0):.3f}", "low/paradoxical despite 99% agreement")
    pos, neg = specific_agreement(220, 1, 1, 0)
    emit("specific_agr(220,1,1,0)", f"pos={pos:.3f} neg={neg:.3f}", "pos~0.995 high, neg~0 (no negatives)")

    # Newcombe paired: a=10,b=12,c=5,d=15 -> diff=(12-5)/42=0.1667, CI brackets it within [-1,1]
    diff, lo, hi = newcombe_paired_diff_ci(10, 12, 5, 15)
    emit("newcombe(10,12,5,15)", f"diff={diff:.4f} ci=({lo:.4f},{hi:.4f})", "diff=0.1667, CI brackets & within [-1,1]")

    # Degenerate (the [0,0]-bug regime): both nearly all-positive, b=0,c=1
    diff, lo, hi = newcombe_paired_diff_ci(220, 0, 1, 1)
    emit("newcombe(220,0,1,1)", f"diff={diff:.4f} ci=({lo:.4f},{hi:.4f})", "small negative diff, CI contains it (NOT [0,0])")

    # Kappa: perfect agreement a=50,d=50 -> 1.0 ; chance-level -> ~0
    emit("kappa(50,0,0,50)", f"{cohen_kappa(50,0,0,50):.3f}", "1.000")
    emit("kappa(25,25,25,25)", f"{cohen_kappa(25,25,25,25):.3f}", "0.000")

    # Pooled vs mean-of-means demo: var1 9/10, var2 1/100 -> pooled=10/110=9.1% vs mean=(90+1)/2=45.5%
    pct, lo, hi, n = pooled_proportion(9 + 1, 10 + 100)
    emit("pooled(10/110)", f"{pct:.1f}% n={n}", "9.1% (mean-of-means would wrongly be 45.5%)")

    # "None" is a category, not missing: all 6 pairs kept, kappa never exceeds observed agreement
    r = categorical_agreement(["None", "None", "None", "Yes", "Yes", "None"],
                              ["None", "None", "Yes", "Yes", "None", "None"])
    emit("cat_agree_keeps_None", f"n={r['n']} po={r['po']:.3f} kappa={r['kappa']:.3f}",
         "n=6 po=0.667 kappa=0.250 (kappa <= po)")
    assert r["n"] == 6 and r["kappa"] <= r["po"], "categorical_agreement dropped a 'None' category"

    fh.close()
    print(f"\nself-test written to {out}", flush=True)
