"""İstatistik yardımcıları: bootstrap %95 GA, kesin (binom) McNemar, Holm düzeltmesi, Wilson GA, Cohen kappa."""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest

B, SEED = 2000, 42


def bootstrap_ga(v, b=B, seed=SEED):
    """v: hasta bazında 0/1 vektörü. Yüzdelik bootstrap %95 GA (hasta düzeyinde yeniden örnekleme)."""
    v = np.asarray(v, float)
    idx = np.random.default_rng(seed).integers(0, len(v), size=(b, len(v)))
    bs = v[idx].mean(axis=1)
    return float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def mcnemar_kesin(a, b):
    """a, b: aynı hastalarda iki yöntemin doğru(1)/yanlış(0) vektörleri. (n10, n01, p) döner."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(min(n10, n01), n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return n10, n01, float(p)


def holm(p_listesi):
    """Holm-Bonferroni düzeltilmiş p değerleri (girdi sırasıyla)."""
    m = len(p_listesi)
    out, onceki = [0.0] * m, 0.0
    for j, i in enumerate(sorted(range(m), key=lambda i: p_listesi[i])):
        onceki = max(onceki, min(1.0, (m - j) * p_listesi[i]))
        out[i] = onceki
    return out


def wilson(k, n, z=1.959964):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def kappa(tp, tn, fp, fn):
    n = tp + tn + fp + fn
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")
