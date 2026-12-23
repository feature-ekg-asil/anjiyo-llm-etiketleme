"""Aynı modelin iki koşumu (k1, k2) arasında tutarlılık: 3-etiket doğruluğu (k1, k2), en az bir etiketi değişen
hasta sayısı (E1/E2/E3 ayrı), 3-etiket için kesin McNemar.

    python src/analiz/tutarlilik.py --gt GT.csv --model k1=k1.jsonl --model k2=k2.jsonl
"""
import argparse

from _ortak import modelleri_yukle, ortak_argumanlar
from istatistik import mcnemar_kesin


def main():
    a = ortak_argumanlar(argparse.ArgumentParser()).parse_args()
    HB = modelleri_yukle(a)
    assert len(HB) == 2, "tam olarak iki koşum verin (--model k1=... --model k2=...)"
    (a1, h1), (a2, h2) = HB.items()
    H = sorted(set(h1) & set(h2))
    deg = {i: [h for h in H if h1[h][f"pred{i}"] != h2[h][f"pred{i}"]] for i in (1, 2, 3)}
    n10, n01, p = mcnemar_kesin([h1[h]["tam"] for h in H], [h2[h]["tam"] for h in H])
    print(f"n={len(H)} | 3-etiket {a1}={sum(h1[h]['tam'] for h in H) / len(H):.4f} {a2}={sum(h2[h]['tam'] for h in H) / len(H):.4f}")
    print(f"değişen hasta: {len(set(sum(deg.values(), [])))} (E1 {len(deg[1])}, E2 {len(deg[2])}, E3 {len(deg[3])})")
    print(f"McNemar: {a1} doğru/{a2} yanlış={n10}, tersi={n01}, p={p:.4g}")


if __name__ == "__main__":
    main()
