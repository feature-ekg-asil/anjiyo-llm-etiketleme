"""Ana tablo: her model için E1/E2/E3/3-etiket doğruluğu, 3-etiket bootstrap %95 GA, geçersiz çıktı;
referans modele karşı kesin McNemar (3-etiket) ve Holm düzeltmesi.

    python src/analiz/ana_tablo.py --gt GT.csv --model sol=sol.jsonl --model opus=opus.jsonl --referans sol --cikti ana.csv
"""
import argparse

import pandas as pd

from _ortak import modelleri_yukle, ortak_argumanlar
from istatistik import bootstrap_ga, holm, mcnemar_kesin


def main():
    ap = ortak_argumanlar(argparse.ArgumentParser())
    ap.add_argument("--referans", help="McNemar karşılaştırmasındaki referans model adı")
    ap.add_argument("--cikti", default="ana_tablo.csv")
    a = ap.parse_args()
    HB = modelleri_yukle(a)
    satir = []
    for ad, hb in HB.items():
        H = sorted(hb)
        v = [hb[h]["tam"] for h in H]
        lo, hi = bootstrap_ga(v)
        satir.append({"tablo": "metrik", "model": ad, "n": len(H),
                      **{e: sum(hb[h][k] for h in H) / len(H) for e, k in (("E1", "ok1"), ("E2", "ok2"), ("E3", "ok3"))},
                      "etiket3_tam": sum(v) / len(H), "etiket3_GA95": f"[{lo:.4f}, {hi:.4f}]",
                      "gecersiz": sum(not hb[h]["gecerli"] for h in H)})
    if a.referans:
        ref = HB[a.referans]
        mc = []
        for ad, hb in HB.items():
            if ad == a.referans:
                continue
            H = sorted(set(hb) & set(ref))
            n10, n01, p = mcnemar_kesin([hb[h]["tam"] for h in H], [ref[h]["tam"] for h in H])
            mc.append({"tablo": "mcnemar", "model": ad, "referans": a.referans, "n": len(H),
                       "model_dogru_ref_yanlis": n10, "model_yanlis_ref_dogru": n01, "p_ham": p})
        for r, ph in zip(mc, holm([r["p_ham"] for r in mc])):
            r["p_holm"] = ph
        satir += mc
    df = pd.DataFrame(satir)
    df.to_csv(a.cikti, index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
