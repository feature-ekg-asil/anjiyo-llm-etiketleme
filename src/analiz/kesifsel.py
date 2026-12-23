"""Keşifsel analizler (geçersiz çıktı = yanlış):

  sinif   E1 3x3 karışıklık, sınıf bazında duyarlılık/özgüllük (Wilson %95 GA), ikili E1=2 vs 0/1
          (duyarlılık, özgüllük, PPV, NPV), E2 damar bazında duyarlılık/özgüllük.
  esik    E3'ten sayısal en yüksek yüzde (NORMAL=0, "%N KAH"=N); >=%50 ve >=%70 ikili etiketler için doğruluk,
          duyarlılık, özgüllük, Cohen kappa. BELİRTİLMEMİŞ: aynı kaydın E1'i 2 ise pozitif, değilse negatif.
  uzlasi  Modellerin (E1,E2,E3) üçlüleri: çoğunluk oyu (eşitlikte --oncelik modelinin cevabı) ve k/N uzlaşı
          eşiklerinde kapsam, kabul edilenlerde doğruluk/hata, insana gidecek hasta sayısı.
  hata    Hatalı her etiket için tür: eksik/fazla damar, yüzde farkı, BELİRTİLMEMİŞ-sayı, %100/%99, E1 sınıfı,
          geçersiz çıktı, diğer; model x tür sayımı ve birden fazla modelin yanıldığı hastalar.

    python src/analiz/kesifsel.py sinif  --gt GT.csv --model a=a.jsonl --model b=b.jsonl --cikti sinif.csv
    python src/analiz/kesifsel.py uzlasi --gt GT.csv --model ... --oncelik a --cikti uzlasi.csv
"""
import argparse
import re
from collections import Counter, defaultdict

import pandas as pd

from _ortak import modelleri_yukle, ortak_argumanlar
from istatistik import kappa, wilson

DAMAR = ["LMCA", "LAD", "CX", "RCA"]


def oran(k, n, ad):
    p, lo, hi = wilson(k, n)
    return {ad: p, f"{ad}_GA95": f"[{lo:.4f}, {hi:.4f}]" if n else "", f"{ad}_k_n": f"{k}/{n}"}


def e1_int(d):
    v = d["pred1"] if d["gecerli"] else None
    return v if isinstance(v, int) and v in (0, 1, 2) else None


def damarlar(v):
    if not isinstance(v, str):
        return None
    if v.strip().upper() == "NORMAL":
        return set()
    t = [x.strip() for x in re.sub(r"\s*KAH\s*$", "", v.strip()).split(",") if x.strip()]
    return set(t) if t and all(x in DAMAR for x in t) else None


def e3_yuzde(v):
    if not isinstance(v, str):
        return None
    s = v.strip().upper()
    if s == "NORMAL":
        return 0
    if s.startswith("BELİRTİLMEMİŞ") or s.startswith("BELIRTILMEMIS"):
        return "B"
    m = re.fullmatch(r"%\s*(\d+)\s*KAH", s)
    return int(m.group(1)) if m else None


def ikili(gt, pr):
    tp = sum(g and p for g, p in zip(gt, pr)); tn = sum(not g and not p for g, p in zip(gt, pr))
    fp = sum(not g and p for g, p in zip(gt, pr)); fn = sum(g and not p for g, p in zip(gt, pr))
    return tp, tn, fp, fn


def sinif(HB):
    out = []
    for ad, hb in HB.items():
        H = sorted(hb)
        gt1, pr1 = [hb[h]["gt1"] for h in H], [e1_int(hb[h]) for h in H]
        cm = Counter((a, b if b is not None else "gecersiz") for a, b in zip(gt1, pr1))
        for a in (0, 1, 2):
            out.append({"model": ad, "analiz": "E1_karisiklik", "gt": a,
                        **{f"tahmin_{b}": cm.get((a, b), 0) for b in (0, 1, 2, "gecersiz")}})
        for c in (0, 1, 2):
            tp = sum(a == c and b == c for a, b in zip(gt1, pr1)); pos = gt1.count(c)
            tn = sum(a != c and b is not None and b != c for a, b in zip(gt1, pr1))
            out.append({"model": ad, "analiz": f"E1_sinif_{c}", **oran(tp, pos, "duyarlilik"), **oran(tn, len(H) - pos, "ozgulluk")})
        gb = [a == 2 for a in gt1]
        pb = [(b == 2) if b is not None else (not g) for b, g in zip(pr1, gb)]
        tp, tn, fp, fn = ikili(gb, pb)
        out.append({"model": ad, "analiz": "E1_ikili_2_vs_01", **oran(tp, tp + fn, "duyarlilik"), **oran(tn, tn + fp, "ozgulluk"),
                    **oran(tp, tp + fp, "PPV"), **oran(tn, tn + fn, "NPV")})
        for v in DAMAR:
            gv = [v in (damarlar(hb[h]["gt2"]) or set()) for h in H]
            pv = []
            for h, g in zip(H, gv):
                s = damarlar(hb[h]["pred2"]) if hb[h]["gecerli"] else None
                pv.append((v in s) if s is not None else (not g))
            tp, tn, fp, fn = ikili(gv, pv)
            out.append({"model": ad, "analiz": f"E2_damar_{v}", **oran(tp, tp + fn, "duyarlilik"), **oran(tn, tn + fp, "ozgulluk")})
    return out


def esik(HB):
    out = []
    ilk = next(iter(HB.values()))
    gty = [e3_yuzde(d["gt3"]) for d in ilk.values()]
    out.append({"model": "GT", "analiz": "GT_sayim", "n": len(gty), "gt_en_yuksek_tam_50": gty.count(50),
                "gt_BELIRTILMEMIS": gty.count("B")})
    for ad, hb in HB.items():
        for t in (50, 70):
            gb, pb = [], []
            for d in hb.values():
                y = e3_yuzde(d["gt3"])
                g = (d["gt1"] == 2) if y == "B" else (y is not None and y >= t)
                py = e3_yuzde(d["pred3"]) if d["gecerli"] else None
                if py == "B":
                    p1 = e1_int(d); p = (p1 == 2) if p1 is not None else (not g)
                elif py is None:
                    p = not g
                else:
                    p = py >= t
                gb.append(g); pb.append(p)
            tp, tn, fp, fn = ikili(gb, pb)
            out.append({"model": ad, "analiz": f"esik_>={t}", "n": len(gb), **oran(tp + tn, len(gb), "dogruluk"),
                        **oran(tp, tp + fn, "duyarlilik"), **oran(tn, tn + fp, "ozgulluk"), "kappa": kappa(tp, tn, fp, fn)})
    return out


def uzlasi(HB, oncelik):
    adlar = list(HB)
    H = sorted(set.intersection(*(set(hb) for hb in HB.values())))
    kayit = []
    for h in H:
        oy = [(e1_int(HB[a][h]), HB[a][h]["pred2"], HB[a][h]["pred3"]) if e1_int(HB[a][h]) is not None else None for a in adlar]
        c = Counter(x for x in oy if x is not None)
        if not c:
            kayit.append((0, False)); continue
        enc = max(c.values()); tepe = [u for u, s in c.items() if s == enc]
        cevap = tepe[0] if len(tepe) == 1 else (oy[adlar.index(oncelik)] or tepe[0])
        d = HB[adlar[0]][h]
        kayit.append((enc, cevap == (d["gt1"], d["gt2"], d["gt3"])))
    n = len(H); dog = sum(k[1] for k in kayit)
    out = [{"kural": f"cogunluk_oyu (eşitlikte {oncelik})", "n": n, **oran(dog, n, "dogruluk"), "hata": n - dog}]
    for e in range(len(adlar), len(adlar) // 2, -1):
        kab = [k for k in kayit if k[0] >= e]; dk = sum(k[1] for k in kab)
        out.append({"kural": f">={e}/{len(adlar)}", "n": n, "kabul": len(kab), "kapsam": len(kab) / n,
                    **oran(dk, len(kab), "dogruluk_kabul"), "hata_kabul": len(kab) - dk, "insana_giden": n - len(kab)})
    return out


def hata(HB):
    def tur_e2(g, p):
        g, p = damarlar(g), damarlar(p)
        if g is None or p is None:
            return ["diger"]
        return (["eksik_damar"] if g - p else []) + (["fazla_damar"] if p - g else []) or ["diger"]

    def tur_e3(g, p):
        g, p = e3_yuzde(g), e3_yuzde(p)
        if isinstance(g, int) and isinstance(p, int):
            return ["total_subtotal_100_99"] if {g, p} == {99, 100} else ["yuzde_farkli"]
        if "B" in (g, p) and (isinstance(g, int) or isinstance(p, int)):
            return ["belirtilmemis_sayi"]
        return ["diger"]

    det, yan = [], defaultdict(list)
    for ad, hb in HB.items():
        for h, d in hb.items():
            if d["tam"]:
                continue
            yan[h].append(ad)
            if not d["gecerli"]:
                det.append({"model": ad, "hasta_no": h, "etiket": "E1/E2/E3", "tur": "gecersiz"}); continue
            if not d["ok1"]:
                det.append({"model": ad, "hasta_no": h, "etiket": "E1", "gt": d["gt1"], "tahmin": d["pred1"], "tur": "E1_sinifi"})
            if not d["ok2"]:
                for t in tur_e2(d["gt2"], d["pred2"]):
                    det.append({"model": ad, "hasta_no": h, "etiket": "E2", "gt": d["gt2"], "tahmin": d["pred2"], "tur": t})
            if not d["ok3"]:
                for t in tur_e3(d["gt3"], d["pred3"]):
                    det.append({"model": ad, "hasta_no": h, "etiket": "E3", "gt": d["gt3"], "tahmin": d["pred3"], "tur": t})
    df = pd.DataFrame(det)
    sayim = df.pivot_table(index="model", columns="tur", values="hasta_no", aggfunc="count", fill_value=0) if len(df) else df
    zor = sorted(((h, len(v), ", ".join(v)) for h, v in yan.items() if len(v) > 1), key=lambda x: -x[1])
    return det, sayim, zor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("analiz", choices=["sinif", "esik", "uzlasi", "hata"])
    ortak_argumanlar(ap)
    ap.add_argument("--oncelik", help="uzlaşıda eşitlik bozan model (varsayılan: ilk model)")
    ap.add_argument("--cikti", default="kesifsel.csv")
    a = ap.parse_args()
    HB = modelleri_yukle(a)
    pd.set_option("display.width", 200, "display.max_columns", 30)
    if a.analiz == "hata":
        det, sayim, zor = hata(HB)
        pd.DataFrame(det).to_csv(a.cikti, index=False, encoding="utf-8-sig")
        print(sayim.to_string() if len(sayim) else "hata yok")
        print("birden fazla modelin yanıldığı hastalar:", zor)
        return
    rows = {"sinif": lambda: sinif(HB), "esik": lambda: esik(HB),
            "uzlasi": lambda: uzlasi(HB, a.oncelik or next(iter(HB)))}[a.analiz]()
    df = pd.DataFrame(rows)
    df.to_csv(a.cikti, index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
