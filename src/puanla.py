"""Hasta bazında puanlama: checkpoint (JSONL) + referans etiketler (GT).

Normalizasyon puanlayıcıdakiyle birebir aynıdır (ortak_degerlendirme: normalize_etiket_value, reorder_vessels,
_etiket1_ayristir, _tahminleri_yukle). Geçersiz/eksik çıktı = yanlış. Aynı hasta için birden fazla satır varsa
dosyadaki son satır kullanılır.

GT tablosu (CSV/XLSX) sütunları: Hasta_No, Etiket-1, Etiket-2, Etiket-3.

Örnek:
    python src/puanla.py --gt ornek_veri/ornek_gt.csv --tahmin ornek_veri/ornek_model_ciktilari.jsonl
"""
from __future__ import annotations

import argparse
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ortak_degerlendirme import (  # noqa: E402
    _etiket1_ayristir, _tahminleri_yukle, normalize_etiket_value, reorder_vessels,
)
from prompt_olustur import tablo_oku  # noqa: E402


def norm2(v):
    return reorder_vessels(normalize_etiket_value(v)) if isinstance(v, str) else v


def norm3(v):
    return normalize_etiket_value(v) if isinstance(v, str) else v


def hasta_bazinda(tahmin_jsonl, gt, hastalar=None) -> dict:
    """{hasta_no: {ok1, ok2, ok3, tam, gecerli, gt1..3, pred1..3}}"""
    gt = tablo_oku(gt) if not hasattr(gt, "set_index") else gt
    gt = gt.set_index("Hasta_No")
    tah = _tahminleri_yukle(str(tahmin_jsonl))
    out = {}
    for hn in sorted(hastalar if hastalar is not None else gt.index):
        g = gt.loc[hn]
        gt1, gt2, gt3 = int(g["Etiket-1"]), norm2(g["Etiket-2"]), norm3(g["Etiket-3"])
        k = tah.get(int(hn))
        p = k.get("parse_edilmis") if k else None
        if k is None or k.get("hata") or not isinstance(p, dict) or not {"etiket_1", "etiket_2", "etiket_3"} & set(p):
            out[int(hn)] = dict(ok1=False, ok2=False, ok3=False, tam=False, gecerli=False,
                                gt1=gt1, gt2=gt2, gt3=gt3, pred1=None, pred2=None, pred3=None)
            continue
        p1n, p1ok = _etiket1_ayristir(p.get("etiket_1"))
        p2, p3 = norm2(p.get("etiket_2")), norm3(p.get("etiket_3"))
        d = dict(ok1=bool(p1ok and p1n == gt1), ok2=p2 == gt2, ok3=p3 == gt3, gecerli=True,
                 gt1=gt1, gt2=gt2, gt3=gt3, pred1=p1n if p1ok else p.get("etiket_1"), pred2=p2, pred3=p3)
        d["tam"] = d["ok1"] and d["ok2"] and d["ok3"]
        out[int(hn)] = d
    return out


def ozet(hb: dict) -> dict:
    n = len(hb)
    return {"n": n, "E1": sum(d["ok1"] for d in hb.values()) / n, "E2": sum(d["ok2"] for d in hb.values()) / n,
            "E3": sum(d["ok3"] for d in hb.values()) / n, "etiket3_tam": sum(d["tam"] for d in hb.values()) / n,
            "gecersiz": sum(not d["gecerli"] for d in hb.values())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--tahmin", required=True)
    a = ap.parse_args()
    hb = hasta_bazinda(a.tahmin, a.gt)
    for hn, d in hb.items():
        print(hn, "tam" if d["tam"] else "YANLIŞ", d["pred1"], d["pred2"], d["pred3"], "| GT:", d["gt1"], d["gt2"], d["gt3"])
    print(ozet(hb))


if __name__ == "__main__":
    main()
