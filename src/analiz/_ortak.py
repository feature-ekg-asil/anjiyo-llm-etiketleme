"""Analiz betiklerinin ortak argümanları: --gt, --model AD=checkpoint.jsonl (tekrarlanabilir), --hastalar (opsiyonel)."""
from __future__ import annotations

import json
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from puanla import hasta_bazinda  # noqa: E402,F401


def ortak_argumanlar(ap):
    ap.add_argument("--gt", required=True, help="referans etiket tablosu (CSV/XLSX)")
    ap.add_argument("--model", action="append", required=True, metavar="AD=CHECKPOINT",
                    help="model adı ve checkpoint yolu; birden fazla kez verilebilir")
    ap.add_argument("--hastalar", help="değerlendirilecek Hasta_No listesi (JSON dizi); verilmezse GT'deki tüm hastalar")
    return ap


def modelleri_yukle(a) -> dict:
    hastalar = json.load(open(a.hastalar, encoding="utf-8")) if a.hastalar else None
    out = {}
    for m in a.model:
        ad, yol = m.split("=", 1)
        out[ad] = hasta_bazinda(yol, a.gt, hastalar)
    return out
