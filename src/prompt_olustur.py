"""System prompt ve kullanıcı mesajı oluşturma.

Prompt = yonerge_v5.txt (K1–K5 yerleştirilmiş) + COT talimatı [+ 12 düşünce zincirli örnek].
Örnekler gerçek hasta raporlarından oluştuğu için depoda YOKTUR; erişimi olan araştırmacı
`ornekler_json` yolunu verebilir. SHA-256 kontrolü isteğe bağlıdır.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

PROMPT_DIZINI = Path(__file__).resolve().parent.parent / "prompt"
GIRDI_SUTUNLARI = ["Yaş", "Cinsiyet", "LMCA", "LAD", "CX", "RCA", "Öneri", "Sonuç"]
N_ORNEK = 12
SHA_YONERGE = "679879e655d43199167355ff73141ef120d384e0a835a08f52b2c54458dbf27c"
SHA_TAM_PROMPT = "f4dd28b30e1d6410fa4f3078c65e412e71f3d1ec0efd4ee0634d4ffe7dd516df"


def _sha(metin: str) -> str:
    return hashlib.sha256(metin.encode("utf-8")).hexdigest()


def yonerge_metni(sha256_kontrol: bool = False) -> str:
    ana = (PROMPT_DIZINI / "yonerge_v5.txt").read_text(encoding="utf-8")
    kurallar = (PROMPT_DIZINI / "kurallar_K1_K5.txt").read_text(encoding="utf-8")
    metin = ana.replace("<<K1_K5_KURALLARI>>\n", kurallar)
    if sha256_kontrol and _sha(metin) != SHA_YONERGE:
        raise ValueError("Yönerge metni test koşumundaki v5 yönergesinden farklı (SHA-256 uyuşmuyor).")
    return metin


def system_instruction_olustur(ornekler_json: str | Path | None = None, sha256_kontrol: bool = False) -> str:
    metin = yonerge_metni(sha256_kontrol).rstrip("\n")
    metin += "\n\n" + (PROMPT_DIZINI / "cot_talimat.txt").read_text(encoding="utf-8")
    if ornekler_json:
        with open(ornekler_json, encoding="utf-8") as f:
            ornekler = json.load(f)[:N_ORNEK]
        blok = "\n\n".join(f"{o['girdi_metni']}\n{o['beklenen_cikti']}" for o in ornekler)
        metin += "\n\nÖRNEKLER:\n\n" + blok
        if sha256_kontrol and _sha(metin) != SHA_TAM_PROMPT:
            raise ValueError("Tam prompt test koşumundakinden farklı (SHA-256 uyuşmuyor).")
    return metin


def girdi_metni_olustur(row: pd.Series) -> str:
    """Kullanıcı mesajı: rapor alanları sabit sırayla, boş alanlar atlanır."""
    satirlar = []
    for sutun in GIRDI_SUTUNLARI:
        deger = row.get(sutun)
        if deger is None or (not isinstance(deger, str) and pd.isna(deger)):
            continue
        satirlar.append(f"{sutun}: {deger}")
    return "\n".join(satirlar)


def tablo_oku(yol) -> pd.DataFrame:
    yol = Path(yol)
    return pd.read_excel(yol) if yol.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(yol, encoding="utf-8")
