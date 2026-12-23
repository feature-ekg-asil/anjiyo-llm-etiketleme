"""Raporları bir modelle etiketler ve sonuçları JSONL checkpoint'e yazar (kaldığı yerden devam eder).

Örnek:
    python src/etiketle.py --model gemini_flash_lite --girdi ornek_veri/ornek_raporlar.csv --cikti sonuclar/
    python src/etiketle.py --kuru --girdi ornek_veri/ornek_raporlar.csv      # API çağrısı yok: prompt + mesajları göster
Girdi tablosu (CSV/XLSX) sütunları: Hasta_No, Yaş, Cinsiyet, LMCA, LAD, CX, RCA, Öneri, Sonuç.
"""
from __future__ import annotations

import argparse
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import prompt_olustur as P  # noqa: E402
from modeller import MODELLER  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELLER))
    ap.add_argument("--girdi", required=True)
    ap.add_argument("--cikti", default="sonuclar")
    ap.add_argument("--ornekler", help="12 düşünce zincirli örnek JSON'u (depoda yok; erişimi olanlar için)")
    ap.add_argument("--sha256-kontrol", action="store_true", help="prompt'u test koşumundakiyle SHA-256 ile karşılaştır")
    ap.add_argument("--paralel", type=int, default=1)
    ap.add_argument("--kuru", action="store_true", help="API çağrısı yapmadan prompt ve kullanıcı mesajlarını yazdır")
    a = ap.parse_args()

    si = P.system_instruction_olustur(a.ornekler, a.sha256_kontrol)
    df = P.tablo_oku(a.girdi)
    if a.kuru:
        print(si, "\n" + "=" * 60)
        for _, row in df.iterrows():
            print(f"[Hasta_No {row['Hasta_No']}]\n{P.girdi_metni_olustur(row)}\n")
        return
    if not a.model:
        ap.error("--model gerekli (veya --kuru)")

    import httpx
    import ortak_llm as L
    import saglayicilar as S
    cfg = MODELLER[a.model]
    if cfg["saglayici"] == "gemini":
        S.gemini_ayarla(cfg.get("temperature", 0), cfg.get("thinking_level"))
    client = httpx.Client(timeout=120.0)

    def cagir(row):
        um = P.girdi_metni_olustur(row)
        if cfg["saglayici"] == "anthropic":
            r = S.cagir_anthropic(client, si, um, cfg["model"], cfg["max_out"], cfg.get("effort"))
        elif cfg["saglayici"] == "openrouter":
            r = S.cagir_openrouter(client, si, um, cfg["model"], cfg["max_out"], cfg["provider"])
        else:
            r = S.cagir_sdk(si, um, cfg["model"], cfg["max_out"])
        r["hasta_no"] = int(row["Hasta_No"])
        return r

    Path(a.cikti).mkdir(parents=True, exist_ok=True)
    yol = Path(a.cikti) / f"{a.model}_checkpoint.jsonl"
    yapilan = L.checkpoint_yukle(yol)
    satirlar = [row for _, row in df.iterrows() if int(row["Hasta_No"]) not in yapilan]
    print(f"{a.model}: {len(satirlar)}/{len(df)} kayıt yapılacak -> {yol}")
    with ThreadPoolExecutor(max_workers=a.paralel) as ex:
        for r in ex.map(cagir, satirlar):
            L.checkpoint_ekle(yol, r)
            print(f"  {r['hasta_no']}: {'OK' if r['parse_edilmis'] is not None else 'HATA ' + str(r['hata_tipi'])}")
    client.close()


if __name__ == "__main__":
    main()
