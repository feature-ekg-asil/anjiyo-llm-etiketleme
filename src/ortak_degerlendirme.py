"""
ortak_degerlendirme.py
========================
Tüm deney varyantlarının ortak kullandığı değerlendirme (scoring) katmanı.
ortak_llm.py'nin ürettiği checkpoint (JSONL) dosyasını ground_truth ile
karşılaştırır, Etiket-1/2/3 metriklerini, halüsinasyon sayaçlarını ve
maliyet/gecikme özetini hesaplar.

Normalizasyon fonksiyonları (turkish_upper, clean_whitespace,
normalize_etiket_value, reorder_vessels) veri_hazirla.py'den BİREBİR
AYNI şekilde kopyalanmıştır - iki dosya birbirinden bağımsız evrilirse
(biri değişip diğeri değişmezse) ground_truth üretimiyle değerlendirme
arasında sessiz bir tutarsızlık oluşur. Bu yüzden burada da aynı mantık
tutuluyor; veri_hazirla.py değişirse buraya da elle yansıtılmalı.

Kullanım:
    from ortak_degerlendirme import degerlendir
    degerlendir(
        tahminler_jsonl="sonuclar/varyant_a_checkpoint.jsonl",
        gercek_xlsx="gelistirme_gt.xlsx",
        girdi_xlsx="gelistirme_seti.xlsx",
        cikti_adi="sonuclar/varyant_a",
        model_adi="gemini-3.1-flash-lite",
    )
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)

# ---------------------------------------------------------------------------
# veri_hazirla.py'den BİREBİR kopyalanan normalizasyon fonksiyonları
# ---------------------------------------------------------------------------

VESSEL_ORDER = ["LMCA", "LAD", "CX", "RCA"]

# Yüzdesi verilmemiş "subtotal" hangi değer(ler)e karşılık gelebilir?
# yonerge v4: %95  ·  yonerge v5 (uzman onayı, K2): %99
# SADECE halüsinasyon kontrolü (b) bu kümeyi kullanır: "subtotal" kelimesinden
# TÜRETİLEN yüzde, ham metinde literal olarak geçmediği için "uydurma yüzde"
# sayılmamalıdır. TEK bir sayıya sabitlenmiyor - hem v4 hem v5 yönergesiyle
# koşulmuş varyantlar AYNI tabloda karşılaştırılabildiği için (bkz.
# v5_gpt_sonuc.md/denetim_raporu.md) ikisi de muaf tutuluyor. Puanlama/
# eşleşme mantığı bu kümeye BAĞLI DEĞİLDİR (doğruluk hesabı GT metniyle
# birebir karşılaştırma üzerinden yapılır). Yeni bir yönerge sürümü
# subtotal değerini tekrar değiştirirse buraya eklenir (eskiler
# ÇIKARILMAZ - geçmiş koşumlar hâlâ doğru değerlendirilmeli).
SUBTOTAL_MUAF_YUZDELER = {"95", "99"}

TR_UPPER_MAP = str.maketrans({"i": "İ", "ı": "I"})


def turkish_upper(s: str) -> str:
    return s.translate(TR_UPPER_MAP).upper()


def clean_whitespace(s: str) -> str:
    s = s.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def normalize_etiket_value(val):
    """Etiket sutunlari icin: trim + coklu bosluk + Turkce buyuk harf.
    Metin olmayan (sayisal/NaN) degerlere dokunmaz."""
    if not isinstance(val, str):
        return val
    return turkish_upper(clean_whitespace(val))


def reorder_vessels(val):
    """Etiket-2 icindeki damar adlarini LMCA, LAD, CX, RCA sirasina sokar.
    Yanlis yazilmis (tipo) damar adlarina dokunmaz, sadece bilinen
    damar kisaltmalarini yeniden siralar."""
    if not isinstance(val, str):
        return val
    found = set(re.findall(r"\b(?:LMCA|LAD|CX|RCA)\b", val))
    if not found:
        return val
    remainder = re.sub(r"\b(?:LMCA|LAD|CX|RCA)\b", "", val)
    remainder = re.sub(r"[,\s]+", " ", remainder).strip()
    ordered = [v for v in VESSEL_ORDER if v in found]
    result = ", ".join(ordered)
    if remainder:
        result = f"{result} {remainder}"
    return result


# ---------------------------------------------------------------------------
# damarlari_ayikla
# ---------------------------------------------------------------------------

def damarlari_ayikla(metin) -> set:
    """Etiket-2 metninden {LMCA, LAD, CX, RCA} alt kümesini çıkarır.
    'NORMAL' ise boş küme. 'LAH' yazım hatası LAD sayılır."""
    if metin is None:
        return set()
    if isinstance(metin, float) and pd.isna(metin):
        return set()
    s = str(metin).upper()
    if "NORMAL" in s:
        return set()
    s = re.sub(r"\bLAH\b", "LAD", s)
    return set(re.findall(r"\b(?:LMCA|LAD|CX|RCA)\b", s))


# ---------------------------------------------------------------------------
# Model fiyatlandırması (USD / 1M token) - TAHMİNİDİR, elle doldurulmalı.
# Bilinmeyen bir model_adi için maliyet hesaplanmaz (None döner), yanlış
# rakam UYDURULMAZ.
# ---------------------------------------------------------------------------

MODEL_FIYATLARI_USD_PER_1M = {
    # Kaynak: ai.google.dev/gemini-api/docs/pricing (yorumlandığı tarih: 2026-08-07).
    # "flash-lite" katmanının standart (>200K bağlam altı) fiyatı olarak okundu.
    # Google fiyatları değiştirebilir; kullanmadan önce güncelliğini teyit edin.
    "gemini-3.1-flash-lite": {"input": 0.25, "output": 1.50},
}


# ---------------------------------------------------------------------------
# Yardımcı: Etiket-1 tahminini güvenli şekilde sayıya çevir
# ---------------------------------------------------------------------------

def _etiket1_ayristir(deger):
    """(sayi_veya_ham_deger, gecerli_mi) döner. gecerli_mi: sayı {0,1,2}
    kümesinde mi (sadece 0/1/2 geçerli sayılır)."""
    if deger is None:
        return None, False
    if isinstance(deger, bool):
        return deger, False
    if isinstance(deger, int):
        sayi = deger
    elif isinstance(deger, float):
        if deger != int(deger):
            return deger, False
        sayi = int(deger)
    elif isinstance(deger, str):
        try:
            sayi = int(deger.strip())
        except ValueError:
            try:
                f = float(deger.strip())
                if f != int(f):
                    return deger, False
                sayi = int(f)
            except ValueError:
                return deger, False
    else:
        return deger, False
    return sayi, sayi in (0, 1, 2)


# ---------------------------------------------------------------------------
# Etiket-3 esnek eşleşme / sayısallık yardımcıları
# ---------------------------------------------------------------------------

def esnek_normalize_etiket3(s) -> str:
    """Büyük harfe çevir, 'KAH' kelimesini sil, tüm boşlukları sil,
    '%' işaretini sil. '%80 KAH', '%80', '80 kah' hepsi '80' olur."""
    if s is None:
        return ""
    if isinstance(s, float) and pd.isna(s):
        return ""
    s = str(s).upper()
    s = s.replace("KAH", "")
    s = re.sub(r"\s+", "", s)
    s = s.replace("%", "")
    return s


def _sayisal_mi(esnek_str: str) -> bool:
    return bool(re.fullmatch(r"\d+(\.\d+)?", esnek_str))


# ---------------------------------------------------------------------------
# Halüsinasyon kuralları
# ---------------------------------------------------------------------------

def _etiket2_disi_damar_var_mi(pred2_norm) -> bool:
    """Kural (a): Etiket-2'de LMCA/LAD/CX/RCA dışında damar adı var mı?"""
    if not isinstance(pred2_norm, str):
        return False
    s = pred2_norm.upper()
    if "NORMAL" in s:
        return False
    kalan = re.sub(r"\b(?:LMCA|LAD|CX|RCA|KAH)\b", "", s)
    kalan = re.sub(r"[,\s]", "", kalan)
    return bool(kalan)


def _etiket3_yuzde_halusinasyon_mu(pred3_norm, ham_metin: str) -> bool:
    """Kural (b): Etiket-3'teki yüzde, ham metinde hiç geçmiyor mu?
    total/CTO -> %100 ve subtotal -> SUBTOTAL_MUAF_YUZDELER (%95 VEYA %99)
    dönüşümleri muaftır (bu değerler ham metinden değil, yönergedeki
    kuraldan TÜRETİLİR)."""
    if not isinstance(pred3_norm, str):
        return False
    s = pred3_norm.upper()
    if "NORMAL" in s or "BELİRTİLMEMİŞ" in s:
        return False
    sayi_eslesme = re.search(r"(\d+)", s)
    if not sayi_eslesme:
        return False
    sayi = sayi_eslesme.group(1)
    if sayi == "100" and ("TOTAL" in ham_metin or "CTO" in ham_metin):
        return False
    if sayi in SUBTOTAL_MUAF_YUZDELER and "SUBTOTAL" in ham_metin:
        return False
    return sayi not in ham_metin


def _ham_metin_olustur(girdi_satiri: pd.Series) -> str:
    parcalar = []
    for kol in ["LMCA", "LAD", "CX", "RCA", "Öneri", "Sonuç"]:
        deger = girdi_satiri.get(kol) if girdi_satiri is not None else None
        if deger is None or (isinstance(deger, float) and pd.isna(deger)):
            continue
        parcalar.append(str(deger))
    return " ".join(parcalar).upper()


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _ikili_vektor(vessel_set: set) -> list:
    return [1 if v in vessel_set else 0 for v in VESSEL_ORDER]


# ---------------------------------------------------------------------------
# JSONL yükleme (ortak_llm.checkpoint formatı: her satırda 'hasta_no' + cagir() çıktısı)
# ---------------------------------------------------------------------------

def _guvenli_yazdir(metin: str) -> None:
    """Windows konsolunun kod sayfası (örn. cp1254) rapor içindeki bazı
    Unicode karakterleri (modelin ham çıktısından sızabilecek beklenmedik
    semboller dahil) basamayıp UnicodeEncodeError fırlatabilir. Bu durumda
    çıktıyı, konsolun anlayabileceği en yakın haliyle basar - rapor
    dosyaları zaten encoding="utf-8" ile tam ve bozulmadan yazılıyor,
    bu sadece ekran çıktısını korumak içindir."""
    try:
        print(metin)
    except UnicodeEncodeError:
        kodlama = sys.stdout.encoding or "ascii"
        print(metin.encode(kodlama, errors="replace").decode(kodlama))


def _tahminleri_yukle(tahminler_jsonl) -> dict:
    kayitlar = {}
    yol = Path(tahminler_jsonl)
    if not yol.exists():
        raise FileNotFoundError(f"Tahmin dosyası bulunamadı: {tahminler_jsonl}")
    with open(yol, "r", encoding="utf-8") as f:
        for satir in f:
            satir = satir.strip()
            if not satir:
                continue
            try:
                kayit = json.loads(satir)
            except json.JSONDecodeError:
                continue
            hn = kayit.get("hasta_no")
            if hn is not None:
                kayitlar[int(hn)] = kayit
    return kayitlar


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------

def degerlendir(tahminler_jsonl, gercek_xlsx, girdi_xlsx, cikti_adi, model_adi,
                 haric_hasta_no=None, basarisiz_politikasi="haric") -> dict:
    """Bir varyantın tahminlerini ground truth ile karşılaştırır, ekrana
    okunabilir tablo basar, {cikti_adi}_metrikler.json ve
    {cikti_adi}_rapor.txt dosyalarını yazar. Hesaplanan metrik sözlüğünü
    de döndürür (programatik kullanım için).

    girdi_xlsx ZORUNLUDUR: halüsinasyon kontrolü (b) hastanın ham
    raporunu gerektirir (Etiket-3'teki yüzde ham metinde geçiyor mu?).

    haric_hasta_no: değerlendirmeden tamamen çıkarılacak Hasta_No'lar
        (örn. few-shot örneği olarak kullanılan hastalar - karşılaştırılabilirlik
        için tüm varyantlarda aynı şekilde dışlanmalı).

    basarisiz_politikasi:
        "haric"     (varsayılan) - JSON'u hiç parse edilemeyen / API hatası
                     alan hastalar Etiket-1/2/3 metrik hesaplarından
                     TAMAMEN dışlanır (sadece n_gecerli_json / gecerli_json_orani
                     üzerinden görünür).
        "yanlis_say" - bu hastalar dışlanmaz; her üç etikette de otomatik
                     YANLIŞ sayılır (hiçbir eşleşme/Jaccard/F1 hesabında
                     "şans eseri doğru" çıkamazlar). Etiket-1 için ayrı bir
                     "BAŞARISIZ" sütunu ile karışıklık matrisinde görünür
                     hale gelirler. Her koşulda basarisiz_sayisi ayrıca
                     raporlanır.
    """
    if basarisiz_politikasi not in ("haric", "yanlis_say"):
        raise ValueError("basarisiz_politikasi 'haric' veya 'yanlis_say' olmalı")

    tahminler = _tahminleri_yukle(tahminler_jsonl)

    gt_tum = pd.read_excel(gercek_xlsx)
    girdi_df = pd.read_excel(girdi_xlsx).set_index("Hasta_No")

    gt = gt_tum[gt_tum["etiket_eksik"] == False].copy()  # noqa: E712
    if haric_hasta_no:
        haric_kume = {int(h) for h in haric_hasta_no}
        gt = gt[~gt["Hasta_No"].isin(haric_kume)].copy()
    gt["Etiket-2_norm"] = gt["Etiket-2"].apply(lambda v: reorder_vessels(normalize_etiket_value(v)))
    gt["Etiket-3_norm"] = gt["Etiket-3"].apply(normalize_etiket_value)

    # --- Her hasta için detay satırı oluştur ---
    detaylar = []
    for _, grow in gt.iterrows():
        hn = int(grow["Hasta_No"])
        kayit = tahminler.get(hn)
        girdi_satiri = girdi_df.loc[hn] if hn in girdi_df.index else None
        ham_metin = _ham_metin_olustur(girdi_satiri)

        gt1 = int(grow["Etiket-1"])
        gt2_norm = grow["Etiket-2_norm"]
        gt2_set = damarlari_ayikla(gt2_norm)
        gt3_norm = grow["Etiket-3_norm"]

        d = {
            "hasta_no": hn,
            "gt1": gt1, "gt2_norm": gt2_norm, "gt2_set": gt2_set, "gt3_norm": gt3_norm,
            "kayit_var": kayit is not None,
            "hata": None,
            "hata_tipi": None,
            "gecerli_json": False,
            "pred1": None, "pred1_gecerli": False,
            "pred2_raw": None, "pred2_norm": None, "pred2_set": set(),
            "pred3_raw": None, "pred3_norm": None,
            "input_token": None, "output_token": None,
            "duzeltme_input_token": 0, "duzeltme_output_token": 0,
            "duzeltme_turu": 0, "sure_sn": None,
        }

        if kayit is not None:
            d["hata"] = kayit.get("hata")
            d["hata_tipi"] = kayit.get("hata_tipi")
            d["input_token"] = kayit.get("input_token")
            d["output_token"] = kayit.get("output_token")
            d["duzeltme_input_token"] = kayit.get("duzeltme_input_token") or 0
            d["duzeltme_output_token"] = kayit.get("duzeltme_output_token") or 0
            d["duzeltme_turu"] = kayit.get("duzeltme_turu") or 0
            d["sure_sn"] = kayit.get("sure_sn")

            parsed = kayit.get("parse_edilmis")
            if parsed is not None and not d["hata"]:
                d["gecerli_json"] = True
                pred1_ham = parsed.get("etiket_1")
                pred2_ham = parsed.get("etiket_2")
                pred3_ham = parsed.get("etiket_3")

                pred1_sayi, pred1_gecerli = _etiket1_ayristir(pred1_ham)
                d["pred1"] = pred1_sayi
                d["pred1_gecerli"] = pred1_gecerli

                d["pred2_raw"] = pred2_ham
                d["pred2_norm"] = (reorder_vessels(normalize_etiket_value(pred2_ham))
                                    if isinstance(pred2_ham, str) else pred2_ham)
                d["pred2_set"] = damarlari_ayikla(d["pred2_norm"])

                d["pred3_raw"] = pred3_ham
                d["pred3_norm"] = (normalize_etiket_value(pred3_ham)
                                    if isinstance(pred3_ham, str) else pred3_ham)

        d["ham_metin"] = ham_metin
        detaylar.append(d)

    n_toplam_hasta = len(detaylar)
    n_kayit_var = sum(1 for d in detaylar if d["kayit_var"])
    n_gecerli_json = sum(1 for d in detaylar if d["gecerli_json"])
    gecerli_json_orani = (n_gecerli_json / n_kayit_var) if n_kayit_var else None
    # "başarısız" = geçerli JSON alınamayan hastalar (nedeni fark etmeksizin).
    # Politikadan bağımsız olarak her zaman ayrıca raporlanır.
    n_basarisiz = n_toplam_hasta - n_gecerli_json

    # --- Başarısızlık nedenine göre kırılım ---
    # "rate_limit" ve "api_hatasi": model hiç cevap ÜRETEMEDİ (ana istek/
    # düzeltme isteği API seviyesinde başarısız oldu) - modelin format
    # performansıyla ilgisi yok. "json_parse": model cevap üretti ama
    # MAX_KENDINI_DUZELTME_TURU turu sonrası hâlâ geçerli JSON değildi -
    # bu GERÇEK bir format hatası. hata_tipi alanı olmayan eski kayıtlar
    # (bu alan eklenmeden önce üretilmiş checkpoint'ler) "diger_api_hatasi"
    # altında toplanır - belirsizlik payı olduğu için ayrı sayılmazlar.
    basarisiz_detaylar = [d for d in detaylar if not d["gecerli_json"]]
    n_basarisiz_rate_limit = sum(1 for d in basarisiz_detaylar if d["hata_tipi"] == "rate_limit")
    n_basarisiz_json_parse = sum(1 for d in basarisiz_detaylar if d["hata_tipi"] == "json_parse")
    n_basarisiz_api_hatasi = n_basarisiz - n_basarisiz_rate_limit - n_basarisiz_json_parse

    # "Geçerli JSON oranı" iki farklı payda ile raporlanır - tek bir sayı
    # (eski davranış: n_gecerli_json / n_toplam) rate-limit kaynaklı
    # kayıpları modelin format hatasıymış gibi gösteriyordu:
    #   - cevap_alinanlar: sadece modelin GERÇEKTEN cevap ürettiği hastalar
    #     içinde (rate_limit + api_hatasi hariç) - modelin gerçek format
    #     performansı budur.
    #   - tum_hastalar: 100 hastanın tamamı içinde (altyapı kayıplarını da
    #     içeren, uçtan uca başarı oranı).
    n_cevap_alinabilen = n_toplam_hasta - n_basarisiz_rate_limit - n_basarisiz_api_hatasi
    gecerli_json_orani_cevap_alinanlar = (
        n_gecerli_json / n_cevap_alinabilen if n_cevap_alinabilen else None
    )
    gecerli_json_orani_tum = (n_gecerli_json / n_toplam_hasta) if n_toplam_hasta else None

    SENTINEL_BASARISIZ = -1  # sklearn hesaplarında kullanılan sayısal "başarısız" damgası

    # =======================================================================
    # ETİKET-1 METRİKLERİ
    # =======================================================================
    if basarisiz_politikasi == "yanlis_say":
        e1_set = detaylar
    else:
        e1_set = [d for d in detaylar if d["gecerli_json"] and d["pred1_gecerli"]]

    def _e1_pred_sayisal(d):
        """yanlis_say: geçersiz/başarısız -> SENTINEL (hiçbir sınıfla asla eşleşmez)."""
        if d["gecerli_json"] and d["pred1_gecerli"]:
            return d["pred1"]
        return SENTINEL_BASARISIZ

    if basarisiz_politikasi == "yanlis_say":
        y_true_1 = [d["gt1"] for d in e1_set]
        y_pred_1 = [_e1_pred_sayisal(d) for d in e1_set]
    else:
        y_true_1 = [d["gt1"] for d in e1_set]
        y_pred_1 = [d["pred1"] for d in e1_set]

    if y_true_1:
        etiket1_dogruluk = accuracy_score(y_true_1, y_pred_1)
        etiket1_makro_f1 = f1_score(y_true_1, y_pred_1, labels=[0, 1, 2], average="macro", zero_division=0)
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true_1, y_pred_1, labels=[0, 1, 2], zero_division=0
        )
        etiket1_sinif_bazli = {
            str(sinif): {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "destek_n": int(support[i]),
            }
            for i, sinif in enumerate([0, 1, 2])
        }
        # Karışıklık matrisi ayrıca (elle) 3 gerçek sınıf x (3 tahmin sınıfı
        # [+ "BAŞARISIZ" sütunu, yanlis_say politikasında]) şeklinde kurulur.
        # sklearn'in confusion_matrix'i satır/sütun etiketlerini simetrik
        # tuttuğu için (gerçek hiçbir zaman "BAŞARISIZ" olamayacağından)
        # tamamen boş bir satır üretirdi; bu yüzden elle inşa ediliyor.
        sutun_etiketleri = [0, 1, 2] + (["BAŞARISIZ"] if basarisiz_politikasi == "yanlis_say" else [])
        matris = [[0] * len(sutun_etiketleri) for _ in range(3)]
        for gercek_v, tahmin_v in zip(y_true_1, y_pred_1):
            satir_idx = gercek_v  # gercek her zaman 0/1/2
            sutun_idx = 3 if tahmin_v == SENTINEL_BASARISIZ else tahmin_v
            matris[satir_idx][sutun_idx] += 1
        etiket1_karisiklik_matrisi = matris
        etiket1_karisiklik_matrisi_sira = sutun_etiketleri
        sinif2_recall = etiket1_sinif_bazli["2"]["recall"]
    else:
        etiket1_dogruluk = etiket1_makro_f1 = None
        etiket1_sinif_bazli = {}
        etiket1_karisiklik_matrisi = None
        etiket1_karisiklik_matrisi_sira = [0, 1, 2]
        sinif2_recall = None

    n_etiket1_gecersiz_deger = sum(
        1 for d in detaylar if d["gecerli_json"] and d["pred1"] is not None and not d["pred1_gecerli"]
    )

    # --- %50 eşiği özel teşhis sayacı ---
    # gt3_norm normalde str'dir (Etiket-3 metni); nadir bir veri hatasıyla
    # salt sayısal (örn. 1) gelebileceğinden str() ile güvenceye alınıyor.
    esik_hastalari = [d for d in detaylar if "%50" in str(d["gt3_norm"])]
    n_esik_toplam = len(esik_hastalari)
    n_esik_hatasi = sum(
        1 for d in esik_hastalari
        if not (d["gecerli_json"] and d["pred1_gecerli"] and d["pred1"] == d["gt1"])
    )

    # =======================================================================
    # ETİKET-2 METRİKLERİ
    # =======================================================================
    if basarisiz_politikasi == "yanlis_say":
        e2_set = detaylar
    else:
        e2_set = [d for d in detaylar if d["gecerli_json"]]

    def _e2_tam_eslesme(d):
        # Başarısız bir tahmin ASLA tam eşleşme sayılmaz - gerçek NORMAL
        # (boş küme) olsa bile, boş pred2_set ile "şans eseri" eşleşmesin.
        return d["gecerli_json"] and d["pred2_norm"] == d["gt2_norm"]

    def _e2_jaccard(d):
        # Aynı gerekçeyle: başarısız -> Jaccard=0.0 (gerçek boş küme olsa da).
        if not d["gecerli_json"]:
            return 0.0
        return _jaccard(d["gt2_set"], d["pred2_set"])

    if e2_set:
        n_etiket2_tam = sum(1 for d in e2_set if _e2_tam_eslesme(d))
        etiket2_tam_eslesme_orani = n_etiket2_tam / len(e2_set)

        # Damar bazlı F1: başarısız tahminler "hiçbir damar tahmin edilmedi"
        # (boş küme) olarak ele alınır - bu, çok nadir bir durumda (gerçek
        # NORMAL + başarısız) F1'e teknik olarak "doğru" katkı verebilir,
        # ama tam eşleşme ve Jaccard yukarıda AYRICA 0/False'a sabitlendiği
        # için hiçbir başlık metriği başarısızlıktan ödül almaz.
        y_true_vec = np.array([_ikili_vektor(d["gt2_set"]) for d in e2_set])
        y_pred_vec = np.array([_ikili_vektor(d["pred2_set"]) for d in e2_set])
        etiket2_mikro_f1 = f1_score(y_true_vec, y_pred_vec, average="micro", zero_division=0)
        etiket2_makro_f1 = f1_score(y_true_vec, y_pred_vec, average="macro", zero_division=0)

        jaccard_degerleri = [_e2_jaccard(d) for d in e2_set]
        etiket2_ort_jaccard = float(np.mean(jaccard_degerleri))
    else:
        etiket2_tam_eslesme_orani = etiket2_mikro_f1 = etiket2_makro_f1 = etiket2_ort_jaccard = None

    # =======================================================================
    # ETİKET-3 METRİKLERİ
    # =======================================================================
    if basarisiz_politikasi == "yanlis_say":
        e3_set = detaylar
    else:
        e3_set = [d for d in detaylar if d["gecerli_json"]]

    mae_listesi = []
    n_gt3_kategorik = 0
    n_etiket3_tam = 0
    n_etiket3_esnek = 0
    for d in e3_set:
        gt3_esnek = esnek_normalize_etiket3(d["gt3_norm"])
        pred3_esnek = esnek_normalize_etiket3(d["pred3_norm"]) if d["gecerli_json"] else ""
        d["gt3_esnek"] = gt3_esnek
        d["pred3_esnek"] = pred3_esnek

        # Başarısız bir tahmin ASLA tam/esnek eşleşme sayılmaz.
        if d["gecerli_json"] and d["pred3_norm"] == d["gt3_norm"]:
            n_etiket3_tam += 1
        if d["gecerli_json"] and gt3_esnek == pred3_esnek:
            n_etiket3_esnek += 1

        gt3_sayisal = _sayisal_mi(gt3_esnek)
        if d["gecerli_json"]:
            pred3_sayisal = _sayisal_mi(pred3_esnek)
            if gt3_sayisal and pred3_sayisal:
                mae_listesi.append(abs(float(gt3_esnek) - float(pred3_esnek)))
        if not gt3_sayisal:
            n_gt3_kategorik += 1

    if e3_set:
        etiket3_tam_eslesme_orani = n_etiket3_tam / len(e3_set)
        etiket3_esnek_eslesme_orani = n_etiket3_esnek / len(e3_set)
    else:
        etiket3_tam_eslesme_orani = etiket3_esnek_eslesme_orani = None
    etiket3_ort_mutlak_hata = float(np.mean(mae_listesi)) if mae_listesi else None

    # =======================================================================
    # HALÜSİNASYON KONTROLLERİ
    # (politikadan bağımsız: bir tahmin yoksa halüsinasyon da tanımsızdır,
    # bu yüzden burada her zaman sadece geçerli JSON'lu kayıtlar kullanılır)
    # =======================================================================
    e_gecerli_json = [d for d in detaylar if d["gecerli_json"]]
    n_halusinasyon_a = sum(1 for d in e_gecerli_json if _etiket2_disi_damar_var_mi(d["pred2_norm"]))
    n_halusinasyon_b = sum(
        1 for d in e_gecerli_json if _etiket3_yuzde_halusinasyon_mu(d["pred3_norm"], d["ham_metin"])
    )
    n_halusinasyon_c = n_etiket1_gecersiz_deger

    # =======================================================================
    # EK ÖLÇÜTLER: token / maliyet / gecikme
    # =======================================================================
    toplam_input_token = sum(d["input_token"] or 0 for d in detaylar if d["kayit_var"])
    toplam_output_token = sum(d["output_token"] or 0 for d in detaylar if d["kayit_var"])
    toplam_duzeltme_input_token = sum(d["duzeltme_input_token"] for d in detaylar if d["kayit_var"])
    toplam_duzeltme_output_token = sum(d["duzeltme_output_token"] for d in detaylar if d["kayit_var"])
    toplam_duzeltme_turu = sum(d["duzeltme_turu"] for d in detaylar if d["kayit_var"])

    sure_listesi = [d["sure_sn"] for d in detaylar if d["sure_sn"] is not None]
    ortalama_gecikme_sn = float(np.mean(sure_listesi)) if sure_listesi else None

    fiyat = MODEL_FIYATLARI_USD_PER_1M.get(model_adi)
    if fiyat:
        toplam_maliyet_usd = (
            (toplam_input_token + toplam_duzeltme_input_token) / 1_000_000 * fiyat["input"]
            + (toplam_output_token + toplam_duzeltme_output_token) / 1_000_000 * fiyat["output"]
        )
    else:
        toplam_maliyet_usd = None

    # =======================================================================
    # HATA ANALİZİ
    # =======================================================================
    yanlis_tahminler = []
    hata_desenleri = []

    for d in e1_set:
        if not (d["gecerli_json"] and d["pred1_gecerli"]):
            if basarisiz_politikasi == "yanlis_say":
                yanlis_tahminler.append({
                    "hasta_no": d["hasta_no"], "etiket": "Etiket-1",
                    "gercek": d["gt1"], "tahmin": "BAŞARISIZ",
                })
                hata_desenleri.append(f"Etiket-1: gerçek={d['gt1']} -> tahmin=BAŞARISIZ")
            continue
        if d["pred1"] != d["gt1"]:
            yanlis_tahminler.append({
                "hasta_no": d["hasta_no"], "etiket": "Etiket-1",
                "gercek": d["gt1"], "tahmin": d["pred1"],
            })
            hata_desenleri.append(f"Etiket-1: gerçek={d['gt1']} -> tahmin={d['pred1']}")

    for d in e2_set:
        if not d["gecerli_json"]:
            if basarisiz_politikasi == "yanlis_say":
                yanlis_tahminler.append({
                    "hasta_no": d["hasta_no"], "etiket": "Etiket-2",
                    "gercek": d["gt2_norm"], "tahmin": "BAŞARISIZ",
                })
                hata_desenleri.append("Etiket-2: BAŞARISIZ (tahmin üretilemedi)")
            continue
        if d["pred2_norm"] != d["gt2_norm"]:
            yanlis_tahminler.append({
                "hasta_no": d["hasta_no"], "etiket": "Etiket-2",
                "gercek": d["gt2_norm"], "tahmin": d["pred2_norm"],
            })
            n_gt, n_pred = len(d["gt2_set"]), len(d["pred2_set"])
            hata_desenleri.append(f"Etiket-2: gerçek {n_gt} damar -> tahmin {n_pred} damar")

    def _e3_tur(esnek_str):
        if esnek_str == "NORMAL":
            return "NORMAL"
        if esnek_str == "BELİRTİLMEMİŞ":
            return "BELİRTİLMEMİŞ"
        if _sayisal_mi(esnek_str):
            return "SAYISAL"
        return "DİĞER"

    for d in e3_set:
        if not d["gecerli_json"]:
            if basarisiz_politikasi == "yanlis_say":
                yanlis_tahminler.append({
                    "hasta_no": d["hasta_no"], "etiket": "Etiket-3",
                    "gercek": d["gt3_norm"], "tahmin": "BAŞARISIZ",
                })
                hata_desenleri.append("Etiket-3: BAŞARISIZ (tahmin üretilemedi)")
            continue
        if d["pred3_norm"] != d["gt3_norm"]:
            yanlis_tahminler.append({
                "hasta_no": d["hasta_no"], "etiket": "Etiket-3",
                "gercek": d["gt3_norm"], "tahmin": d["pred3_norm"],
            })
            gt_tur = _e3_tur(d["gt3_esnek"])
            pred_tur = _e3_tur(d["pred3_esnek"])
            if gt_tur == pred_tur == "SAYISAL":
                hata_desenleri.append("Etiket-3: ikisi de sayısal, değer farklı")
            else:
                hata_desenleri.append(f"Etiket-3: gerçek {gt_tur} -> tahmin {pred_tur}")

    en_sik_5_desen = Counter(hata_desenleri).most_common(5)

    # =======================================================================
    # ÇIKTI: metrikler sözlüğü
    # =======================================================================
    metrikler = {
        "model_adi": model_adi,
        "zaman_damgasi": datetime.now(timezone.utc).isoformat(),
        "n_hasta": n_toplam_hasta,
        "n_kayit_var": n_kayit_var,
        "n_gecerli_json": n_gecerli_json,
        "n_cevap_alinabilen": n_cevap_alinabilen,
        "gecerli_json_orani": gecerli_json_orani,
        "gecerli_json_orani_cevap_alinanlar": gecerli_json_orani_cevap_alinanlar,
        "gecerli_json_orani_tum": gecerli_json_orani_tum,
        "basarisiz_sayisi": n_basarisiz,
        "basarisiz_detay": {
            "rate_limit": n_basarisiz_rate_limit,
            "json_parse": n_basarisiz_json_parse,
            "diger_api_hatasi": n_basarisiz_api_hatasi,
        },
        "basarisiz_politikasi": basarisiz_politikasi,

        "etiket1": {
            "dogruluk": etiket1_dogruluk,
            "makro_f1": etiket1_makro_f1,
            "sinif_bazli": etiket1_sinif_bazli,
            "karisiklik_matrisi": etiket1_karisiklik_matrisi,
            "karisiklik_matrisi_sira": etiket1_karisiklik_matrisi_sira,
            "sinif2_recall": sinif2_recall,
            "n_gecersiz_deger": n_etiket1_gecersiz_deger,
            "esik_hatasi": {
                "aciklama": "Gerçek Etiket-3'ünde tam '%50' geçen hastalarda Etiket-1 uyuşmazlığı",
                "n_toplam": n_esik_toplam,
                "n_hata": n_esik_hatasi,
                "hata_orani": (n_esik_hatasi / n_esik_toplam) if n_esik_toplam else None,
            },
        },

        "etiket2": {
            "tam_eslesme_orani": etiket2_tam_eslesme_orani,
            "damar_mikro_f1": etiket2_mikro_f1,
            "damar_makro_f1": etiket2_makro_f1,
            "ortalama_jaccard": etiket2_ort_jaccard,
        },

        "etiket3": {
            "tam_eslesme_orani": etiket3_tam_eslesme_orani,
            "esnek_eslesme_orani": etiket3_esnek_eslesme_orani,
            "ortalama_mutlak_hata": etiket3_ort_mutlak_hata,
            "n_kategorik_gercek": n_gt3_kategorik,
        },

        "halusinasyon": {
            "a_gecersiz_damar_adi": n_halusinasyon_a,
            "b_uydurma_yuzde": n_halusinasyon_b,
            "c_gecersiz_etiket1_degeri": n_halusinasyon_c,
        },

        "token_ve_maliyet": {
            "ana_istek_input_token": toplam_input_token,
            "ana_istek_output_token": toplam_output_token,
            "duzeltme_input_token": toplam_duzeltme_input_token,
            "duzeltme_output_token": toplam_duzeltme_output_token,
            "toplam_duzeltme_turu": toplam_duzeltme_turu,
            "ortalama_gecikme_sn": ortalama_gecikme_sn,
            "toplam_tahmini_maliyet_usd": toplam_maliyet_usd,
        },

        "en_sik_5_hata_deseni": [{"desen": d, "adet": n} for d, n in en_sik_5_desen],
    }

    # =======================================================================
    # EKRANA TABLO + dosyalara yazma
    # =======================================================================
    rapor_metni = _rapor_olustur(metrikler, yanlis_tahminler, en_sik_5_desen, tahminler_jsonl, gercek_xlsx)
    _guvenli_yazdir(rapor_metni)

    cikti_yolu = Path(cikti_adi)
    cikti_yolu.parent.mkdir(parents=True, exist_ok=True)

    metrikler_dosya = f"{cikti_adi}_metrikler.json"
    rapor_dosya = f"{cikti_adi}_rapor.txt"

    with open(metrikler_dosya, "w", encoding="utf-8") as f:
        json.dump(metrikler, f, ensure_ascii=False, indent=2, default=str)
    with open(rapor_dosya, "w", encoding="utf-8") as f:
        f.write(rapor_metni)

    _guvenli_yazdir(f"\n[OK] {metrikler_dosya} yazıldı.")
    _guvenli_yazdir(f"[OK] {rapor_dosya} yazıldı.")

    return metrikler


# ---------------------------------------------------------------------------
# Rapor metni oluşturma
# ---------------------------------------------------------------------------

def _oran_fmt(deger):
    return f"%{100 * deger:.1f}" if deger is not None else "N/A"


def _sayi_fmt(deger, ondalik=3):
    return f"{deger:.{ondalik}f}" if deger is not None else "N/A"


def _rapor_olustur(m, yanlis_tahminler, en_sik_5_desen, tahminler_jsonl, gercek_xlsx) -> str:
    satirlar = []
    satirlar.append("=" * 78)
    satirlar.append("DEĞERLENDİRME RAPORU")
    satirlar.append("=" * 78)
    satirlar.append(f"Model: {m['model_adi']}")
    satirlar.append(f"Zaman: {m['zaman_damgasi']}")
    satirlar.append(f"Tahmin dosyası: {tahminler_jsonl}")
    satirlar.append(f"Ground truth: {gercek_xlsx}")
    satirlar.append(f"Hasta sayısı (değerlendirme kapsamı): {m['n_hasta']}")
    satirlar.append(f"Checkpoint'te kayıt bulunan: {m['n_kayit_var']}")
    satirlar.append(
        f"Geçerli JSON: {m['n_gecerli_json']}/{m['n_cevap_alinabilen']} "
        f"({_oran_fmt(m['gecerli_json_orani_cevap_alinanlar'])}) — cevap alınabilenler içinde "
        "(modelin gerçek format performansı)"
    )
    satirlar.append(
        f"             {m['n_gecerli_json']}/{m['n_hasta']} "
        f"({_oran_fmt(m['gecerli_json_orani_tum'])}) — tüm hastalar içinde (altyapı kayıpları dahil)"
    )
    satirlar.append(f"Başarısız: {m['basarisiz_sayisi']}")
    bd = m["basarisiz_detay"]
    satirlar.append(f"  - Rate limit (cevap alınamadı)      : {bd['rate_limit']}")
    satirlar.append(f"  - JSON parse hatası (3 tur sonrası)  : {bd['json_parse']}")
    satirlar.append(f"  - Diğer API hatası                   : {bd['diger_api_hatasi']}")
    satirlar.append(f"Başarısızlık politikası: {m['basarisiz_politikasi']!r} "
                     + ("(metriklerden dışlanır)" if m['basarisiz_politikasi'] == "haric"
                        else "(otomatik YANLIŞ sayılır, dışlanmaz)"))

    satirlar.append("\n" + "-" * 78)
    satirlar.append("ETİKET-1")
    satirlar.append("-" * 78)
    e1 = m["etiket1"]
    satirlar.append(f"Doğruluk   : {_oran_fmt(e1['dogruluk'])}")
    satirlar.append(f"Makro-F1   : {_sayi_fmt(e1['makro_f1'])}")
    satirlar.append(f"Geçersiz Etiket-1 değeri (0/1/2 dışı): {e1['n_gecersiz_deger']}")
    satirlar.append("\nSınıf bazlı precision / recall / F1:")
    for sinif in ["0", "1", "2"]:
        sb = e1["sinif_bazli"].get(sinif)
        if sb:
            satirlar.append(
                f"  Sınıf {sinif} (n={sb['destek_n']:>3}): "
                f"precision={sb['precision']:.3f}  recall={sb['recall']:.3f}  f1={sb['f1']:.3f}"
            )
    if e1["sinif2_recall"] is not None:
        satirlar.append(
            f"\n  *** SINIF 2 RECALL: {_oran_fmt(e1['sinif2_recall'])} *** "
            "(ciddi hastalığı kaçırmamak klinik olarak en kritik ölçüt)"
        )
    if e1["karisiklik_matrisi"] is not None:
        sira = e1["karisiklik_matrisi_sira"]
        satirlar.append(f"\nKarışıklık matrisi (satır=gerçek [0/1/2], sütun=tahmin {sira}):")
        for i, satir in enumerate(e1["karisiklik_matrisi"]):
            satirlar.append(f"  gerçek={i}: {satir}")

    esik = e1["esik_hatasi"]
    satirlar.append(f"\n%50 eşiği özel teşhis: {esik['n_hata']}/{esik['n_toplam']} hatalı "
                     f"({_oran_fmt(esik['hata_orani'])}) - Gerçek Etiket-3'ünde tam '%50' geçen "
                     f"hastalarda Etiket-1 uyuşmazlığı.")

    satirlar.append("\n" + "-" * 78)
    satirlar.append("ETİKET-2")
    satirlar.append("-" * 78)
    e2 = m["etiket2"]
    satirlar.append(f"Tam eşleşme oranı : {_oran_fmt(e2['tam_eslesme_orani'])}")
    satirlar.append(f"Damar mikro-F1    : {_sayi_fmt(e2['damar_mikro_f1'])}")
    satirlar.append(f"Damar makro-F1    : {_sayi_fmt(e2['damar_makro_f1'])}")
    satirlar.append(f"Ortalama Jaccard  : {_sayi_fmt(e2['ortalama_jaccard'])}")

    satirlar.append("\n" + "-" * 78)
    satirlar.append("ETİKET-3")
    satirlar.append("-" * 78)
    e3 = m["etiket3"]
    satirlar.append(f"Tam eşleşme oranı  : {_oran_fmt(e3['tam_eslesme_orani'])}")
    satirlar.append(f"Esnek eşleşme oranı: {_oran_fmt(e3['esnek_eslesme_orani'])}")
    satirlar.append(f"Ortalama mutlak hata (sayısal, %-puan): {_sayi_fmt(e3['ortalama_mutlak_hata'], 2)}")
    satirlar.append(f"(Gerçek NORMAL/BELİRTİLMEMİŞ olduğu için hata hesabına girmeyen: {e3['n_kategorik_gercek']})")

    satirlar.append("\n" + "-" * 78)
    satirlar.append("HALÜSİNASYON KONTROLLERİ")
    satirlar.append("-" * 78)
    h = m["halusinasyon"]
    satirlar.append(f"(a) Etiket-2'de geçersiz damar adı        : {h['a_gecersiz_damar_adi']}")
    satirlar.append(f"(b) Etiket-3'te ham metinde geçmeyen yüzde : {h['b_uydurma_yuzde']}")
    satirlar.append(f"(c) Etiket-1 değeri 0/1/2 dışı             : {h['c_gecersiz_etiket1_degeri']}")

    satirlar.append("\n" + "-" * 78)
    satirlar.append("TOKEN / MALİYET / GECİKME")
    satirlar.append("-" * 78)
    t = m["token_ve_maliyet"]
    satirlar.append(f"Ana istek input token   : {t['ana_istek_input_token']:,}")
    satirlar.append(f"Ana istek output token  : {t['ana_istek_output_token']:,}")
    satirlar.append(f"Düzeltme input token    : {t['duzeltme_input_token']:,}  (ana istekten AYRI tutulur)")
    satirlar.append(f"Düzeltme output token   : {t['duzeltme_output_token']:,}  (ana istekten AYRI tutulur)")
    satirlar.append(f"Toplam düzeltme turu    : {t['toplam_duzeltme_turu']}")
    satirlar.append(f"Ortalama gecikme (sn)   : {_sayi_fmt(t['ortalama_gecikme_sn'], 2)}")
    if t["toplam_tahmini_maliyet_usd"] is not None:
        satirlar.append(f"Toplam tahmini maliyet  : ${t['toplam_tahmini_maliyet_usd']:.4f}")
    else:
        satirlar.append(
            f"Toplam tahmini maliyet  : N/A (MODEL_FIYATLARI_USD_PER_1M içinde "
            f"'{m['model_adi']}' için fiyat tanımlı değil)"
        )

    satirlar.append("\n" + "=" * 78)
    satirlar.append("HATA ANALİZİ")
    satirlar.append("=" * 78)
    satirlar.append(f"\nToplam yanlış tahmin sayısı (3 etiket toplamı): {len(yanlis_tahminler)}")

    satirlar.append("\n--- En sık görülen 5 hata deseni ---")
    if en_sik_5_desen:
        for desen, adet in en_sik_5_desen:
            satirlar.append(f"  [{adet}x] {desen}")
    else:
        satirlar.append("  (hata yok)")

    satirlar.append("\n--- Yanlış tahminler listesi (Hasta_No | Etiket | Gerçek | Tahmin) ---")
    if yanlis_tahminler:
        for y in yanlis_tahminler:
            satirlar.append(
                f"  {y['hasta_no']:>6} | {y['etiket']:<10} | gerçek={y['gercek']!r:<28} | tahmin={y['tahmin']!r}"
            )
    else:
        satirlar.append("  (yanlış tahmin yok)")

    return "\n".join(satirlar)
