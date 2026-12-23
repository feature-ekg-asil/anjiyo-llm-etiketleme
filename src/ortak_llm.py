"""
ortak_llm.py
=============
Tüm deney varyantlarının ortak kullandığı LLM çağrı katmanı. Amaç: her
varyant scripti kendi API çağrı / retry / kendini-düzeltme / checkpoint
mantığını tekrar yazmasın; hepsi buradaki fonksiyonları kullansın.

Kullanım (bir varyant scripti içinde):

    from ortak_llm import cagir, checkpoint_yukle, checkpoint_ekle, kosum_baslat

    checkpoint_dosya, mevcut_kayitlar = kosum_baslat("varyant_a", "sonuclar/")
    for hasta_no, satir in hastalar:
        if hasta_no in mevcut_kayitlar:
            continue
        sonuc = cagir(system_instruction, user_message, "gemini-3.1-flash-lite")
        sonuc["hasta_no"] = hasta_no
        checkpoint_ekle(checkpoint_dosya, sonuc)

ÖNEMLİ - token muhasebesi
--------------------------
cagir()'in döndürdüğü sözlükte ANA istekte harcanan token'lar
(input_token, output_token) ile KENDİNİ DÜZELTME turlarında harcanan
token'lar (duzeltme_input_token, duzeltme_output_token) AYRI tutulur.
Bunları toplayıp karıştırmak, varyantlar arası maliyet karşılaştırmasını
bozar (bir varyant sık düzeltme gerektiriyorsa görünürde "ucuz" çıkabilir).
ortak_degerlendirme.py da bu ayrımı korur.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from google import genai
from google.genai import types
from tenacity import retry, stop_after_attempt, wait_exponential

# API anahtarları YALNIZCA ortam değişkenlerinden okunur (GEMINI_API_KEY, OPENAI_API_KEY,
# ANTHROPIC_API_KEY, opsiyonel ANTHROPIC_WORKSPACE_ID). Bkz. ../.env.example

# Gemini ücretsiz katman gemini-3.1-flash-lite için dakikada 15 istek sınırı
# var; 4.5 saniye bekleme dakikada ~13 isteğe denk gelir, güvenli bir pay
# bırakır (2026-08-11: 1 sn ile koşulan ilk denemede 100 hastanın 23'ü bu
# yüzden 429 RESOURCE_EXHAUSTED aldı).
ISTEKLER_ARASI_BEKLEME_SN = 4.5
MAX_KENDINI_DUZELTME_TURU = 3
RATE_LIMIT_BEKLEME_SN = 60

# cagir() içindeki 60 sn'lik bekleme + 3 deneme DAKİKALIK kotayı hedef alır.
# Bir varyant içinde ardışık bu kadar hasta yine de rate_limit ile
# sonuçlanırsa (yani her biri kendi 60 sn x 3 denemesini tüketip yine de
# başarısız olursa), bu artık dakikalık değil GÜNLÜK kota tükenmesi
# ihtimalini gösterir - script'in kalan hastalarda boşuna istek atmaması
# için burada durdurulması gerekir (bkz. ArdisikRateLimitTakipcisi).
GUNLUK_KOTA_ARDISIK_ESIK = 5

_client = None
_openai_client = None
_anthropic_client = None
_toplam_istek_sayaci = 0  # HER API çağrısında artar (tenacity/SDK içi yeniden denemeler HARİÇ - sadece bizim attığımız çağrılar)


# ---------------------------------------------------------------------------
# Sağlayıcı seçimi (model adının önekinden)
# ---------------------------------------------------------------------------

def _saglayici_belirle(model_adi: str) -> str:
    m = (model_adi or "").lower()
    if m.startswith("gemini"):
        return "gemini"
    if m.startswith(("gpt", "o1", "o3", "o4", "chatgpt")):
        return "openai"
    if m.startswith("claude"):
        return "anthropic"
    raise ValueError(f"Model adından sağlayıcı belirlenemedi: {model_adi!r}")


def _bekleme_sn(model_adi: str) -> float:
    """Gemini ücretsiz katman için istekler arası bekleme KORUNUR
    (ISTEKLER_ARASI_BEKLEME_SN). Ücretli sağlayıcılarda (OpenAI/Anthropic)
    bekleme YOKTUR - paralel istek + SDK backoff kullanılır."""
    try:
        return ISTEKLER_ARASI_BEKLEME_SN if _saglayici_belirle(model_adi) == "gemini" else 0.0
    except ValueError:
        return 0.0


# ---------------------------------------------------------------------------
# Gemini istemcisi
# ---------------------------------------------------------------------------

def _client_al():
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY ortam değişkeni tanımlı değil."
            )
        _client = genai.Client(api_key=api_key)
    return _client


# ---------------------------------------------------------------------------
# OpenAI istemcisi
# ---------------------------------------------------------------------------

def _http_client_olustur():
    """Bu ortamda openai/anthropic SDK'larının varsayılan taşıması olan
    httpx2 (2.12.0) 'RecursionError: maximum recursion depth exceeded' ile
    çöküyor; klasik httpx (0.28.1) sorunsuz çalışıyor. Bu yüzden SDK'lara
    elle bir httpx.Client veriyoruz (5 paralel iş parçacığı için yeterli
    bağlantı havuzuyla)."""
    import httpx
    return httpx.Client(
        timeout=httpx.Timeout(120.0, connect=15.0),
        limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
    )


def _openai_client_al():
    global _openai_client
    if _openai_client is None:
        from openai import OpenAI
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY ortam değişkeni tanımlı değil."
            )
        # max_retries: SDK 429/5xx/bağlantı hatalarını exponential backoff ile
        # kendi içinde yeniden dener (istekler arası elle bekleme yok).
        _openai_client = OpenAI(api_key=api_key, max_retries=6,
                                http_client=_http_client_olustur())
    return _openai_client


# ---------------------------------------------------------------------------
# Anthropic istemcisi  (BU KOŞUMDA KULLANILMIYOR - sonraki tur için hazır)
# ---------------------------------------------------------------------------

def _anthropic_client_al():
    global _anthropic_client
    if _anthropic_client is None:
        import anthropic
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY ortam değişkeni tanımlı değil."
            )
        # Anahtar bir workspace'e bağlı değilse Anthropic API her isteğe
        # 'anthropic-workspace-id' header'ı bekler. ANTHROPIC_WORKSPACE_ID ortam
        # değişkeni tanımlıysa otomatik gönderilir.
        default_headers = {}
        ws_id = os.environ.get("ANTHROPIC_WORKSPACE_ID")
        if ws_id:
            default_headers["anthropic-workspace-id"] = ws_id
        try:
            _anthropic_client = anthropic.Anthropic(
                api_key=api_key,
                max_retries=6,
                default_headers=default_headers or None,
                http_client=_http_client_olustur(),
            )
        except TypeError:
            # SDK sürümü httpx.Client kabul etmiyorsa varsayılana düş
            # (bu koşumda Anthropic çağrılmıyor; sonraki tur için).
            _anthropic_client = anthropic.Anthropic(
                api_key=api_key, max_retries=6, timeout=120.0,
                default_headers=default_headers or None,
            )
    return _anthropic_client


def _rate_limit_hatasi_mi(exc: BaseException) -> bool:
    """429 / RESOURCE_EXHAUSTED (kota / rate-limit) hatası mı? Gemini
    google-genai'de özel sınıf değil, mesajında kod geçen genel bir API
    hatası fırlatır; OpenAI/Anthropic SDK'ları ise RateLimitError sınıfı
    kullanır."""
    if exc.__class__.__name__ == "RateLimitError":
        return True
    metin = str(exc)
    return "429" in metin or "RESOURCE_EXHAUSTED" in metin or "rate limit" in metin.lower()


def _hata_tipi_belirle(exc: BaseException) -> str:
    return "rate_limit" if _rate_limit_hatasi_mi(exc) else "api_hatasi"


def _bekleme_stratejisi(retry_state):
    """429/RESOURCE_EXHAUSTED hatalarında normal exponential backoff (1-10 sn)
    kota penceresinin sıfırlanması için yetersiz kalır; bu durumda sabit
    RATE_LIMIT_BEKLEME_SN (60 sn) beklenir. Diğer tüm hatalarda mevcut
    exponential backoff (1-10 sn) davranışı korunur."""
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    if exc is not None and _rate_limit_hatasi_mi(exc):
        return RATE_LIMIT_BEKLEME_SN
    return wait_exponential(multiplier=1, min=1, max=10)(retry_state)


# Gemini istek ayarları. Varsayılan: temperature=0, thinking ayarı gönderilmez (gemini-3.1-flash-lite koşumu).
# saglayicilar.gemini_ayarla() ile model bazında değiştirilir (ör. gemini-3.8-flash: thinking_level="low").
GEMINI_AYAR = {"temperature": 0, "thinking_level": None}


def _gemini_config_kwargs(system_instruction, max_output_tokens) -> dict:
    kw = dict(system_instruction=system_instruction, response_mime_type="application/json",
              max_output_tokens=max_output_tokens)
    if GEMINI_AYAR.get("temperature") is not None:
        kw["temperature"] = GEMINI_AYAR["temperature"]
    if GEMINI_AYAR.get("thinking_level"):
        kw["thinking_config"] = types.ThinkingConfig(thinking_level=GEMINI_AYAR["thinking_level"])
    return kw


@retry(stop=stop_after_attempt(3), wait=_bekleme_stratejisi, reraise=True)
def _api_istegi(model_adi: str, system_instruction: str, mesaj: str, max_output_tokens: int):
    global _toplam_istek_sayaci
    _toplam_istek_sayaci += 1  # tenacity'nin her denemesi (başarılı/başarısız) dahil GERÇEK istek sayısı
    client = _client_al()
    return client.models.generate_content(
        model=model_adi,
        contents=mesaj,
        config=types.GenerateContentConfig(**_gemini_config_kwargs(system_instruction, max_output_tokens)),
    )


# ---------------------------------------------------------------------------
# Sağlayıcıdan bağımsız normalize edilmiş istek katmanı
# ---------------------------------------------------------------------------
# Her sağlayıcı fonksiyonu AYNI sözlüğü döndürür:
#   text, input_token, output_token, reasoning_token,
#   cache_read_token, cache_write_token, temperature_uygulandi, bitis_nedeni
# input_token = TOPLAM girdi (önbellekten okunan + önbelleğe yazılan dahil).
# output_token = OpenAI'de muhakeme (reasoning) token'larını DA içerir;
#   reasoning_token o toplamın bir alt kümesidir (raporda ayrı kalem).

def _gemini_normalize(response) -> dict:
    usage = getattr(response, "usage_metadata", None)
    return {
        "text": getattr(response, "text", None) or "",
        "input_token": getattr(usage, "prompt_token_count", None),
        "output_token": getattr(usage, "candidates_token_count", None),
        "reasoning_token": getattr(usage, "thoughts_token_count", 0) or 0,
        "cache_read_token": getattr(usage, "cached_content_token_count", 0) or 0,
        "cache_write_token": 0,
        "temperature_uygulandi": GEMINI_AYAR.get("temperature") is not None,
        "bitis_nedeni": None,
    }


def _openai_istegi(model_adi: str, system_instruction: str, mesaj: str,
                   max_output_tokens: int) -> dict:
    """OpenAI Chat Completions. temperature=0 denenir; model bunu reddederse
    (muhakeme modelleri sabit temperature ister) parametresiz yeniden denenir
    ve temperature_uygulandi=False döner. Önbellekleme OpenAI'de otomatiktir;
    usage.prompt_tokens_details.cached_tokens ile isabet ölçülür."""
    global _toplam_istek_sayaci
    import openai
    client = _openai_client_al()
    ortak_kwargs = dict(
        model=model_adi,
        messages=[
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": mesaj},
        ],
        response_format={"type": "json_object"},
        max_completion_tokens=max_output_tokens,
    )
    temp_uygulandi = True
    _toplam_istek_sayaci += 1
    try:
        resp = client.chat.completions.create(temperature=0, **ortak_kwargs)
    except openai.BadRequestError as exc:
        if "temperature" not in str(exc).lower():
            raise
        temp_uygulandi = False
        _toplam_istek_sayaci += 1
        resp = client.chat.completions.create(**ortak_kwargs)

    usage = resp.usage
    c_detay = getattr(usage, "completion_tokens_details", None)
    reasoning = getattr(c_detay, "reasoning_tokens", 0) or 0
    p_detay = getattr(usage, "prompt_tokens_details", None)
    cached = getattr(p_detay, "cached_tokens", 0) or 0
    choice = resp.choices[0]
    return {
        "text": choice.message.content or "",
        "input_token": usage.prompt_tokens,
        "output_token": usage.completion_tokens,
        "reasoning_token": reasoning,
        "cache_read_token": cached,
        "cache_write_token": 0,  # OpenAI otomatik önbellekte ayrı "yazma" ücreti yok
        "temperature_uygulandi": temp_uygulandi,
        "bitis_nedeni": choice.finish_reason,
    }


def _anthropic_istegi(model_adi: str, system_instruction: str, mesaj: str,
                      max_output_tokens: int) -> dict:
    """Anthropic Messages. Sabit blok (yönerge + örnekler) system alanında
    cache_control ile işaretlenir (prompt caching). temperature=0 denenir;
    model reddederse (adaptive thinking'li modeller) parametresiz yeniden
    denenir. BU KOŞUMDA ÇAĞRILMIYOR - sonraki tur için hazır."""
    global _toplam_istek_sayaci
    import anthropic
    client = _anthropic_client_al()
    ortak_kwargs = dict(
        model=model_adi,
        max_tokens=max_output_tokens,
        system=[{
            "type": "text",
            "text": system_instruction,
            "cache_control": {"type": "ephemeral"},
        }],
        messages=[{"role": "user", "content": mesaj}],
    )
    temp_uygulandi = True
    _toplam_istek_sayaci += 1
    try:
        resp = client.messages.create(temperature=0, **ortak_kwargs)
    except anthropic.BadRequestError as exc:
        if "temperature" not in str(exc).lower():
            raise
        temp_uygulandi = False
        _toplam_istek_sayaci += 1
        resp = client.messages.create(**ortak_kwargs)

    u = resp.usage
    cache_read = getattr(u, "cache_read_input_tokens", 0) or 0
    cache_write = getattr(u, "cache_creation_input_tokens", 0) or 0
    metin = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
    return {
        "text": metin,
        "input_token": (u.input_tokens or 0) + cache_read + cache_write,
        "output_token": u.output_tokens,
        "reasoning_token": 0,  # Haiku 4.5'te thinking yok; diğer modellerde ayrıca ele alınır
        "cache_read_token": cache_read,
        "cache_write_token": cache_write,
        "temperature_uygulandi": temp_uygulandi,
        "bitis_nedeni": resp.stop_reason,
    }


def _normalize_istek(saglayici: str, model_adi: str, system_instruction: str,
                     mesaj: str, max_output_tokens: int) -> dict:
    if saglayici == "gemini":
        return _gemini_normalize(_api_istegi(model_adi, system_instruction, mesaj, max_output_tokens))
    if saglayici == "openai":
        return _openai_istegi(model_adi, system_instruction, mesaj, max_output_tokens)
    if saglayici == "anthropic":
        return _anthropic_istegi(model_adi, system_instruction, mesaj, max_output_tokens)
    raise RuntimeError(f"Bilinmeyen sağlayıcı: {saglayici!r}")


# ---------------------------------------------------------------------------
# İstek sayacı (kota takibi)
# ---------------------------------------------------------------------------

def istek_sayacini_sifirla() -> None:
    """Bir varyant koşumu başlamadan önce çağrılır (hepsini_kos.py gibi tek
    process içinde birden fazla varyant art arda çalıştıran scriptlerde,
    global sayaç varyantlar arası sızmasın diye ŞART)."""
    global _toplam_istek_sayaci
    _toplam_istek_sayaci = 0


def istek_sayacini_oku() -> int:
    return _toplam_istek_sayaci


def istek_sayacini_kaydet(varyant_adi: str, sonuc_dizini, bu_kosum_istek: int) -> None:
    """sonuclar/istek_sayaci.json dosyasını günceller - varyant başına HEM bu
    koşumda atılan istek sayısını HEM tüm koşumlar (ilk deneme + 'devam et'
    ile tekrar denemeler) boyunca biriken toplamı tutar. Günlük harcama
    takibi için bir process'te tek bir varyant koşulduğu varsayılır; aynı
    gün birden fazla varyant koşulursa dosyadaki '_ozet.tum_varyantlar_toplam'
    hepsinin toplamını gösterir."""
    dosya = Path(sonuc_dizini) / "istek_sayaci.json"
    veri = {}
    if dosya.exists():
        try:
            with open(dosya, "r", encoding="utf-8") as f:
                veri = json.load(f)
        except (json.JSONDecodeError, OSError):
            veri = {}

    mevcut = veri.get(varyant_adi, {"toplam_istek": 0, "kosum_sayisi": 0})
    mevcut["toplam_istek"] = mevcut.get("toplam_istek", 0) + bu_kosum_istek
    mevcut["son_kosum_istek"] = bu_kosum_istek
    mevcut["kosum_sayisi"] = mevcut.get("kosum_sayisi", 0) + 1
    mevcut["son_guncelleme"] = datetime.now(timezone.utc).isoformat()
    veri[varyant_adi] = mevcut

    veri["_ozet"] = {
        "tum_varyantlar_toplam_istek": sum(
            v.get("toplam_istek", 0) for k, v in veri.items() if k != "_ozet"
        ),
        "son_guncelleme": datetime.now(timezone.utc).isoformat(),
    }

    dosya.parent.mkdir(parents=True, exist_ok=True)
    with open(dosya, "w", encoding="utf-8") as f:
        json.dump(veri, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Ardışık rate-limit takibi (günlük kota koruması)
# ---------------------------------------------------------------------------

class ArdisikRateLimitTakipcisi:
    """Bir varyant koşumu içinde, ardışık kaç hastanın hata_tipi='rate_limit'
    ile sonuçlandığını sayar. cagir() zaten her hasta için dakikalık kotaya
    yönelik 60 sn x 3 deneme yapıyor - bu SINIFIN amacı, o iç mekanizma bile
    yetmediğinde (yani GUNLUK_KOTA_ARDISIK_ESIK hastada arka arkaya
    tükendiğinde) günlük kotanın bitmiş olabileceğini haber vermek."""

    def __init__(self, esik: int = GUNLUK_KOTA_ARDISIK_ESIK):
        self.esik = esik
        self.sayac = 0

    def guncelle(self, hata_tipi) -> bool:
        """Bir hastanın sonuç hata_tipi'ni bildirir. ESIK'e ulaşıldıysa
        (günlük kota tükenmiş olabilir) True döner, aksi halde False."""
        if hata_tipi == "rate_limit":
            self.sayac += 1
        else:
            self.sayac = 0
        return self.sayac >= self.esik


def _json_fence_temizle(metin: str) -> str:
    metin = (metin or "").strip()
    if metin.startswith("```"):
        metin = re.sub(r"^```[a-zA-Z]*\n?", "", metin)
        metin = re.sub(r"```\s*$", "", metin)
    return metin.strip()


def _json_parse_dene(metin: str):
    """(parsed_dict_or_None, hata_mesaji_or_None) döner."""
    temiz = _json_fence_temizle(metin)
    try:
        return json.loads(temiz), None
    except json.JSONDecodeError as exc:
        return None, str(exc)


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------

def cagir(system_instruction: str, user_message: str, model_adi: str,
          max_output_tokens: int = 500) -> dict:
    """Seçili sağlayıcıya (model adının önekinden belirlenir: gemini / openai
    / anthropic) tek bir hasta isteği gönderir; JSON parse edilemezse en fazla
    MAX_KENDINI_DUZELTME_TURU tur kendini-düzeltme dener.

    Sağlayıcıdan bağımsız: aynı system_instruction (yönerge v4 + 12 örnek),
    aynı kullanıcı mesajı, aynı hedef JSON şeması kullanılır. Sağlayıcıya
    özgü farklar (response_format / structured output / prompt-cache
    işaretleme / temperature reddi) _openai_istegi / _anthropic_istegi /
    _gemini_normalize içinde kapsüllenir.

    Döndürdüğü sözlük anahtarları:
      ham_cevap, parse_edilmis, input_token, output_token, reasoning_token,
      cache_read_token, cache_write_token, duzeltme_input_token,
      duzeltme_output_token, duzeltme_reasoning_token, duzeltme_turu,
      sure_sn, deneme_sayisi, hata, hata_tipi, model_adi, saglayici,
      temperature_uygulandi, bitis_nedeni, zaman_damgasi

    input_token = TOPLAM girdi (cache_read_token + cache_write_token dahil).
    output_token = OpenAI'de muhakeme (reasoning) token'larını DA içerir;
    reasoning_token o toplamın ayrıca raporlanan alt kümesidir.

    hata_tipi: hata yoksa None; varsa "rate_limit" (429/RESOURCE_EXHAUSTED -
    hiç cevap alınamadı), "api_hatasi" (başka bir API/ağ hatası - yine cevap
    alınamadı) veya "json_parse" (cevap alındı ama MAX_KENDINI_DUZELTME_TURU
    turu sonrası hâlâ geçerli JSON değil) değerlerinden biri. Raporlamada bu
    üçünü karıştırmamak önemli - ilk ikisi modelin suçu değil.
    """
    baslangic = time.monotonic()
    try:
        saglayici = _saglayici_belirle(model_adi)
    except ValueError as exc:
        return {
            "ham_cevap": None, "parse_edilmis": None,
            "input_token": None, "output_token": None, "reasoning_token": 0,
            "cache_read_token": 0, "cache_write_token": 0,
            "duzeltme_input_token": 0, "duzeltme_output_token": 0,
            "duzeltme_reasoning_token": 0, "duzeltme_turu": 0,
            "sure_sn": 0.0, "deneme_sayisi": 0,
            "hata": str(exc), "hata_tipi": "api_hatasi",
            "model_adi": model_adi, "saglayici": None,
            "temperature_uygulandi": None, "bitis_nedeni": None,
            "zaman_damgasi": datetime.now(timezone.utc).isoformat(),
        }

    sonuc = {
        "ham_cevap": None,
        "parse_edilmis": None,
        "input_token": None,
        "output_token": None,
        "reasoning_token": 0,
        "cache_read_token": 0,
        "cache_write_token": 0,
        "duzeltme_input_token": 0,
        "duzeltme_output_token": 0,
        "duzeltme_reasoning_token": 0,
        "duzeltme_turu": 0,
        "sure_sn": None,
        "deneme_sayisi": 0,
        "hata": None,
        "hata_tipi": None,
        "model_adi": model_adi,
        "saglayici": saglayici,
        "temperature_uygulandi": None,
        "bitis_nedeni": None,
        "zaman_damgasi": datetime.now(timezone.utc).isoformat(),
    }
    bekleme = _bekleme_sn(model_adi)

    def _iste(mesaj):
        return _normalize_istek(saglayici, model_adi, system_instruction, mesaj, max_output_tokens)

    # --- Ana istek ---
    try:
        r = _iste(user_message)
    except Exception as exc:  # SDK/tenacity yeniden denemeleri tükendi
        sonuc["hata"] = f"API isteği başarısız (yeniden denemeler sonrası): {exc}"
        sonuc["hata_tipi"] = _hata_tipi_belirle(exc)
        sonuc["deneme_sayisi"] = 3
        sonuc["sure_sn"] = round(time.monotonic() - baslangic, 3)
        if bekleme:
            time.sleep(bekleme)
        return sonuc

    sonuc["deneme_sayisi"] = 1
    sonuc["input_token"] = r["input_token"]
    sonuc["output_token"] = r["output_token"]
    sonuc["reasoning_token"] = r.get("reasoning_token", 0) or 0
    sonuc["cache_read_token"] = r.get("cache_read_token", 0) or 0
    sonuc["cache_write_token"] = r.get("cache_write_token", 0) or 0
    sonuc["temperature_uygulandi"] = r.get("temperature_uygulandi")
    sonuc["bitis_nedeni"] = r.get("bitis_nedeni")
    ham_cevap = (r["text"] or "").strip()
    sonuc["ham_cevap"] = ham_cevap
    if bekleme:
        time.sleep(bekleme)

    parsed, hata_mesaji = _json_parse_dene(ham_cevap)
    if parsed is not None:
        sonuc["parse_edilmis"] = parsed
        sonuc["sure_sn"] = round(time.monotonic() - baslangic, 3)
        return sonuc

    # --- Kendini düzeltme turları (en fazla MAX_KENDINI_DUZELTME_TURU) ---
    mevcut_ham_cevap = ham_cevap
    son_hata = hata_mesaji
    for tur in range(1, MAX_KENDINI_DUZELTME_TURU + 1):
        duzeltme_mesaji = (
            "Önceki cevabın geçerli bir JSON değildi. Hata: "
            f"{son_hata}\n\nÖnceki cevabın:\n{mevcut_ham_cevap}\n\n"
            "Lütfen SADECE geçerli JSON döndür, başka hiçbir metin ekleme."
        )
        try:
            dr = _iste(duzeltme_mesaji)
        except Exception as exc:
            sonuc["hata"] = f"Kendini düzeltme isteği başarısız (tur {tur}): {exc}"
            sonuc["hata_tipi"] = _hata_tipi_belirle(exc)
            sonuc["duzeltme_turu"] = tur
            sonuc["sure_sn"] = round(time.monotonic() - baslangic, 3)
            if bekleme:
                time.sleep(bekleme)
            return sonuc

        sonuc["deneme_sayisi"] += 1
        sonuc["duzeltme_input_token"] += dr["input_token"] or 0
        sonuc["duzeltme_output_token"] += dr["output_token"] or 0
        sonuc["duzeltme_reasoning_token"] += dr.get("reasoning_token", 0) or 0
        sonuc["cache_read_token"] += dr.get("cache_read_token", 0) or 0
        sonuc["cache_write_token"] += dr.get("cache_write_token", 0) or 0
        mevcut_ham_cevap = (dr["text"] or "").strip()
        sonuc["ham_cevap"] = mevcut_ham_cevap  # raporlanacak son ham cevap
        sonuc["duzeltme_turu"] = tur
        sonuc["bitis_nedeni"] = dr.get("bitis_nedeni")
        if bekleme:
            time.sleep(bekleme)

        parsed, son_hata = _json_parse_dene(mevcut_ham_cevap)
        if parsed is not None:
            sonuc["parse_edilmis"] = parsed
            sonuc["sure_sn"] = round(time.monotonic() - baslangic, 3)
            return sonuc

    sonuc["hata"] = (
        f"{MAX_KENDINI_DUZELTME_TURU} kendini düzeltme turu sonrası hâlâ "
        f"geçerli JSON yok. Son hata: {son_hata}"
    )
    sonuc["hata_tipi"] = "json_parse"
    sonuc["sure_sn"] = round(time.monotonic() - baslangic, 3)
    return sonuc


# ---------------------------------------------------------------------------
# Checkpoint (JSONL)
# ---------------------------------------------------------------------------

def checkpoint_yukle(dosya) -> dict:
    """JSONL checkpoint dosyasını okur, {hasta_no: kayıt} sözlüğü döner.
    Dosya yoksa boş sözlük döner. Her kaydın bir 'hasta_no' alanı olması
    beklenir (varyant scripti checkpoint_ekle'ye vermeden önce ekler).
    Bozuk/okunamayan satırlar sessizce atlanır.

    Döndürülen sözlükte SADECE başarılı kayıtlar (parse_edilmis dolu olanlar)
    bulunur - bu sözlük varyant scriptlerinde "zaten işlendi, tekrar isteme"
    listesi olarak kullanılır (bkz. kosucu.py, kosum_baslat). Hatalı kayıtlar
    (rate limit / API hatası / 3 düzeltme turu sonrası hâlâ geçersiz JSON)
    döndürülen sözlükte YER ALMAZ, böylece bir sonraki koşumda otomatik
    olarak yeniden denenirler ve checkpoint dosyasına aynı hasta_no için
    ikinci bir satır eklenir. Aynı hasta_no için dosyada birden fazla satır
    varsa (örn. önce başarısız, sonra yeniden denenip başarılı olmuş),
    dosyadaki SIRAYA göre en son satır kazanır - ortak_degerlendirme.py'deki
    _tahminleri_yukle() de aynı mantığı kullanır, dolayısıyla değerlendirme
    her zaman her hasta için en güncel denemeyi görür."""
    tum_kayitlar: dict = {}
    yol = Path(dosya)
    if not yol.exists():
        return tum_kayitlar
    with open(yol, "r", encoding="utf-8") as f:
        for satir in f:
            satir = satir.strip()
            if not satir:
                continue
            try:
                kayit = json.loads(satir)
            except json.JSONDecodeError:
                continue
            anahtar = kayit.get("hasta_no")
            if anahtar is not None:
                tum_kayitlar[int(anahtar)] = kayit  # aynı hasta_no'da SONUNCU satır kazanır

    return {hn: k for hn, k in tum_kayitlar.items() if k.get("parse_edilmis") is not None}


def checkpoint_ekle(dosya, kayit: dict) -> None:
    """Tek bir kaydı JSONL dosyasının sonuna ekler (append)."""
    with open(dosya, "a", encoding="utf-8") as f:
        f.write(json.dumps(kayit, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Çift koşum koruması
# ---------------------------------------------------------------------------

def kosum_baslat(varyant_adi: str, sonuc_dizini) -> tuple:
    """Bir varyant koşumu başlatır. checkpoint dosyası zaten varsa
    kullanıcıya sorar: devam / sıfırdan / iptal. Sessizce üstüne EKLEMEZ.

    Döner: (checkpoint_dosya_yolu: str, mevcut_kayitlar: dict) - mevcut_kayitlar
    sadece BAŞARILI kayıtları içerir (bkz. checkpoint_yukle).
    """
    dizin = Path(sonuc_dizini)
    dizin.mkdir(parents=True, exist_ok=True)
    checkpoint_dosya = dizin / f"{varyant_adi}_checkpoint.jsonl"

    if not checkpoint_dosya.exists():
        return str(checkpoint_dosya), {}

    print(f"\nUYARI: '{checkpoint_dosya}' zaten mevcut (önceki bir koşumdan kalmış olabilir).")
    while True:
        secim = input(
            "Ne yapmak istersiniz?\n"
            "  [d] Devam et (checkpoint'teki kayıtlardan devam)\n"
            "  [s] Sıfırdan başla (eski dosya yedeklenir, silinmez)\n"
            "  [i] İptal et\n"
            "Seçiminiz [d/s/i]: "
        ).strip().lower()

        if secim in ("d", "devam"):
            mevcut = checkpoint_yukle(checkpoint_dosya)
            print(f"Devam ediliyor: {len(mevcut)} başarılı kayıt checkpoint'ten yüklendi "
                  f"(hatalı/rate-limit kayıtları yeniden denenecek).")
            return str(checkpoint_dosya), mevcut

        if secim in ("s", "sifirdan", "sıfırdan"):
            zaman_etiketi = datetime.now().strftime("%Y%m%d_%H%M%S")
            yedek_dosya = checkpoint_dosya.with_name(
                f"{checkpoint_dosya.stem}_yedek_{zaman_etiketi}{checkpoint_dosya.suffix}"
            )
            checkpoint_dosya.rename(yedek_dosya)
            print(f"Eski dosya yedeklendi: {yedek_dosya}")
            return str(checkpoint_dosya), {}

        if secim in ("i", "iptal"):
            print("İptal edildi.")
            sys.exit(0)

        print("Geçersiz seçim, lütfen 'd', 's' veya 'i' girin.")
