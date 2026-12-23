"""Sağlayıcıya özgü çağrılar. Hepsi ortak_llm.cagir() ile AYNI dönüş şemasını ve AYNI JSON ayrıştırma /
kendini-düzeltme akışını (en fazla 3 tur) kullanır.

- OpenAI (gpt-5.6-sol, gpt-5.6-luna) ve Gemini: ortak_llm.cagir (SDK).
- Anthropic: REST (httpx). system prompt cache_control ile işaretlenir; temperature=0 denenir, model reddederse
  parametresiz yeniden denenir. claude-opus-5-5 için thinking kapatılamadığından output_config.effort="low".
- OpenRouter (açık modeller): REST; provider sabit, allow_fallbacks=false, data_collection=deny, zdr=true,
  quantizations=[bf16, fp8], reasoning enabled=false (reddedilirse effort=high), usage.include=true.
API anahtarları yalnızca ortam değişkenlerinden okunur.
"""
from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone

import httpx

import ortak_llm as L

MAX_KENDINI_DUZELTME_TURU = L.MAX_KENDINI_DUZELTME_TURU
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MAX_DENEME = 3
RATE_LIMIT_BEKLEME_SN = 60


def _anahtar(ad: str) -> str:
    k = os.environ.get(ad)
    if not k:
        raise RuntimeError(f"{ad} ortam değişkeni tanımlı değil.")
    return k


class APIHatasi(Exception):
    def __init__(self, status: int, body: str):
        self.status = status
        self.rate_limit = status in (429, 529)
        super().__init__(f"HTTP {status}: {body[:300]}")


def _bos_sonuc(model_adi, saglayici):
    return {"ham_cevap": None, "parse_edilmis": None, "input_token": None, "output_token": None,
            "reasoning_token": 0, "cache_read_token": 0, "cache_write_token": 0,
            "duzeltme_input_token": 0, "duzeltme_output_token": 0, "duzeltme_reasoning_token": 0,
            "duzeltme_turu": 0, "sure_sn": None, "deneme_sayisi": 0, "hata": None, "hata_tipi": None,
            "model_adi": model_adi, "saglayici": saglayici, "temperature_uygulandi": None, "bitis_nedeni": None,
            "zaman_damgasi": datetime.now(timezone.utc).isoformat()}


def _duzeltmeli_cagri(istek, sonuc, user_message):
    """Ana istek + en fazla MAX_KENDINI_DUZELTME_TURU kendini-düzeltme turu (ortak_llm.cagir ile aynı mesaj)."""
    t0 = time.monotonic()
    try:
        r = istek(user_message)
    except Exception as exc:
        sonuc.update(hata=f"API isteği başarısız (yeniden denemeler sonrası): {exc}",
                     hata_tipi="rate_limit" if getattr(exc, "rate_limit", False) else "api_hatasi",
                     deneme_sayisi=MAX_DENEME, sure_sn=round(time.monotonic() - t0, 3))
        return sonuc
    sonuc["deneme_sayisi"] = 1
    for k in ("input_token", "output_token", "reasoning_token", "cache_read_token", "cache_write_token",
              "bitis_nedeni", "temperature_uygulandi"):
        sonuc[k] = r.get(k, sonuc[k])
    sonuc.update({k: v for k, v in r.items() if k in ("provider_kullanilan", "gercek_maliyet_usd")})
    ham = (r["text"] or "").strip()
    sonuc["ham_cevap"] = ham
    parsed, hata = L._json_parse_dene(ham)
    if parsed is not None:
        sonuc.update(parse_edilmis=parsed, sure_sn=round(time.monotonic() - t0, 3))
        return sonuc
    for tur in range(1, MAX_KENDINI_DUZELTME_TURU + 1):
        mesaj = ("Önceki cevabın geçerli bir JSON değildi. Hata: "
                 f"{hata}\n\nÖnceki cevabın:\n{ham}\n\n"
                 "Lütfen SADECE geçerli JSON döndür, başka hiçbir metin ekleme.")
        try:
            dr = istek(mesaj)
        except Exception as exc:
            sonuc.update(hata=f"Kendini düzeltme isteği başarısız (tur {tur}): {exc}",
                         hata_tipi="rate_limit" if getattr(exc, "rate_limit", False) else "api_hatasi",
                         duzeltme_turu=tur, sure_sn=round(time.monotonic() - t0, 3))
            return sonuc
        sonuc["deneme_sayisi"] += 1
        sonuc["duzeltme_input_token"] += dr["input_token"] or 0
        sonuc["duzeltme_output_token"] += dr["output_token"] or 0
        sonuc["duzeltme_reasoning_token"] += dr.get("reasoning_token", 0) or 0
        sonuc["cache_read_token"] += dr.get("cache_read_token", 0) or 0
        sonuc["cache_write_token"] += dr.get("cache_write_token", 0) or 0
        if "gercek_maliyet_usd" in dr:
            sonuc["gercek_maliyet_usd"] = (sonuc.get("gercek_maliyet_usd") or 0) + (dr["gercek_maliyet_usd"] or 0)
        ham = (dr["text"] or "").strip()
        sonuc.update(ham_cevap=ham, duzeltme_turu=tur, bitis_nedeni=dr.get("bitis_nedeni"))
        parsed, hata = L._json_parse_dene(ham)
        if parsed is not None:
            sonuc.update(parse_edilmis=parsed, sure_sn=round(time.monotonic() - t0, 3))
            return sonuc
    sonuc.update(hata=f"{MAX_KENDINI_DUZELTME_TURU} kendini düzeltme turu sonrası hâlâ geçerli JSON yok. Son hata: {hata}",
                 hata_tipi="json_parse", sure_sn=round(time.monotonic() - t0, 3))
    return sonuc


def _retry(fn):
    bekleme = 1
    for deneme in range(1, MAX_DENEME + 1):
        try:
            return fn()
        except APIHatasi as exc:
            if deneme == MAX_DENEME:
                raise
            time.sleep(RATE_LIMIT_BEKLEME_SN if exc.rate_limit else min(bekleme, 10))
        except (httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError, httpx.ConnectTimeout):
            if deneme == MAX_DENEME:
                raise
            time.sleep(min(bekleme, 10))
        bekleme *= 2


# --------------------------------------------------------------------------- Anthropic (REST)
def cagir_anthropic(client: httpx.Client, system_instruction, user_message, model_adi, max_output_tokens,
                    effort: str | None = None) -> dict:
    key = _anahtar("ANTHROPIC_API_KEY")
    headers = {"x-api-key": key, "anthropic-version": ANTHROPIC_VERSION, "content-type": "application/json"}
    if os.environ.get("ANTHROPIC_WORKSPACE_ID"):
        headers["anthropic-workspace-id"] = os.environ["ANTHROPIC_WORKSPACE_ID"]

    def tek(mesaj):
        body = {"model": model_adi, "max_tokens": max_output_tokens, "messages": [{"role": "user", "content": mesaj}],
                "system": [{"type": "text", "text": system_instruction, "cache_control": {"type": "ephemeral"}}]}
        if effort:
            body["output_config"] = {"effort": effort}
        temp = True
        r = client.post(ANTHROPIC_URL, headers=headers, json={**body, "temperature": 0})
        if r.status_code == 400 and "temperature" in r.text.lower():
            temp = False
            r = client.post(ANTHROPIC_URL, headers=headers, json=body)
        if r.status_code != 200:
            raise APIHatasi(r.status_code, r.text)
        d = r.json()
        u = d.get("usage", {}) or {}
        cr, cw = u.get("cache_read_input_tokens", 0) or 0, u.get("cache_creation_input_tokens", 0) or 0
        return {"text": "".join(b.get("text", "") for b in d.get("content", []) if b.get("type") == "text"),
                "input_token": (u.get("input_tokens") or 0) + cr + cw, "output_token": u.get("output_tokens") or 0,
                "cache_read_token": cr, "cache_write_token": cw, "bitis_nedeni": d.get("stop_reason"),
                "temperature_uygulandi": temp}

    return _duzeltmeli_cagri(lambda m: _retry(lambda: tek(m)), _bos_sonuc(model_adi, "anthropic"), user_message)


# --------------------------------------------------------------------------- OpenRouter (REST)
class KrediYetersiz(Exception):
    pass


def cagir_openrouter(client: httpx.Client, system_instruction, user_message, model_adi, max_output_tokens,
                     saglayici_sabit: str) -> dict:
    key = _anahtar("OPENROUTER_API_KEY")
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    provider = {"order": [saglayici_sabit], "allow_fallbacks": False, "data_collection": "deny", "zdr": True,
                "quantizations": ["bf16", "fp8"]}
    reasoning = {"enabled": False}

    def tek(mesaj):
        nonlocal reasoning
        body = {"model": model_adi,
                "messages": [{"role": "system", "content": system_instruction}, {"role": "user", "content": mesaj}],
                "max_tokens": max_output_tokens, "response_format": {"type": "json_object"},
                "reasoning": reasoning, "provider": provider, "usage": {"include": True}}
        temp = True
        r = client.post(OPENROUTER_URL, headers=headers, json={**body, "temperature": 0})
        if r.status_code == 400 and "temperature" in r.text.lower():
            temp = False
            r = client.post(OPENROUTER_URL, headers=headers, json=body)
        if r.status_code == 400 and "reasoning" in r.text.lower() and reasoning == {"enabled": False}:
            reasoning = {"effort": "high"}          # kapatma reddedilirse en düşük desteklenen effort
            body["reasoning"] = reasoning
            r = client.post(OPENROUTER_URL, headers=headers, json={**body, "temperature": 0} if temp else body)
        if r.status_code == 402:
            raise KrediYetersiz(r.text[:300])
        if r.status_code != 200:
            raise APIHatasi(r.status_code, r.text)
        d = r.json()
        if d.get("error"):
            raise APIHatasi(d["error"].get("code", 0) or 0, json.dumps(d["error"])[:300])
        ch = d["choices"][0]
        u = d.get("usage", {}) or {}
        return {"text": ch.get("message", {}).get("content") or "", "input_token": u.get("prompt_tokens"),
                "output_token": u.get("completion_tokens"),
                "reasoning_token": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0,
                "cache_read_token": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0,
                "temperature_uygulandi": temp, "bitis_nedeni": ch.get("finish_reason"),
                "provider_kullanilan": d.get("provider"), "gercek_maliyet_usd": u.get("cost")}

    return _duzeltmeli_cagri(lambda m: _retry(lambda: tek(m)), _bos_sonuc(model_adi, "openrouter"), user_message)


# --------------------------------------------------------------------------- Gemini / OpenAI (SDK, ortak_llm)
def gemini_ayarla(temperature=0, thinking_level=None):
    L.GEMINI_AYAR.update(temperature=temperature, thinking_level=thinking_level)


def cagir_sdk(system_instruction, user_message, model_adi, max_output_tokens) -> dict:
    return L.cagir(system_instruction, user_message, model_adi, max_output_tokens=max_output_tokens)
