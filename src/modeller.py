"""Test koşumunda değerlendirilen modeller ve ayarları (ilk koşum). Sıcaklık: 0 denenir; model reddederse
parametre gönderilmez (sağlayıcı varsayılanı). Bkz. README "Değerlendirilen 8 model ve ayarları"."""

MODELLER = {
    # kisa_ad: ayarlar
    "sol":             {"saglayici": "openai",     "model": "gpt-5.6-sol",               "max_out": 8000},
    "luna":            {"saglayici": "openai",     "model": "gpt-5.6-luna",              "max_out": 1200},
    "claude_opus":     {"saglayici": "anthropic",  "model": "claude-opus-5-5",           "max_out": 16000, "effort": "low"},
    "claude_sonnet":   {"saglayici": "anthropic",  "model": "claude-sonnet-5",           "max_out": 1200},
    "claude_haiku":    {"saglayici": "anthropic",  "model": "claude-haiku-4-5-20251001", "max_out": 1200},
    "gemini_flash":    {"saglayici": "gemini",     "model": "gemini-3.8-flash",          "max_out": 8000,
                        "temperature": 0, "thinking_level": "low"},
    "gemini_flash_lite": {"saglayici": "gemini",   "model": "gemini-3.1-flash-lite",     "max_out": 800,
                        "temperature": 0, "thinking_level": None},
    "or_gemma":        {"saglayici": "openrouter", "model": "google/gemma-4-31b-it",     "max_out": 1200, "provider": "Crusoe"},
}
