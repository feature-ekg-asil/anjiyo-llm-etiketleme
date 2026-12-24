# LLM ile koroner anjiyografi raporu etiketleme / LLM labeling of coronary angiography reports

## Türkçe

**Amaç.** Türkçe koroner anjiyografi raporlarından üç etiketin büyük dil modelleriyle (LLM) çıkarılması ve
uzman etiketlerine karşı değerlendirilmesi: **E1** (0 normal / 1 %50 altı / 2 anlamlı KAH), **E2** (darlık olan
damarlar: `LMCA, LAD, CX, RCA KAH` veya `NORMAL`), **E3** (en yüksek darlık yüzdesi: `%80 KAH`, `%100 KAH`,
`NORMAL`, `BELİRTİLMEMİŞ`).

**Klasör yapısı**

```
anjiyo-llm-etiketleme/
├── src/
│   ├── ortak_llm.py            # OpenAI / Anthropic / Gemini çağrı katmanı, JSON ayrıştırma, checkpoint
│   ├── saglayicilar.py         # Anthropic (REST) ve OpenRouter çağrıları, 3 turluk JSON düzeltme döngüsü
│   ├── modeller.py             # değerlendirilen modeller ve ayarları
│   ├── prompt_olustur.py       # sistem talimatı ve girdi metni
│   ├── etiketle.py             # etiketleme CLI (kaldığı yerden devam eder)
│   ├── ortak_degerlendirme.py  # etiket normalizasyonu (damar sırası, yazım varyantları)
│   ├── puanla.py               # hasta bazında puanlama (geçersiz çıktı = yanlış)
│   └── analiz/                 # istatistik (bootstrap, kesin McNemar, Holm, Wilson, kappa),
│                               # ana_tablo, tutarlilik, kesifsel (sinif, esik, uzlasi, hata)
├── prompt/                     # yönerge v5, K1–K5 kuralları, CoT talimatı, JSON şeması, PROMPT_YAPISI.md
└── ornek_veri/                 # 3 KURGUSAL rapor, beklenen etiketler, örnek model çıktısı
```

**Kurulum**

```bash
pip install -r requirements.txt        # Python >= 3.10
cp .env.example .env                   # anahtarları doldurun; kod anahtarları YALNIZCA ortam değişkeninden okur
set -a; source .env; set +a            # (PowerShell: her satır için $env:AD="değer")
```

**Örnek veriyle çalıştırma**

```bash
# API çağrısı yapmadan istem/girdi kontrolü
python src/etiketle.py --model claude_haiku --girdi ornek_veri/ornek_raporlar.csv --kuru
# gerçek etiketleme (API anahtarı gerekir; few-shot örnekleri olmadan çalışır)
python src/etiketle.py --model claude_haiku --girdi ornek_veri/ornek_raporlar.csv --cikti cikti/
# puanlama ve analiz (örnek model çıktısıyla, API gerekmez)
python src/puanla.py --tahmin ornek_veri/ornek_model_ciktilari.jsonl --gt ornek_veri/ornek_gt.csv
python src/analiz/ana_tablo.py --gt ornek_veri/ornek_gt.csv --model ornek=ornek_veri/ornek_model_ciktilari.jsonl
python src/analiz/kesifsel.py hata --gt ornek_veri/ornek_gt.csv --model ornek=ornek_veri/ornek_model_ciktilari.jsonl
```

Makaledeki istem 12 düşünce zincirli örnek içerir (`--ornekler ornekler.json`); bu örnekler paylaşılmadığından
yayımlanan kodla birebir aynı sonuçlar elde edilemez. Ayrıntı: `prompt/PROMPT_YAPISI.md`.

**Değerlendirilen 8 model ve ayarları**

| Anahtar | Model | Sağlayıcı | Sıcaklık | Akıl yürütme | Çıktı sınırı |
|---|---|---|---|---|---|
| sol | gpt-5.6-sol | OpenAI | varsayılan (0 reddedildi) | varsayılan | 8000 |
| luna | gpt-5.6-luna | OpenAI | varsayılan (0 reddedildi) | varsayılan | 1200 |
| claude_opus | claude-opus-5-5 | Anthropic | varsayılan (0 reddedildi) | kapatılamıyor; effort=low | 16000 |
| claude_sonnet | claude-sonnet-5 | Anthropic | varsayılan (0 reddedildi) | parametre gönderilmedi | 1200 |
| claude_haiku | claude-haiku-4-5-20251001 | Anthropic | 0 | kapalı | 1200 |
| gemini_flash | gemini-3.8-flash | Google | 0 | thinking_level=low | 8000 |
| gemini_flash_lite | gemini-3.1-flash-lite | Google | 0 | varsayılan | 800 |
| or_gemma | google/gemma-4-31b-it | OpenRouter (Crusoe) | 0 | kapalı | 1200 |

OpenRouter: sağlayıcı sabit, `allow_fallbacks=false`, `data_collection=deny`, `zdr=true`, `quantizations=[bf16, fp8]`.
Sıcaklık 0'ı reddeden modellerde istek varsayılan sıcaklıkla tekrarlanır. Ayrıştırılamayan JSON için rapor yeniden
gönderilmeden en fazla 3 düzeltme turu yapılır.

**Veri paylaşımı kısıtı.** Hasta raporları etik ve KVKK nedeniyle paylaşılamaz. `ornek_veri/` altındaki raporlar hakkında: Örnek raporlar kurgusaldır; gerçek hastalara çok yakın olacak şekilde, uzman hekim gözetiminde oluşturulmuştur. İsim, tarih ve kurum bilgisi içermez.

## English

**Purpose.** Extracting three labels (E1 severity class, E2 affected vessels, E3 maximum stenosis) from Turkish
coronary angiography reports with LLMs and evaluating them against expert labels.

**Layout.** `src/` (provider call layer, JSON parsing with up to 3 correction rounds, scorer with label
normalization, analysis scripts: bootstrap CI, exact McNemar + Holm, run-to-run consistency, consensus,
thresholds, error types), `prompt/` (guideline v5 without few-shot examples, rules K1–K5, JSON schema, prompt
structure), `ornek_veri/` (three FICTIONAL reports, expected labels, sample model output).

**Setup.** `pip install -r requirements.txt`; copy `.env.example` to `.env` and export the variables. API keys are
read only from environment variables.

**Run on sample data.** See the commands above; `--kuru` builds prompts without calling any API, and the scoring /
analysis scripts run on the bundled sample output without API access.

**Models and settings.** Eight models; see the table above (temperature, reasoning, output limit). The published prompt omits the
12 chain-of-thought examples used in the study, so results are not exactly reproducible with this code alone.

**Data sharing.** Patient reports cannot be shared due to ethics approval and the Turkish data protection law (KVKK).
The sample reports are fictional; they were created under the supervision of a physician to closely resemble real cases. They contain no names, dates or institution information.

## Lisans / License

MIT — bkz. `LICENSE`.
