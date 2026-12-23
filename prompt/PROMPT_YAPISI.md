# Prompt yapısı / Prompt structure

Test koşumunda tüm modellere **aynı** system prompt gönderildi. Prompt şu parçaların sırayla birleştirilmesidir
(`src/prompt_olustur.py`):

1. `yonerge_v5.txt` — rol, görev, etiket tanımları (etiket_1/2/3) ve özel durumlar.
   Dosyadaki `<<K1_K5_KURALLARI>>` satırının yerine `kurallar_K1_K5.txt` içeriği konur
   (K1–K5 netleştirme kuralları; yalnızca okunabilirlik için ayrı dosyada tutuldu).
2. Boş satır + `cot_talimat.txt` — modelden önce `analiz` alanında her damar için tek cümlelik bulgu,
   sonra üç etiketi istemesi (düşünce zinciri, *chain of thought*).
3. Boş satır + `ÖRNEKLER:` başlığı + 12 düşünce zincirli örnek (girdi raporu + beklenen JSON çıktısı).

Kullanıcı mesajı (user message) her hasta için yalnızca rapor alanlarıdır, şu sırayla ve boş alanlar atlanarak:
`Yaş`, `Cinsiyet`, `LMCA`, `LAD`, `CX`, `RCA`, `Öneri`, `Sonuç` (her satır `Alan: değer`).

Beklenen çıktı biçimi: `cikti_semasi.json`. Puanlamada yalnızca `etiket_1`, `etiket_2`, `etiket_3` kullanılır;
`analiz` alanı yok sayılır.

> **Not:** Prompt'taki 12 düşünce zincirli örnek gerçek hasta raporlarından oluştuğu için paylaşılmamıştır.
> *The 12 chain-of-thought examples in the prompt are not shared because they consist of real patient reports.*

Bu yüzden bu depodaki dosyalarla kurulan prompt, örneksiz (zero-shot + yönerge) bir sürümdür ve test koşumundaki
prompt'la birebir aynı değildir. Örnek dosyasına (`fewshot_cot_ornekleri.json`, aynı biçimde 12 kayıt) erişimi olan
araştırmacılar `--ornekler` seçeneğiyle aynı prompt'u kurabilir; isteğe bağlı SHA-256 kontrolü
(`--sha256-kontrol`) birleştirilmiş metnin test koşumundakiyle aynı olduğunu doğrular.

| Parça | SHA-256 |
|---|---|
| Yönerge v5 (1. adımda K1–K5 yerleştirilmiş hâli) | `679879e655d43199167355ff73141ef120d384e0a835a08f52b2c54458dbf27c` |
| Tam system prompt (12 örnek dahil, 14 073 karakter) | `f4dd28b30e1d6410fa4f3078c65e412e71f3d1ec0efd4ee0634d4ffe7dd516df` |

> **Not:** K1'deki iç dosya atıfları, yayımlanan yönergenin modellere gönderilen metinle birebir (SHA-256) eşleşmesi için korunmuştur.
> *The internal file references in K1 are kept so that the published guideline matches the text sent to the models byte-for-byte (SHA-256).*
