# Örnek veri (KURGUSAL) / Sample data (FICTIONAL)

Örnek raporlar kurgusaldır; gerçek hastalara çok yakın olacak şekilde, uzman hekim gözetiminde oluşturulmuştur. İsim, tarih ve kurum bilgisi içermez.

*The sample reports are fictional; they were created under the supervision of a physician to closely resemble real cases. They contain no names, dates or institution information.*

| Dosya | İçerik |
|---|---|
| `ornek_raporlar.csv` | Model girdisi (Hasta_No, Yaş, Cinsiyet, LMCA, LAD, CX, RCA, Öneri, Sonuç) |
| `ornek_gt.csv` | Beklenen etiketler (Etiket-1, Etiket-2, Etiket-3), yönerge v5 ve K1–K5'e göre |
| `ornek_model_ciktilari.jsonl` | Örnek model çıktısı (checkpoint biçiminde, `parse_edilmis` alanı modelin JSON cevabı) |

| Hasta_No | Durum | Etiket-1 | Etiket-2 | Etiket-3 |
|---|---|---|---|---|
| 9001 | Normal; yalnız anatomik tarifler | 0 | NORMAL | NORMAL |
| 9002 | %50 altı darlıklar; yan dal OM1 → CX (K3), aralıkta üst sınır | 1 | LAD, CX KAH | %40 KAH |
| 9003 | Çok damar; açık stent hesaba girmez, D2 → LAD (K3), subtotal = %99 (K2), cidar düzensizliği listeye dahil | 2 | LMCA, LAD, CX, RCA KAH | %99 KAH |
