# Örnek veri (KURGUSAL) / Sample data (FICTIONAL)

Bu klasördeki üç rapor **sıfırdan yazılmış kurgusal** metinlerdir; gerçek hasta raporlarından kopyalanmamış veya
türetilmemiştir. Yalnızca girdi biçimini (büyük harf, LMCA/LAD/CX/RCA alanları, öneri ve sonuç satırı, yaş,
cinsiyet) göstermek içindir. *The three reports are fictional, written from scratch to illustrate the input format.*

| Dosya | İçerik |
|---|---|
| `ornek_raporlar.csv` | Model girdisi (Hasta_No, Yaş, Cinsiyet, LMCA, LAD, CX, RCA, Öneri, Sonuç) |
| `ornek_gt.csv` | Beklenen etiketler (Etiket-1, Etiket-2, Etiket-3) |
| `ornek_model_ciktilari.jsonl` | Örnek model çıktısı (checkpoint biçiminde, `parse_edilmis` alanı modelin JSON cevabı) |

| Hasta_No | Durum | Etiket-1 | Etiket-2 | Etiket-3 |
|---|---|---|---|---|
| 9001 | Normal koroner arterler | 0 | NORMAL | NORMAL |
| 9002 | %30–40 darlık + cidar düzensizliği | 1 | LAD, CX KAH | %40 KAH |
| 9003 | Çok damar; stent içi %80, yan dal (D1) %70, kollateralle dolan total tıkanıklık | 2 | LMCA, LAD, CX KAH | %100 KAH |
