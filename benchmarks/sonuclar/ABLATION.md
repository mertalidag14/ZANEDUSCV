# Ablation

2x5 katli CV, genis karsilastirmayla ayni ic dogrulama ve erken durdurma. Siniflandirmada dogruluk, diyabette R2.

| Veri seti | Tam model | Eğik bölme yok | Lineer yaprak yok | Hepsi kapalı (klasik boosting) |
| --- | --- | --- | --- | --- |
| Çapraz sınır (sentetik) | %90.0 | %81.6 | %90.2 | %81.1 |
| TeknoTahmin (gerçek telefon) | %74.9 | %75.6 | %75.8 | %75.4 |
| Telefon fiyat aralığı (Kaggle) | %93.7 | %92.5 | %93.8 | %91.9 |
| Diyabet (R²) | 0.437 | 0.407 | 0.441 | 0.405 |

TeknoTahmin verisinde `auto_tune=True`: %76.6 ± 2.4
