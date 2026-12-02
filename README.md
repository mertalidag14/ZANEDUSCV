# ZANEDUSCV 🌳⚡

[![testler](https://github.com/mertalidag14/ZANEDUSCV/actions/workflows/testler.yml/badge.svg)](https://github.com/mertalidag14/ZANEDUSCV/actions/workflows/testler.yml)
[![PyPI](https://img.shields.io/pypi/v/zaneduscv)](https://pypi.org/project/zaneduscv/)

> ⚠️ **ZANEDUSCV bir kütüphane değil, bir makine öğrenmesi algoritması.**
> İçinde hazır modeller toplayan bir araç değil; CatBoost, XGBoost ya da LightGBM gibi **tek başına çalışan kendi algoritmam**. Sıfırdan, sadece **numpy** ile yazılı (tablo işleri için pandas kullanıyor).

👤 **Geliştiren:** Mert Ali Dağ ([@mertalidag14](https://github.com/mertalidag14))

## 📁 Repoda Neler Var?

| Klasör | Ne? |
|---|---|
| ⭐ [`zaneduscv/`](https://github.com/mertalidag14/ZANEDUSCV/tree/main/zaneduscv) | **Asıl proje: ZANEDUSCV algoritması.** Bu README onu anlatıyor. |
| 🧰 [`zanedus_kutuphanesi/`](https://github.com/mertalidag14/ZANEDUSCV/tree/main/zanedus_kutuphanesi) | Yan parça: daha önce yazdığım küçük AutoML kütüphanesi (lojistik regresyon, KNN, SVM, karar ağacı, random forest ...). Kendi README'si içinde. |

## 📱 Nerede Kullanılıyor? TeknoTahmin

ZANEDUSCV'yi gerçek bir projede de kullanıyorum: **TeknoTahmin**, telefonların özelliklerine bakıp fiyat aralığını tahmin eden okul projesi.

- 🔗 Repo: [mertalidag14/Mobile-Price-Range](https://github.com/mertalidag14/Mobile-Price-Range)
- 🌐 Canlı site: [teknotahmin-0iji.onrender.com](https://teknotahmin-0iji.onrender.com)

TeknoTahmin'deki gerçek telefon verisinde (Smartprix'ten 970 telefon, sitedeki 10 donanım özelliği, 4 fiyat segmenti) aşağıdaki geniş karşılaştırmayla aynı kurallarla (2 tekrarlı 5 katlı çapraz doğrulama, herkese aynı erken durdurma) sonuçlar:

| Model | Doğruluk |
|---|---|
| **ZANEDUSCV (`auto_tune=True`)** | **%76.6** |
| CatBoost | %75.2 |
| XGBoost | %75.1 |
| ZANEDUSCV (varsayılan ayar) | %74.9 |
| LightGBM | %74.5 |

Varsayılan ayarlarla dört model de berabere, farklar istatistiksel olarak anlamlı değil. Otomatik ayar modu açıkken ZANEDUSCV öne geçiyor ama o da katlar arası sapmanın (±2,4 puan) içinde. Ayar araması her katın içinde ayrı yapılıyor, yani test verisine bakarak ayar seçilmiyor.

## 🌳 ZANEDUSCV Nasıl Çalışıyor?

ZANEDUSCV bir **gradient boosting** algoritması: ağaçları art arda ekliyor ve her yeni ağaç öncekilerin hatasını düzeltmeye çalışıyor. Buraya kadarı bildiğimiz boosting. Farkı, ağaçların nasıl kurulduğunda.

## 💡 Diğerlerinden Farkı Ne?

Klasik ağaçlar (XGBoost, LightGBM, CatBoost) her adımda **tek bir kolona** bakıp "x < 5 mi?" diye soruyor ve yapraklarına **sabit bir sayı** koyuyor. ZANEDUSCV'de dört şey farklı:

| # | Fikir | Ne işe yarıyor |
|---|---|---|
| 1 | **Eğik bölmeler** | Ağaç gerekirse iki kolonu birlikte kullanıyor: `w1·x1 + w2·x2 ≤ eşik`. Ağırlıklar o düğümdeki gradyandan, ağırlıklı en küçük karelerle hesaplanıyor. Böylece çapraz bir sınırı merdiven gibi onlarca bölmeyle değil, tek bölmeyle yakalıyor. |
| 2 | **Lineer yapraklar** | Her yaprakta sabit bir değer yerine küçük bir ridge regresyonu var: `b + w·x`. Kullandığı kolonlar o yaprağa giden yoldaki kolonlar. Yaprağın içindeki eğimi de öğreniyor. |
| 3 | **Güven katsayısı** | Yaprağın çıktısı `n / (n + κ)` ile çarpılıyor. Az örnekli yapraklar modeli daha az etkiliyor, böylece ezberleme azalıyor. |
| 4 | **Doğal kategorik ve eksik değer desteği** | Yazılı kategorileri ve `NaN` değerleri olduğu gibi veriyorsun. Eksik değerler için hangi yöne gideceğini ağaç kendisi öğreniyor; kategoriler gradyan oranına göre sıralanıp en iyi gruplama bulunuyor. |

Bunların üstünde ikinci dereceden (Newton) adımlar, histogram tabanlı bölme arama, histogram çıkarma hilesi, satır/kolon örnekleme ve erken durdurma var. Çok sınıflı problemlerde her turda sınıf başına ayrı ağaç yerine tek ağaç kuruluyor; yaprakları her sınıf için ayrı değer tutuyor (aşağıda ⚡ Hız kısmında).

## 📊 Sonuçlar

ZANEDUSCV'yi XGBoost, LightGBM ve CatBoost ile **21 veri setinde** karşılaştırdım: 20'si [OpenML](https://www.openml.org)'dan (kategorik kolonlu, eksik değerli, çok sınıflı ve regresyon verileri karışık), biri TeknoTahmin'in telefon verisi. Herkese aynı kurallar uygulanıyor:

- 2 tekrarlı 5 katlı çapraz doğrulama, bütün modeller aynı katları görüyor (veri başına 10 skor)
- Her katın eğitim kısmından %10 iç doğrulama ayrılıyor, herkes erken durdurmayı bununla yapıyor (en fazla 1000 tur, 50 tur sabır)
- Öğrenme hızı her kütüphanenin kendi varsayılanı
- Fark anlamlı mı diye düzeltilmiş tekrarlı CV t-testine bakılıyor (Nadeau & Bengio, 2003), p < 0,05

| Rakip | ZANEDUSCV kazandı | Berabere | ZANEDUSCV kaybetti |
|---|---|---|---|
| XGBoost | 4 | 17 | 0 |
| LightGBM | 4 | 17 | 0 |
| CatBoost | 4 | 17 | 0 |

Ortalama sırada (1 = en iyi) ZANEDUSCV 1,74 ile önde; CatBoost 2,02, LightGBM 2,90, XGBoost 3,33.

<details>
<summary>21 veri setinin hepsi (ortalama skor, en iyisi kalın)</summary>

| Veri seti | Satır | Görev | **ZANEDUSCV** | XGBoost | LightGBM | CatBoost |
|---|---|---|---|---|---|---|
| teknotahmin | 970 | sınıflandırma | %74.9 | %75.1 | %74.5 | **%75.2** |
| credit-g | 1000 | sınıflandırma | **%75.8** | %74.6 | %73.8 | %75.2 |
| diabetes | 768 | sınıflandırma | **%76.0** | %74.9 | %75.0 | %75.9 |
| blood-transfusion | 748 | sınıflandırma | %77.7 | %76.7 | %75.8 | **%78.9** |
| ilpd | 583 | sınıflandırma | %70.7 | **%70.9** | %70.3 | %70.7 |
| banknote | 1372 | sınıflandırma | **%99.9** | %99.5 | %99.7 | %99.8 |
| vehicle | 846 | sınıflandırma | **%80.0** | %74.8 | %75.1 | %76.7 |
| segment | 2310 | sınıflandırma | **%98.4** | %98.2 | %98.3 | %98.3 |
| qsar-biodeg | 1055 | sınıflandırma | **%86.8** | %85.1 | %86.1 | %86.4 |
| climate-crashes | 540 | sınıflandırma | %91.3 | %90.4 | %90.8 | **%91.4** |
| kc1 | 2109 | sınıflandırma | %86.0 | %85.4 | %85.5 | **%86.0** |
| pc1 | 1109 | sınıflandırma | %93.0 | %93.2 | %93.6 | **%93.8** |
| tic-tac-toe | 958 | sınıflandırma | %99.4 | %99.0 | %99.6 | **%99.7** |
| car | 1728 | sınıflandırma | **%99.2** | %98.9 | %99.0 | %98.2 |
| steel-plates | 1941 | sınıflandırma | **%79.9** | %79.5 | %79.0 | %78.6 |
| breast-w | 699 | sınıflandırma | %96.4 | %95.3 | %95.6 | **%96.6** |
| credit-approval | 690 | sınıflandırma | %86.2 | **%86.7** | %86.7 | %86.2 |
| bodyfat | 252 | regresyon (R²) | 0.961 | 0.952 | 0.953 | **0.963** |
| space_ga | 3107 | regresyon (R²) | **0.760** | 0.669 | 0.699 | 0.703 |
| abalone | 4177 | regresyon (R²) | **0.577** | 0.530 | 0.550 | 0.547 |
| wine_quality | 6497 | regresyon (R²) | **0.511** | 0.448 | 0.475 | 0.462 |

Standart sapmalar ve her katın skoru: [`benchmarks/sonuclar/`](https://github.com/mertalidag14/ZANEDUSCV/tree/main/benchmarks/sonuclar)

</details>

Dürüst olmak gerekirse:
- 🏆 Açık farkla kazandığı 4 veri seti vehicle, space_ga, abalone ve wine_quality. Son üçü regresyon.
- 🤝 Geri kalan 17 veride fark istatistiksel olarak anlamlı değil, yani berabere. Ortalaması en yüksek çıktığı veri sayısı 11, ama bunların çoğu beraberlik sınırında.
- 🐢 Saf Python/NumPy olduğu için XGBoost ve LightGBM'den **daha yavaş**: kat başına ortalama eğitim süresi ZANEDUSCV'de 7,9 sn, XGBoost'ta 0,5 sn, LightGBM'de 0,9 sn, CatBoost'ta 9,5 sn.
- Bu tablo eski 5 veri setli tablonun yerine geçiyor. Eski tabloda erken durdurma sadece ZANEDUSCV'de açık olduğu için karşılaştırma adil değil.

Hangi fikrin ne kattığını da aynı kurallarla, parçaları tek tek kapatarak ölçtüm (ablation):

| Veri seti | Tam model | Eğik bölme yok | Lineer yaprak yok | Hepsi kapalı (klasik boosting) |
|---|---|---|---|---|
| Çapraz sınır (sentetik) | %90.0 | %81.6 | %90.2 | %81.1 |
| TeknoTahmin (gerçek telefon) | %74.9 | %75.6 | %75.8 | %75.4 |
| Telefon fiyat aralığı (Kaggle) | %93.7 | %92.5 | %93.8 | %91.9 |
| Diyabet (R²) | 0.437 | 0.407 | 0.441 | 0.405 |

En büyük farkı eğik bölmeler yaratıyor 🎯 Çapraz sınırda 8 puan, Kaggle telefon verisinde 1 puan, diyabette 0,03 R² ekliyor. Lineer yapraklar bu dört veride fark yaratmıyor, kapalıyken sonuç biraz daha iyi ama fark sapmanın içinde. TeknoTahmin verisinde de bütün sürümler birbirine çok yakın.

Karşılaştırmayı kendin çalıştırmak için:

```bash
pip install scikit-learn scipy xgboost lightgbm catboost
python benchmarks/genis_karsilastirma.py          # 21 veri setinin hepsi (birkaç saat sürüyor)
python benchmarks/genis_karsilastirma.py 31 54    # sadece seçtiğin OpenML id'leri
python benchmarks/ablation.py                     # hangi fikir ne katıyor
python benchmarks/karsilastirma.py telefon.csv price_range    # kendi CSV dosyanla hızlı karşılaştırma
```

TeknoTahmin (id 0) ve Kaggle telefon verisi bilgisayarımdaki CSV dosyalarından okunuyor, yolları betiklerin başında.

## ⚡ Hız

Çok sınıflı problemlerde her turda sınıf başına ayrı ağaç kurmak yerine tek ağaç kuruyor (`multi_output=True`, varsayılan). Bölme kazancı sınıfların kazançlarının toplamı, yapraklar her sınıf için ayrı değer tutuyor. Eğik bölmenin yönü için de gradyanların en çok değiştiği yön kullanılıyor. 5 katlı çapraz doğrulamanın toplam süresi:

| Veri seti | Sınıf | Sınıf başına ağaç | Tek ağaç | Hızlanma | Doğruluk farkı |
|---|---|---|---|---|---|
| Şarap | 3 | 14,2 sn | 10,0 sn | 1,4× | −0,6 puan (1 örnek) |
| TeknoTahmin | 4 | 29,8 sn | 19,5 sn | 1,5× | +1,2 puan |
| Telefon fiyatı (Kaggle) | 4 | 111,9 sn | 58,9 sn | 1,9× | +0,4 puan |
| Sentetik (4 sınıf) | 4 | 38,9 sn | 22,2 sn | 1,8× | +0,1 puan |
| El yazısı rakamlar | 10 | 229,4 sn | 151,2 sn | 1,5× | +0,4 puan |

TeknoTahmin modelinde ağaç sayısı 508'den 147'ye iniyor. İkili sınıflandırmada ve regresyonda zaten her turda tek ağaç var, orada sonuçlar eski sürümle birebir aynı (testlerde kontrol ediliyor).

## 🚀 Hızlı Başlangıç

```python
from zaneduscv import ZANEDUSCVClassifier, train_test_split
from zaneduscv.datasets import make_diagonal

X, y = make_diagonal(n_samples=1500, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=True)

model = ZANEDUSCVClassifier(random_state=0)
model.fit(X_train, y_train)

model.predict(X_test)            # sınıf tahmini
model.predict_proba(X_test)      # olasılıklar
model.score(X_test, y_test)      # doğruluk
model.get_feature_importance()   # kolon önemleri
```

Regresyon için `ZANEDUSCVRegressor` var, kullanımı aynı.

Kategorik kolonlar ve eksik değerler için ekstra bir şey yapmana gerek yok:

```python
import pandas as pd

df = pd.DataFrame({"ram": [4, 8, None, 6], "marka": ["A", "B", "A", None]})
model.fit(df, ["ucuz", "pahali", "ucuz", "orta"])
```

Ayarlarla uğraşmak istemiyorsan otomatik ayar modunu açabilirsin. Eğitim birkaç kat uzun sürüyor ama en iyi ayarı kendisi buluyor:

```python
model = ZANEDUSCVClassifier(auto_tune=True, random_state=0).fit(X_train, y_train)
model.best_params_     # seçilen ayarlar
model.tune_results_    # denenen bütün ayarlar ve skorları
```

Kaydetme ve yükleme:

```python
model.save("model.pkl")
model = ZANEDUSCVClassifier.load("model.pkl")
```

## 🔍 Ağacın İçine Bakmak

Eğik bölmelerin ne yaptığını görmek için ağacı kolonların kendi birimleriyle yazdırabiliyorsun. Sol dal her zaman "kural doğru" demek:

```python
print(model.agaci_yazdir(agac=0, derinlik=3))   # ilk ağaç, ilk 3 seviye
model.bolme_ozeti()                              # bölmelerin yüzde kaçı eğik, en sık kolon çiftleri
model.egik_bolmeyi_ciz(X, y)                     # iki kolonun grafiği ve üstünde eğik sınır (matplotlib lazım)
```

TeknoTahmin'in telefon verisinde ilk ağacın ilk iki seviyesi şöyle çıkıyor:

```text
processor_speed <= 2.625  (eksikse sol) ?
evet -> internal_memory <= 96  (eksikse sol) ?
    evet -> ...
    hayir -> ...
hayir -> internal_memory + 0.15*resolution_height >= 507 ?
    evet -> ...
    hayir -> ...
```

Bu modeldeki 3.434 bölmenin %64'ü eğik, en sık kullanılan çift de RAM + işlemci hızı. Çok sınıflı modelde `sinif` parametresi hangi sınıfın yaprak değerinin yazılacağını seçiyor. Örnek: [`examples/egik_bolme_gorseli.py`](https://github.com/mertalidag14/ZANEDUSCV/blob/main/examples/egik_bolme_gorseli.py)

## ⚙️ Önemli Parametreler

| Parametre | Varsayılan | Açıklama |
|---|---|---|
| `n_estimators` | 500 | En fazla kaç tur ağaç eklenecek |
| `learning_rate` | 0.05 | Her ağacın katkısı |
| `max_depth` | 5 | Ağaç derinliği |
| `oblique` | True | Eğik bölmeleri aç/kapat |
| `oblique_top` | 3 | Eğik bölme için denenecek en iyi kolon sayısı |
| `linear_leaves` | True | Lineer yaprakları aç/kapat |
| `linear_lambda` | 1.0 | Lineer yaprakların ridge cezası |
| `confidence_kappa` | 10.0 | Güven katsayısındaki κ (0 = kapalı) |
| `multi_output` | True | Çok sınıfta her turda tek ağaç (False: her sınıf için ayrı ağaç) |
| `reg_lambda` | 1.0 | L2 düzenlileştirme |
| `subsample`, `colsample` | 0.8, 0.8 | Satır ve kolon örnekleme oranı |
| `early_stopping_rounds` | 50 | Doğrulama kaybı bu kadar tur düzelmezse duruyor |
| `validation_fraction` | 0.1 | `eval_set` verilmezse erken durdurma için ayrılan oran |
| `max_bins` | 64 | Sayısal kolonların histogram kutusu sayısı |
| `auto_tune` | False | True ise farklı ayarları kendi içinde çapraz doğrulamayla deneyip en iyisini seçiyor |

`fit(X, y, cat_features=None, eval_set=None)`: `cat_features` ile sayı gibi görünen ama aslında kategorik olan kolonları belirtebiliyorsun.

## 📦 Kurulum

ZANEDUSCV [PyPI'da](https://pypi.org/project/zaneduscv/) yayında:

```bash
pip install zaneduscv              # sadece algoritma
pip install "zaneduscv[gorsel]"    # eğik bölmeyi çizmek için matplotlib ile
```

Tek bağımlılık numpy ve pandas. Çizim için matplotlib isteğe bağlı.

Kodu geliştirmek istersen:

```bash
git clone https://github.com/mertalidag14/ZANEDUSCV.git
cd ZANEDUSCV
pip install -e ".[dev,gorsel]"
```

## 🗂️ Proje Yapısı

```
zaneduscv/              # ⭐ ASIL PROJE: ZANEDUSCV algoritması
├── _data.py            # veriyi histogram kutularına ve standart değerlere çeviriyor
├── _tree.py            # ZANEDUSCV ağacı: eğik bölme, lineer yaprak, güven katsayısı
├── _booster.py         # boosting döngüsü ve kayıp fonksiyonları
├── model.py            # ZANEDUSCVClassifier / ZANEDUSCVRegressor
├── gorsel.py           # ağacı yazdırma, eğik bölmeyi çizme, bölme özeti
├── base.py             # fit / predict / get_params altyapısı
├── metrics.py          # doğruluk, F1, log loss, R², RMSE ...
├── model_selection.py  # train_test_split, KFold, cross_val_score
└── datasets.py         # deneme verisi üreticileri
benchmarks/             # XGBoost, LightGBM, CatBoost ile karşılaştırma ve sonuçları
examples/               # örnek kullanım
tests/                  # pytest testleri
.github/workflows/      # her push'ta testler; Release açılınca ya da elle çalıştırınca PyPI'a yükleme
zanedus_kutuphanesi/    # 🧰 yan parça: ZANEDUS AutoML kütüphanesi (eski modeller)
```

## 🗺️ Yol Haritası

- [x] Eğik bölmeler, lineer yapraklar, güven katsayısı
- [x] Kategorik ve eksik değer desteği, erken durdurma
- [x] Kendi kendini ayarlayan mod (`auto_tune=True`)
- [x] scikit-learn uyumu (`GridSearchCV`, `cross_val_score`)
- [x] Çok sınıfta tek ağaç (`multi_output`)
- [x] Ağacı yazdırma ve eğik bölmeyi çizme
- [x] 21 veri setinde XGBoost, LightGBM ve CatBoost ile aynı kurallarla karşılaştırma
- [x] Her push'ta otomatik testler (GitHub Actions)
- [x] PyPI'da yayında (`pip install zaneduscv`)
- [ ] Hız: kritik döngüleri derlenmiş koda taşımak

## 🧪 Testler

```bash
pip install -e ".[dev,gorsel]"
pytest
```

Testler her push'ta GitHub Actions'ta Python 3.10, 3.11, 3.12 ve 3.13 ile de koşuyor.
