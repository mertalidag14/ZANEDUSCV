"""ZANEDUSCV'yi XGBoost, LightGBM ve CatBoost ile OpenML veri setlerinde ayni kurallarla karsilastirir.

Kurallar (herkese ayni):
  - 2 tekrarli 5 katli capraz dogrulama; butun modeller ayni katlari goruyor (veri basina 10 skor)
  - her katin egitim kismindan %10 ic dogrulama ayriliyor, herkes erken durdurmayi bununla yapiyor
  - en fazla 1000 tur, 50 tur iyilesme olmazsa durma; ogrenme hizi her kutuphanenin kendi varsayilani
  - fark anlamli mi: duzeltilmis tekrarli CV t-testi (Nadeau & Bengio, 2003), p < 0.05

Calistirmak (repo kokunden):
    py -3.12 benchmarks/genis_karsilastirma.py            # hepsi, birkac saat suruyor
    py -3.12 benchmarks/genis_karsilastirma.py 31 54      # sadece bu OpenML id'leri
Her veri setinin sonucu benchmarks/sonuclar/ altina ayri yaziliyor. Yarida kalirsa tekrar
calistirdiginda bitenleri atlayip kaldigi yerden devam ediyor. Ozet: benchmarks/sonuclar/OZET.md
"""

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # repo'daki zaneduscv kullanilsin
from zaneduscv import ZANEDUSCVClassifier, ZANEDUSCVRegressor  # noqa: E402

warnings.filterwarnings("ignore")

KLASOR = Path(__file__).resolve().parent / "sonuclar"
MAKS_TUR, SABIR = 1000, 50
MODELLER = ["ZANEDUSCV", "XGBoost", "LightGBM", "CatBoost"]

SINIFLANDIRMA = {0: "teknotahmin", 31: "credit-g", 37: "diabetes", 1464: "blood-transfusion",
                 1480: "ilpd", 1462: "banknote", 54: "vehicle", 36: "segment", 1494: "qsar-biodeg",
                 1467: "climate-crashes", 1067: "kc1", 1068: "pc1", 50: "tic-tac-toe",
                 40975: "car", 40982: "steel-plates", 15: "breast-w", 29: "credit-approval"}
REGRESYON = {560: "bodyfat", 507: "space_ga", 183: "abalone", 287: "wine_quality"}

# id 0 = TeknoTahmin'in gercek telefon verisi: sitedeki 10 donanim ozelligi, 4 fiyat segmenti
TEKNOTAHMIN_CSV = r"C:\Users\Mert Ali\Mobile-Price-Range\web_arayuzu\gercek_telefonlar.csv"
OZELLIKLER = ["ram_capacity", "internal_memory", "battery_capacity", "processor_speed", "refresh_rate",
              "primary_camera_rear", "resolution_height", "screen_size", "5G_or_not", "fast_charging"]


def teknotahmin_verisi():
    df = pd.read_csv(TEKNOTAHMIN_CSV)
    df["fast_charging"] = df["fast_charging"].fillna(0)
    ters = df["resolution_width"] > df["resolution_height"]
    df.loc[ters, ["resolution_width", "resolution_height"]] = \
        df.loc[ters, ["resolution_height", "resolution_width"]].values
    for c in ["processor_speed", "battery_capacity"]:
        df[c] = df[c].fillna(df[c].median())
    df = df[df["price"] <= df["price"].quantile(0.99)].reset_index(drop=True)
    return df[OZELLIKLER], pd.qcut(df["price"], 4, labels=False)


def veri_al(oml_id):
    if oml_id == 0:
        return teknotahmin_verisi()
    from sklearn.datasets import fetch_openml
    try:
        return fetch_openml(data_id=oml_id, as_frame=True, return_X_y=True, parser="auto")
    except TypeError:
        # bazi veri setlerinde sklearn'in pandas ARFF okuyucusu yeni pandas'la hata veriyor
        return fetch_openml(data_id=oml_id, as_frame=True, return_X_y=True, parser="liac-arff")


def hazirla(X, y, sinif):
    X = X.copy()
    kat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    for c in kat:
        X[c] = X[c].astype("category")
    y = pd.factorize(y, sort=True)[0] if sinif else pd.to_numeric(y).to_numpy(float)
    return X, y, kat


def egit_tahmin(ad, sinif, Xtr, ytr, Xv, yv, Xte, kat):
    if ad == "ZANEDUSCV":
        cls = ZANEDUSCVClassifier if sinif else ZANEDUSCVRegressor
        m = cls(n_estimators=MAKS_TUR, early_stopping_rounds=SABIR, random_state=0)
        m.fit(Xtr, ytr, eval_set=(Xv, yv))
        return m.predict(Xte)
    if ad == "XGBoost":
        import xgboost as xgb
        cls = xgb.XGBClassifier if sinif else xgb.XGBRegressor
        m = cls(n_estimators=MAKS_TUR, early_stopping_rounds=SABIR, enable_categorical=True,
                tree_method="hist", random_state=0, verbosity=0)
        m.fit(Xtr, ytr, eval_set=[(Xv, yv)], verbose=False)
        return m.predict(Xte)
    if ad == "LightGBM":
        import lightgbm as lgb
        cls = lgb.LGBMClassifier if sinif else lgb.LGBMRegressor
        m = cls(n_estimators=MAKS_TUR, random_state=0, verbose=-1)
        m.fit(Xtr, ytr, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(SABIR, verbose=False)])
        return m.predict(Xte)
    if ad == "CatBoost":
        import catboost as cb
        cls = cb.CatBoostClassifier if sinif else cb.CatBoostRegressor
        m = cls(iterations=MAKS_TUR, early_stopping_rounds=SABIR, random_seed=0, verbose=0,
                cat_features=kat or None, allow_writing_files=False)
        # CatBoost kategorik kolonda NaN istemiyor, eksikleri "eksik" diye yaziya cevriliyor
        yazi = lambda X: X.assign(**{c: X[c].astype(object).fillna("eksik").map(str) for c in kat})
        m.fit(yazi(Xtr), ytr, eval_set=(yazi(Xv), yv))
        return np.asarray(m.predict(yazi(Xte))).ravel()
    raise ValueError(ad)


def kos(oml_id, ad_veri, sinif):
    dosya = KLASOR / f"{oml_id}_{ad_veri}.csv"
    if dosya.exists():
        return pd.read_csv(dosya)
    X, y, kat = hazirla(*veri_al(oml_id), sinif)
    print(f"\n{ad_veri} (id {oml_id}): {X.shape[0]} satir, {X.shape[1]} kolon, {len(kat)} kategorik", flush=True)
    bolucu = (RepeatedStratifiedKFold if sinif else RepeatedKFold)(n_splits=5, n_repeats=2, random_state=0)
    satirlar = []
    for kat_no, (tr, te) in enumerate(bolucu.split(X, y)):
        itr, iv = train_test_split(tr, test_size=0.1, random_state=kat_no,
                                   stratify=y[tr] if sinif else None)
        for model in MODELLER:
            t0 = time.time()
            p = egit_tahmin(model, sinif, X.iloc[itr], y[itr], X.iloc[iv], y[iv], X.iloc[te], kat)
            skor = accuracy_score(y[te], p) if sinif else r2_score(y[te], p)
            satirlar.append({"veri": ad_veri, "id": oml_id, "gorev": "sinif" if sinif else "regresyon",
                             "kat": kat_no, "model": model, "skor": skor, "sure_sn": time.time() - t0,
                             "n_egitim": len(tr), "n_test": len(te)})
        son = pd.DataFrame(satirlar[-len(MODELLER):])
        print(f"  kat {kat_no + 1}/10: " + "  ".join(f"{r.model} {r.skor:.4f}" for r in son.itertuples()),
              flush=True)
    sonuc = pd.DataFrame(satirlar)
    KLASOR.mkdir(exist_ok=True)
    sonuc.to_csv(dosya, index=False, lineterminator="\n")
    return sonuc


def duzeltilmis_t(fark, n_egitim, n_test):
    """Nadeau & Bengio (2003) duzeltilmis tekrarli CV t-testi, iki yonlu p degeri."""
    fark = np.asarray(fark, dtype=float)
    J = len(fark)
    s2 = fark.var(ddof=1)
    if s2 == 0:
        return 1.0 if fark.mean() == 0 else 0.0
    t = fark.mean() / np.sqrt((1 / J + n_test / n_egitim) * s2)
    return float(2 * stats.t.sf(abs(t), J - 1))


def ozet(tum):
    rakipler = MODELLER[1:]
    sayac = {m: {"kazandı": 0, "berabere": 0, "kaybetti": 0} for m in rakipler}
    satirlar = []
    for veri, grup in tum.groupby("veri", sort=False):
        piv = grup.pivot_table(index="kat", columns="model", values="skor")
        sat = {"Veri": veri, "Satır": int(grup.n_egitim.iloc[0] + grup.n_test.iloc[0])}
        for m in MODELLER:
            sat[m] = f"{piv[m].mean():.3f} ± {piv[m].std():.3f}"
        for m in rakipler:
            fark = piv["ZANEDUSCV"] - piv[m]
            p = duzeltilmis_t(fark, grup.n_egitim.iloc[0], grup.n_test.iloc[0])
            sonuc = "berabere" if p >= 0.05 else ("kazandı" if fark.mean() > 0 else "kaybetti")
            sayac[m][sonuc] += 1
            sat[f"ZANEDUSCV - {m}"] = sonuc
        satirlar.append(sat)
    tablo = pd.DataFrame(satirlar)
    ort = tum.groupby(["veri", "model"]).skor.mean().unstack()
    sira = ort.rank(axis=1, ascending=False).mean()
    sure = tum.groupby("model").sure_sn.mean()

    def md(df):
        bas = "| " + " | ".join(map(str, df.columns)) + " |\n| " + " | ".join("---" for _ in df.columns) + " |\n"
        return bas + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.itertuples(index=False))

    yazi = "# Genis karsilastirma\n\nSiniflandirmada dogruluk, regresyonda R2. Ortalama ± standart sapma, 2x5 katli CV.\n\n"
    yazi += md(tablo) + "\n## ZANEDUSCV'nin rakiplere karsi sonucu (p < 0.05)\n\n"
    yazi += md(pd.DataFrame([{"Rakip": m, **sayac[m]} for m in rakipler]))
    yazi += "\n## Ortalama sira (1 = en iyi) ve kat basina ortalama egitim suresi\n\n"
    yazi += md(pd.DataFrame({"Model": MODELLER, "Ortalama sıra": [round(sira[m], 2) for m in MODELLER],
                             "Süre (sn)": [round(sure[m], 2) for m in MODELLER]}))
    (KLASOR / "OZET.md").write_text(yazi, encoding="utf-8", newline="\n")
    print("\n" + yazi)


def main():
    secilen = {int(a) for a in sys.argv[1:]}
    isler = [(i, a, True) for i, a in SINIFLANDIRMA.items()] + [(i, a, False) for i, a in REGRESYON.items()]
    if secilen:
        isler = [x for x in isler if x[0] in secilen]
    tum = pd.concat([kos(*x) for x in isler], ignore_index=True)
    ozet(tum)


if __name__ == "__main__":
    main()
