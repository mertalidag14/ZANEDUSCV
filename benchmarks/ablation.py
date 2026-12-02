"""Hangi fikir ne katiyor? ZANEDUSCV'nin parcalarini tek tek kapatip genis karsilastirmayla ayni
kurallarla (2x5 katli CV, ayni ic dogrulama ve erken durdurma) olcer. auto_tune'u da TeknoTahmin
verisinde ayni katlarla dener.

Calistirmak (repo kokunden):
    py -3.12 benchmarks/ablation.py
Sonuc: benchmarks/sonuclar/ABLATION.md
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import genis_karsilastirma as gk  # noqa: E402
from zaneduscv import ZANEDUSCVClassifier, ZANEDUSCVRegressor  # noqa: E402
from zaneduscv.datasets import make_diagonal  # noqa: E402

KAGGLE_CSV = r"C:\Users\Mert Ali\Mobile-Price-Range\v1_kaggle_analizi\train.csv"

SURUMLER = {
    "Tam model": {},
    "Eğik bölme yok": {"oblique": False},
    "Lineer yaprak yok": {"linear_leaves": False},
    "Hepsi kapalı (klasik boosting)": {"oblique": False, "linear_leaves": False, "confidence_kappa": 0.0},
}


def veriler():
    from sklearn.datasets import load_diabetes
    X, y = make_diagonal(n_samples=1500, random_state=0)
    yield "Çapraz sınır (sentetik)", X, y.to_numpy(), True
    X, y = gk.teknotahmin_verisi()
    yield "TeknoTahmin (gerçek telefon)", X, np.asarray(y), True
    k = pd.read_csv(KAGGLE_CSV)
    yield "Telefon fiyat aralığı (Kaggle)", k.drop(columns="price_range"), k["price_range"].to_numpy(), True
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    yield "Diyabet (R²)", X, y.to_numpy(float), False


def kos(X, y, sinif, ayar, auto_tune=False):
    bolucu = (RepeatedStratifiedKFold if sinif else RepeatedKFold)(n_splits=5, n_repeats=2, random_state=0)
    skorlar = []
    for kat_no, (tr, te) in enumerate(bolucu.split(X, y)):
        itr, iv = train_test_split(tr, test_size=0.1, random_state=kat_no, stratify=y[tr] if sinif else None)
        cls = ZANEDUSCVClassifier if sinif else ZANEDUSCVRegressor
        m = cls(n_estimators=gk.MAKS_TUR, early_stopping_rounds=gk.SABIR, random_state=0,
                auto_tune=auto_tune, **ayar)
        m.fit(X.iloc[itr], y[itr], eval_set=(X.iloc[iv], y[iv]))
        p = m.predict(X.iloc[te])
        skorlar.append(accuracy_score(y[te], p) if sinif else r2_score(y[te], p))
    return np.mean(skorlar), np.std(skorlar)


def yaz(ort, sinif):
    return f"%{100 * ort:.1f}" if sinif else f"{ort:.3f}"


def main():
    satirlar = []
    for ad, X, y, sinif in veriler():
        sat = {"Veri seti": ad}
        for surum, ayar in SURUMLER.items():
            ort, sd = kos(X, y, sinif, ayar)
            sat[surum] = yaz(ort, sinif)
            print(ad, surum, round(ort, 4), round(sd, 4), flush=True)
        satirlar.append(sat)
    X, y = gk.teknotahmin_verisi()
    at = kos(X, np.asarray(y), True, {}, auto_tune=True)
    print("TeknoTahmin auto_tune", at, flush=True)

    tablo = pd.DataFrame(satirlar)
    bas = "| " + " | ".join(tablo.columns) + " |\n| " + " | ".join("---" for _ in tablo.columns) + " |\n"
    govde = "".join("| " + " | ".join(map(str, r)) + " |\n" for r in tablo.itertuples(index=False))
    yazi = ("# Ablation\n\n2x5 katli CV, genis karsilastirmayla ayni ic dogrulama ve erken durdurma. "
            "Siniflandirmada dogruluk, diyabette R2.\n\n" + bas + govde +
            f"\nTeknoTahmin verisinde `auto_tune=True`: %{100 * at[0]:.1f} ± {100 * at[1]:.1f}\n")
    gk.KLASOR.mkdir(exist_ok=True)
    (gk.KLASOR / "ABLATION.md").write_text(yazi, encoding="utf-8", newline="\n")
    print("\n" + yazi)


if __name__ == "__main__":
    main()
