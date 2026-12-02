import numpy as np
import pytest

from zaneduscv import ZANEDUSCVClassifier, ZANEDUSCVRegressor
from zaneduscv.datasets import make_diagonal, make_regression

HIZLI = dict(n_estimators=40, learning_rate=0.1, random_state=0)


def test_agaci_yazdir_ve_ozet():
    X, y = make_diagonal(n_samples=600, random_state=0)
    m = ZANEDUSCVClassifier(**HIZLI).fit(X, y)
    metin = m.agaci_yazdir(derinlik=2)
    assert "?" in metin and "evet ->" in metin
    oz = m.bolme_ozeti()
    assert oz["bolme_sayisi"] > 0
    assert abs(sum(oz["oranlar"].values()) - 1) < 1e-9
    assert oz["oranlar"].get("egik", 0) > 0


def test_egik_kural_agacin_kendisiyle_ayni():
    from zaneduscv.gorsel import _egik_kural, _ilk_egik_dugum
    X, y = make_diagonal(n_samples=600, random_state=0)
    m = ZANEDUSCVClassifier(**HIZLI).fit(X, y)
    B, Z = m.processor_.transform(X)
    for tur in m.booster_.trees_[:10]:
        t = tur[0]
        n = _ilk_egik_dugum(t)
        if n is None:
            continue
        i, j, r, c, op = _egik_kural(m, t, n)
        xi, xj = X.iloc[:, i].to_numpy(), X.iloc[:, j].to_numpy()
        kural = xi + r * xj <= c if op == "<=" else xi + r * xj >= c
        assert np.mean(kural == t._route(n, B, Z, np.arange(len(X)))) > 0.999


def test_cizim(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    X, y = make_regression(n_samples=300, random_state=0)
    m = ZANEDUSCVRegressor(**HIZLI).fit(X, y)
    ax = m.egik_bolmeyi_ciz(X, y)
    ax.figure.savefig(tmp_path / "egik.png")
    assert (tmp_path / "egik.png").exists()


def test_cok_sinifli_yazdirma():
    from zaneduscv.datasets import make_classification
    X, y = make_classification(n_samples=400, n_classes=3, random_state=1)
    for mo in (True, False):
        m = ZANEDUSCVClassifier(multi_output=mo, **HIZLI).fit(X, y)
        for sinif in range(3):
            assert "yaprak" in m.agaci_yazdir(agac=0, sinif=sinif, derinlik=6)
