import numpy as np

from zaneduscv import ZANEDUSCVClassifier, ZANEDUSCVRegressor
from zaneduscv.datasets import make_classification, make_regression

HIZLI = dict(n_estimators=40, learning_rate=0.1, random_state=0)


def test_cok_sinifta_tek_agac():
    X, y = make_classification(n_samples=500, n_classes=4, random_state=0)
    tek = ZANEDUSCVClassifier(**HIZLI).fit(X, y)
    ayri = ZANEDUSCVClassifier(multi_output=False, **HIZLI).fit(X, y)
    assert all(len(tur) == 1 for tur in tek.booster_.trees_)
    assert all(len(tur) == 4 for tur in ayri.booster_.trees_)
    for m in (tek, ayri):
        p = m.predict_proba(X)
        assert p.shape == (500, 4) and np.allclose(p.sum(axis=1), 1)
        assert m.score(X, y) > 0.8


def test_ikili_ve_regresyonda_multi_output_bir_sey_degistirmiyor():
    X, y = make_classification(n_samples=300, random_state=1)
    a = ZANEDUSCVClassifier(multi_output=True, **HIZLI).fit(X, y).predict_proba(X)
    b = ZANEDUSCVClassifier(multi_output=False, **HIZLI).fit(X, y).predict_proba(X)
    assert np.array_equal(a, b)
    Xr, yr = make_regression(n_samples=300, random_state=1)
    a = ZANEDUSCVRegressor(multi_output=True, **HIZLI).fit(Xr, yr).predict(Xr)
    b = ZANEDUSCVRegressor(multi_output=False, **HIZLI).fit(Xr, yr).predict(Xr)
    assert np.array_equal(a, b)
