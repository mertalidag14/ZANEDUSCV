"""ZANEDUSCV modelleri: ZANEDUSCVClassifier ve ZANEDUSCVRegressor."""

import pickle

import numpy as np
import pandas as pd

from ._booster import Booster, LogLoss, SoftmaxLoss, SquaredLoss
from ._data import DataProcessor
from .base import BaseEstimator, ClassifierMixin, RegressorMixin, sigmoid, softmax


# Otomatik ayar modunun denedigi adaylar (varsayilana gore degisen ayarlar).
# Telefon, meme kanseri, sarap, diyabet ve capraz sinir verilerindeki denemelerden secildi.
TUNE_CANDIDATES = [
    {},
    {"colsample": 0.6},
    {"subsample": 0.7, "colsample": 0.6},
    {"min_samples_leaf": 10},
    {"max_depth": 3},
    {"max_depth": 6, "min_samples_leaf": 10},
    {"linear_leaves": False},
    {"confidence_kappa": 30.0, "reg_lambda": 3.0},
]


class _ZANEDUSCVBase(BaseEstimator):
    def __init__(self, n_estimators=500, learning_rate=0.05, max_depth=5, min_samples_leaf=5,
                 min_child_weight=1e-3, reg_lambda=1.0, gamma=0.0, subsample=0.8, colsample=0.8,
                 max_bins=64, oblique=True, oblique_top=3, linear_leaves=True, linear_lambda=1.0,
                 min_samples_linear=30, confidence_kappa=10.0, multi_output=True,
                 early_stopping_rounds=50, validation_fraction=0.1, auto_tune=False,
                 random_state=None, verbose=0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.subsample = subsample
        self.colsample = colsample
        self.max_bins = max_bins
        self.oblique = oblique
        self.oblique_top = oblique_top
        self.linear_leaves = linear_leaves
        self.linear_lambda = linear_lambda
        self.min_samples_linear = min_samples_linear
        self.confidence_kappa = confidence_kappa
        self.multi_output = multi_output
        self.early_stopping_rounds = early_stopping_rounds
        self.validation_fraction = validation_fraction
        self.auto_tune = auto_tune
        self.random_state = random_state
        self.verbose = verbose

    # ------------------------------------------------------------------ ortak
    def _encode_y(self, y):
        raise NotImplementedError

    def _make_loss(self):
        raise NotImplementedError

    def _split_val(self, n, y_enc, rng):
        idx = rng.permutation(n)
        n_val = max(1, int(round(n * self.validation_fraction)))
        if self.task == "classification":         # her siniftan orantili ayir
            val = []
            for c in np.unique(y_enc):
                ci = idx[y_enc[idx] == c]
                val.extend(ci[: max(1, int(round(len(ci) * self.validation_fraction)))])
            val = np.array(sorted(val))
        else:
            val = np.sort(idx[:n_val])
        mask = np.zeros(n, dtype=bool)
        mask[val] = True
        return np.where(~mask)[0], val

    def _tune(self, X, y, cat_features):
        """Ardisik yarilama: once tum adaylar 1 katta denenir, en iyi 3'u 3 katin hepsinde.

        Siniflandirmada dogruluk, regresyonda R2 ile karsilastiriyor.
        """
        from .model_selection import KFold, StratifiedKFold

        base = {k: v for k, v in self.get_params().items() if k not in ("auto_tune", "verbose")}
        splitter = (StratifiedKFold if self.task == "classification" else KFold)(
            3, shuffle=True, random_state=self.random_state)
        folds = list(splitter.split(X, y))
        y = np.asarray(y)

        def score(cand, fold):
            tr, va = folds[fold]
            m = type(self)(**{**base, **cand}).fit(X.iloc[tr], y[tr], cat_features=cat_features)
            return m.score(X.iloc[va], y[va])

        results = {i: [score(c, 0)] for i, c in enumerate(TUNE_CANDIDATES)}
        top = sorted(results, key=lambda i: -results[i][0])[:3]
        for i in top:
            results[i] += [score(TUNE_CANDIDATES[i], f) for f in (1, 2)]
        best = max(top, key=lambda i: np.mean(results[i]))
        self.tune_results_ = [{"ayarlar": TUNE_CANDIDATES[i], "skor": float(np.mean(results[i])),
                               "kat_sayisi": len(results[i])} for i in results]
        if self.verbose:
            for r in sorted(self.tune_results_, key=lambda r: -r["skor"]):
                print(f"[auto_tune] {r['skor']:.4f} ({r['kat_sayisi']} kat) {r['ayarlar']}")
        return dict(TUNE_CANDIDATES[best])

    def fit(self, X, y, cat_features=None, eval_set=None):
        rng = np.random.default_rng(self.random_state)
        X = self._frame(X)
        if len(X) != len(np.asarray(y).ravel()):
            raise ValueError("X ve y ayni sayida satir icermeli")
        self.best_params_ = self._tune(X, np.asarray(y).ravel(), cat_features) if self.auto_tune else {}
        y_enc = self._encode_y(np.asarray(y).ravel())
        self.processor_ = DataProcessor(max_bins=self.max_bins, cat_features=cat_features)

        if eval_set is not None:
            Xv, yv = eval_set
            Xv = self._frame(Xv, X.columns)
            yv = self._transform_y(np.asarray(yv).ravel())
            tr = np.arange(len(X))
        elif self.early_stopping_rounds and self.validation_fraction and len(X) >= 50:
            tr, va = self._split_val(len(X), y_enc, rng)
            Xv, yv = X.iloc[va], y_enc[va]
        else:
            tr, Xv, yv = np.arange(len(X)), None, None

        self.processor_.fit(X.iloc[tr])
        B, Z = self.processor_.transform(X.iloc[tr])
        Bv = Zv = None
        if Xv is not None:
            Bv, Zv = self.processor_.transform(Xv)
        self.feature_names_in_ = self.processor_.feature_names_
        self.n_features_in_ = len(self.feature_names_in_)

        params = {k: getattr(self, k) for k in self._param_names()}
        params.update(self.best_params_)
        if Xv is None:
            params["early_stopping_rounds"] = 0
        self.booster_ = Booster(self._make_loss(), params, rng)
        self.booster_.fit(B, Z, y_enc[tr], self.processor_, Bv, Zv, yv, verbose=self.verbose)
        self.best_iteration_ = self.booster_.best_iteration_
        self.feature_importances_ = self.booster_.feature_importances_
        return self

    def _raw(self, X):
        X = self._frame(X, self.feature_names_in_)
        B, Z = self.processor_.transform(X)
        return self.booster_.raw_predict(B, Z)

    @staticmethod
    def _frame(X, columns=None):
        if isinstance(X, pd.DataFrame):
            df = X.reset_index(drop=True)
        else:
            arr = np.asarray(X)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            df = pd.DataFrame(arr, columns=[f"f{i}" for i in range(arr.shape[1])])
            if arr.dtype != object:
                df = df.astype(float)
        if columns is not None and isinstance(X, pd.DataFrame):
            missing = [c for c in columns if str(c) not in map(str, df.columns)]
            if missing:
                raise ValueError(f"Su kolonlar eksik: {missing}")
            df.columns = [str(c) for c in df.columns]
            df = df[[str(c) for c in columns]]
        return df

    def get_feature_importance(self):
        """Kolon adi -> onem (toplam 1) seklinde siralanmis pandas Series."""
        return pd.Series(self.feature_importances_, index=self.feature_names_in_) \
            .sort_values(ascending=False)

    def agaci_yazdir(self, agac=0, sinif=0, derinlik=3):
        """Bir agaci kurallariyla metin olarak dondurur. Kullanim: print(model.agaci_yazdir())"""
        from .gorsel import agaci_yazdir
        return agaci_yazdir(self, agac, sinif, derinlik)

    def egik_bolmeyi_ciz(self, X, y, agac=None, sinif=0, dugum=None, ax=None):
        """Egik bolmeyi iki kolonun grafiginde cizer (matplotlib lazim)."""
        from .gorsel import egik_bolmeyi_ciz
        return egik_bolmeyi_ciz(self, X, y, agac, sinif, dugum, ax)

    def bolme_ozeti(self):
        """Bolmelerin turlere gore oranlari ve en sik egik kolon ciftleri."""
        from .gorsel import bolme_ozeti
        return bolme_ozeti(self)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


class ZANEDUSCVClassifier(_ZANEDUSCVBase, ClassifierMixin):
    """Siniflandirma icin ZANEDUSCV. Etiketler yazi, sayi ya da bool olabilir."""

    def _encode_y(self, y):
        self.classes_, enc = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("En az 2 sinif olmali")
        return enc

    def _transform_y(self, y):
        pos = {c: i for i, c in enumerate(self.classes_)}
        return np.array([pos[v] for v in y])

    def _make_loss(self):
        return LogLoss() if len(self.classes_) == 2 else SoftmaxLoss(len(self.classes_))

    def predict_proba(self, X):
        F = self._raw(X)
        if len(self.classes_) == 2:
            p = sigmoid(F[:, 0])
            return np.column_stack([1 - p, p])
        return softmax(F)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class ZANEDUSCVRegressor(_ZANEDUSCVBase, RegressorMixin):
    """Regresyon icin ZANEDUSCV."""

    def _encode_y(self, y):
        return np.asarray(y, dtype=float)

    def _transform_y(self, y):
        return np.asarray(y, dtype=float)

    def _make_loss(self):
        return SquaredLoss()

    def predict(self, X):
        return self._raw(X)[:, 0]
