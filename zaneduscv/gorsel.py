"""ZANEDUSCV agaclarini okunur hale getiren yardimcilar: yazdirma, egik bolmeyi cizme, bolme ozeti.

Cok sinifli modelde (multi_output=True) her turda tek agac var ve yapraklari her sinif icin ayri
deger tutuyor; `sinif` parametresi hangi sinifin degerinin yazilacagini seciyor. multi_output=False
ise her sinifin kendi agaci var ve `sinif` o agaci seciyor.
"""

from collections import Counter, deque

import numpy as np

SAYISAL, KATEGORIK, EGIK = 0, 1, 2


def _agac(model, agac, sinif):
    tur = model.booster_.trees_[agac]
    return tur[0] if len(tur) == 1 else tur[sinif]


def _egik_kural(model, t, n):
    """w1*z_i + w2*z_j <= esik kuralini kolonlarin kendi birimlerine cevirir: x_i + r*x_j (op) c"""
    P = model.processor_
    i, j, w1, w2 = t.feat[n], t.feat2[n], t.w1[n], t.w2[n]
    a1, a2 = w1 / P.std_[i], w2 / P.std_[j]
    c = t.thr[n] + w1 * P.mean_[i] / P.std_[i] + w2 * P.mean_[j] / P.std_[j]
    op = "<="
    if a1 < 0:                                   # x_i'nin katsayisi pozitif olsun diye esitsizligi cevir
        a1, a2, c, op = -a1, -a2, -c, ">="
    return i, j, a2 / a1, c / a1, op


def _kural(model, t, n):
    P = model.processor_
    ad = P.feature_names_
    k = t.kind[n]
    if k == EGIK:
        i, j, r, c, op = _egik_kural(model, t, n)
        isaret = "+" if r >= 0 else "-"
        return f"{ad[i]} {isaret} {abs(r):.3g}*{ad[j]} {op} {c:.4g}"
    j = t.feat[n]
    eksik = "sol" if t.miss_left[n] else "sag"
    if k == KATEGORIK:
        ters = {b: v for v, b in P.cat_maps_[j].items()}
        secilen = [ters.get(b, "?") for b in np.flatnonzero(t.cat_mask[n]) if b > 0]
        return f"{ad[j]} in {{{', '.join(map(str, secilen))}}}  (eksikse {eksik})"
    esik = P.edges_[j][t.thr[n] - 1]            # kutu <= thr  <=>  x <= edges[thr-1]
    return f"{ad[j]} <= {esik:.4g}  (eksikse {eksik})"


def _yaprak(model, t, n, sinif=0):
    ad = model.processor_.feature_names_
    lid = t.leaf_id[n]
    deger = np.atleast_1d(t.leaf_const[lid])
    deger = deger[sinif] if len(deger) > 1 else deger[0]
    yazi = f"yaprak: {deger:+.3f}"
    if t.leaf_coef[lid] is not None:
        yazi += " + egim(" + ", ".join(ad[f] for f in t.leaf_feats[lid]) + ")"
    return yazi


def agaci_yazdir(model, agac=0, sinif=0, derinlik=3):
    """Bir agaci kurallariyla birlikte metin olarak dondurur. Sol dal = kural dogru."""
    t = _agac(model, agac, sinif)
    satirlar = []

    def gez(n, d, on_ek, etiket):
        if t.kind[n] < 0:
            satirlar.append(f"{on_ek}{etiket}{_yaprak(model, t, n, sinif)}")
            return
        if d >= derinlik:
            satirlar.append(f"{on_ek}{etiket}...")
            return
        satirlar.append(f"{on_ek}{etiket}{_kural(model, t, n)} ?")
        alt = on_ek + ("    " if etiket else "")
        gez(t.left[n], d + 1, alt, "evet -> ")
        gez(t.right[n], d + 1, alt, "hayir -> ")

    gez(0, 0, "", "")
    return "\n".join(satirlar)


def bolme_ozeti(model):
    """Butun agaclardaki bolmelerin turlerini ve en sik kullanilan egik kolon ciftlerini sayar."""
    ad = model.processor_.feature_names_
    turler, ciftler = Counter(), Counter()
    for tur_agaclari in model.booster_.trees_:
        for t in tur_agaclari:
            for n, k in enumerate(t.kind):
                if k < 0:
                    continue
                turler[("sayisal", "kategorik", "egik")[k]] += 1
                if k == EGIK:
                    ciftler[tuple(sorted((ad[t.feat[n]], ad[t.feat2[n]])))] += 1
    toplam = sum(turler.values())
    return {"bolme_sayisi": toplam,
            "oranlar": {k: v / toplam for k, v in turler.items()} if toplam else {},
            "en_sik_egik_ciftler": ciftler.most_common(5)}


def _ilk_egik_dugum(t):
    kuyruk = deque([0])
    while kuyruk:
        n = kuyruk.popleft()
        if t.kind[n] == EGIK:
            return n
        if t.kind[n] >= 0:
            kuyruk.extend([t.left[n], t.right[n]])
    return None


def egik_bolmeyi_ciz(model, X, y, agac=None, sinif=0, dugum=None, ax=None):
    """Egik bolmenin iki kolonunu nokta grafiginde, bolme cizgisini de ustunde cizer.

    agac verilmezse egik bolmesi olan ilk agac, dugum verilmezse o agactaki ilk egik bolme seciliyor.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Cizim icin matplotlib lazim: pip install matplotlib") from exc
    if agac is None:
        agac = next((a for a in range(len(model.booster_.trees_))
                     if _ilk_egik_dugum(_agac(model, a, sinif)) is not None), 0)
    t = _agac(model, agac, sinif)
    dugum = _ilk_egik_dugum(t) if dugum is None else dugum
    if dugum is None or t.kind[dugum] != EGIK:
        raise ValueError("Bu agacta egik bolme yok, baska bir agac dene")
    i, j, r, c, op = _egik_kural(model, t, dugum)
    ad = model.processor_.feature_names_
    df = model._frame(X, model.feature_names_in_)
    xi, xj = df.iloc[:, i].to_numpy(float), df.iloc[:, j].to_numpy(float)
    y = np.asarray(y).ravel()
    if ax is None:
        ax = plt.subplots(figsize=(7, 5))[1]
    if getattr(model, "task", "") == "classification":
        hedef = model.classes_[sinif] if len(model.classes_) > 2 else model.classes_[1]
        secili = y == hedef
        ax.scatter(xj[~secili], xi[~secili], s=12, c="0.75", label="diger siniflar")
        ax.scatter(xj[secili], xi[secili], s=12, c="tab:green", label=f"sinif: {hedef}")
    else:
        nokta = ax.scatter(xj, xi, s=12, c=y, cmap="viridis")
        plt.colorbar(nokta, ax=ax, label="hedef")
    xs = np.linspace(np.nanmin(xj), np.nanmax(xj), 50)
    ax.plot(xs, c - r * xs, c="black", lw=2, label=f"{ad[i]} + {r:.3g}*{ad[j]} = {c:.4g}")
    ax.set_xlabel(ad[j])
    ax.set_ylabel(ad[i])
    alt, ust = np.nanmin(xi), np.nanmax(xi)
    ax.set_ylim(alt - 0.05 * (ust - alt), ust + 0.05 * (ust - alt))
    ax.set_title(f"Agac {agac}, dugum {dugum}: egik bolme")
    ax.legend(loc="best", fontsize=8)
    return ax
