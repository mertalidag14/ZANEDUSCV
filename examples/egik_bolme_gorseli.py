"""ZANEDUSCV'nin egik bolmelerini yazdirip ciziyor."""
import matplotlib.pyplot as plt

from zaneduscv import ZANEDUSCVClassifier
from zaneduscv.datasets import make_diagonal

X, y = make_diagonal(n_samples=1500, random_state=0)
model = ZANEDUSCVClassifier(random_state=0).fit(X, y)
print(model.agaci_yazdir(agac=0, derinlik=3))
print(model.bolme_ozeti())
model.egik_bolmeyi_ciz(X, y)
plt.savefig("egik_bolme.png", dpi=150, bbox_inches="tight")
