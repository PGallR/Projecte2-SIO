"""Selecció d'hiperparàmetres amb un conjunt de validació propi.

Amaguem 40.000 valoracions CONEGUDES de D (mateixa mida que el test), entrenem
sense elles i mesurem el MAE sobre aquestes. Així triem els paràmetres sense
mirar target_recommendations.csv.

Execució (des de l'arrel del repositori):  python Codi/validacio.py [kmeans|svd]
"""
import sys
import time
from pathlib import Path

import numpy as np

from carrega import carrega_matriu
from model import KMeansUsuaris, FunkSVD
from avaluacio import mae

ARREL = Path(__file__).resolve().parent.parent

GRAELLES = {
    "kmeans": [
        dict(k=20, execucions=1), dict(k=40, execucions=1), dict(k=80, execucions=1),
        dict(k=40, execucions=8), dict(k=80, execucions=8), dict(k=80, execucions=16),
    ],
    "svd": [
        dict(factors=20, lam=0.05, perdua="l2"), dict(factors=20, lam=0.2, perdua="l2"),
        dict(factors=20, lam=0.1, perdua="l1"), dict(factors=40, lam=0.05, perdua="l1"),
        dict(factors=40, lam=0.1, perdua="l1"), dict(factors=40, lam=0.15, perdua="l1"),
    ],
}


def main():
    quins = sys.argv[1:] or ["kmeans", "svd"]
    D, _, _ = carrega_matriu(ARREL / "ConjuntDades_P2" / "recommendation_dataset.csv")

    rng = np.random.default_rng(0)
    fu, fi = np.nonzero(~np.isnan(D))
    tria = rng.choice(len(fu), 40000, replace=False)
    vu, vi = fu[tria], fi[tria]
    reals = D[vu, vi].copy()
    D[vu, vi] = np.nan

    for nom in quins:
        classe = KMeansUsuaris if nom == "kmeans" else FunkSVD
        for params in GRAELLES[nom]:
            t0 = time.time()
            pred = classe(**params).fit(D).predict(vu, vi)
            print(f"{nom:6s} {params}  MAE validació = {mae(reals, pred):.3f}  ({time.time() - t0:.0f} s)",
                  flush=True)


if __name__ == "__main__":
    main()
