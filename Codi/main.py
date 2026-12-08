"""Execució (des de l'arrel del repositori):  python Codi/main.py --model svd
Models:
  global   -> imputació per la mitjana global (punt 1)
  mitjanes -> mitjanes usuari/restaurant (punt 2, V1)       opcions: --pes_usuari
  knn      -> k-NN item-item amb Pearson ajustat (punt 3, V2) opcions: --k --shrink
  kmeans   -> clustering d'usuaris amb k-means (punt 4)      opcions: --clusters --beta --execucions
  svd      -> factorització de matrius Funk-SVD (punt 5)      opcions: --factors --lam --epoques --perdua
Sortida per defecte: Resultats/resultats_<model>.csv
El resultat final (híbrid de 10 models, MAE 2.989) es genera amb:  python Codi/final.py"""
import argparse
import time
from pathlib import Path

import numpy as np

from carrega import carrega_matriu, carrega_parelles, escriu_resultats
from model import Predictor, MitjanaGlobal, MitjanesUsuariRestaurant, KMeansUsuaris, FunkSVD
from avaluacio import mae

ARREL = Path(__file__).resolve().parent.parent  # carpeta P2/


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dades", default=ARREL / "ConjuntDades_P2" / "recommendation_dataset.csv")
    ap.add_argument("--template", default=ARREL / "ConjuntDades_P2" / "template.csv")
    ap.add_argument("--target", default=ARREL / "ConjuntDades_P2" / "target_recommendations.csv")
    ap.add_argument("--sortida", default=None)
    ap.add_argument("--model", choices=["global", "mitjanes", "knn", "kmeans", "svd"], default="svd")
    # mitjanes
    ap.add_argument("--pes_usuari", type=float, default=0.5)
    # knn
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--shrink", type=float, default=0.0)
    # kmeans
    ap.add_argument("--clusters", type=int, default=80)
    ap.add_argument("--beta", type=float, default=5.0)
    ap.add_argument("--execucions", type=int, default=16)
    # svd
    ap.add_argument("--factors", type=int, default=40)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--epoques", type=int, default=300)
    ap.add_argument("--perdua", choices=["l1", "l2"], default="l1")
    ap.add_argument("--llavor", type=int, default=0)
    args = ap.parse_args()

    D, idx_u, idx_r = carrega_matriu(args.dades)
    print(f"Matriu: {D.shape}, densitat = {np.mean(~np.isnan(D)):.3f}")

    usuaris, restaurants, _ = carrega_parelles(args.template, idx_u, idx_r)

    frac_nan = np.mean(np.isnan(D[usuaris, restaurants]))
    print(f"Cel·les a predir que són NaN a D: {frac_nan:.3f} (hauria de ser 1.000)")

    if args.model == "global":
        model = MitjanaGlobal()
    elif args.model == "mitjanes":
        model = MitjanesUsuariRestaurant(pes_usuari=args.pes_usuari)
    elif args.model == "knn":
        model = Predictor(k=args.k, shrink=args.shrink)
    elif args.model == "kmeans":
        model = KMeansUsuaris(k=args.clusters, beta=args.beta, execucions=args.execucions, llavor=args.llavor)
    else:
        model = FunkSVD(factors=args.factors, lam=args.lam, lr=args.lr, epoques=args.epoques,
                        perdua=args.perdua, llavor=args.llavor)
    t0 = time.time()
    model.fit(D)
    print(f"Model '{args.model}' entrenat en {time.time() - t0:.1f} s")
    prediccions = model.predict(usuaris, restaurants)

    target = Path(args.target)
    if target.exists():
        _, _, reals = carrega_parelles(target, idx_u, idx_r)
        print(f"MAE = {mae(reals, prediccions):.3f}")

    sortida = Path(args.sortida) if args.sortida else ARREL / "Resultats" / f"resultats_{args.model}.csv"
    sortida.parent.mkdir(parents=True, exist_ok=True)
    escriu_resultats(args.template, prediccions, sortida)
    print(f"Escrit {sortida}")


if __name__ == "__main__":
    main()