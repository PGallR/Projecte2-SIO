"""Selecció pas a pas (forward selection) dels models de l'híbrid.

Comença sense cap model i, a cada pas, afegeix el que més baixa el MAE de validació
creuada (pesos apresos amb una meitat de la validació, avaluats amb l'altra).
S'atura quan cap model millora més de 0.0005.
Execució: python Codi/seleccio_hibrid.py
"""
import numpy as np

from experiments import Context, DIR_PRED
from hibrid import validacio_creuada


def main():
    ctx = Context()
    noms = sorted(p.name[:-8] for p in DIR_PRED.glob("*_val.npy"))
    P = {n: np.load(DIR_PRED / f"{n}_val.npy") for n in noms}
    P = {n: p for n, p in P.items() if np.isfinite(p).all()}
    triats, millor = [], np.inf
    while True:
        candidats = [(validacio_creuada([P[m] for m in triats + [n]], ctx.vy), n) for n in P if n not in triats]
        if not candidats:
            break
        cv, n = min(candidats)
        if cv > millor - 0.0005:
            break
        triats.append(n)
        millor = cv
        print(f"+ {n:30s} CV = {cv:.4f}", flush=True)
    print("Triats:", triats)


if __name__ == "__main__":
    main()
