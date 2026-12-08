"""Registre de tots els experiments per buscar el MAE més baix.

Cada prova:
  1. s'entrena sense 40.000 valoracions conegudes de D (les mateixes que validacio.py)
     i es mesura el MAE de VALIDACIÓ sobre aquestes  -> és el que fem servir per decidir;
  2. opcionalment, es torna a entrenar amb D sencer i es mesura el MAE de TEST
     amb target_recommendations.csv                   -> només informatiu, per a l'informe.
Les prediccions es guarden a Resultats/prediccions/ (per poder fer híbrids sense
reentrenar) i cada prova afegeix una fila a Resultats/registre_experiments.csv.

Execució (des de l'arrel del repositori):  python Codi/experiments.py <fase>
"""
import csv
import datetime
import sys
import time
from pathlib import Path

import numpy as np

from carrega import carrega_matriu, carrega_parelles
from avaluacio import mae

ARREL = Path(__file__).resolve().parent.parent
DADES = ARREL / "ConjuntDades_P2"
DIR_PRED = ARREL / "Resultats" / "prediccions"
REGISTRE = ARREL / "Resultats" / "registre_experiments.csv"


class Context:
    def __init__(self):
        self.D, idx_u, idx_r = carrega_matriu(DADES / "recommendation_dataset.csv")
        self.tu, self.ti, _ = carrega_parelles(DADES / "template.csv", idx_u, idx_r)
        _, _, self.ty = carrega_parelles(DADES / "target_recommendations.csv", idx_u, idx_r)
        # Validació: 40.000 valoracions conegudes amagades (mateixa llavor que validacio.py)
        rng = np.random.default_rng(0)
        fu, fi = np.nonzero(~np.isnan(self.D))
        tria = rng.choice(len(fu), 40000, replace=False)
        self.vu, self.vi = fu[tria], fi[tria]
        self.vy = self.D[self.vu, self.vi].copy()
        self.Dv = self.D.copy()
        self.Dv[self.vu, self.vi] = np.nan
        DIR_PRED.mkdir(parents=True, exist_ok=True)

    def prova(self, nom, fabrica, descripcio, test=False):
        """fabrica() ha de retornar un model nou amb fit(D) i predict(u, i)."""
        t0 = time.time()
        pv = fabrica().fit(self.Dv).predict(self.vu, self.vi).astype(np.float32)
        np.save(DIR_PRED / f"{nom}_val.npy", pv)
        mae_val = mae(self.vy, pv)
        mae_test = ""
        if test:
            pt = fabrica().fit(self.D).predict(self.tu, self.ti).astype(np.float32)
            np.save(DIR_PRED / f"{nom}_test.npy", pt)
            mae_test = f"{mae(self.ty, pt):.3f}"
        segons = time.time() - t0
        self.registra(nom, descripcio, mae_val, mae_test, segons)
        return mae_val

    def registra(self, nom, descripcio, mae_val, mae_test, segons):
        nou = not REGISTRE.exists()
        with open(REGISTRE, "a", newline="") as f:
            w = csv.writer(f, delimiter=";")
            if nou:
                w.writerow(["data", "nom", "descripcio", "mae_validacio", "mae_test", "segons"])
            w.writerow([datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), nom, descripcio,
                        f"{mae_val:.4f}", mae_test, f"{segons:.0f}"])
        print(f"{nom:28s} val={mae_val:.4f} test={mae_test or '-':>5s} ({segons:.0f} s)  {descripcio}",
              flush=True)


if __name__ == "__main__":
    import fases
    ctx = Context()
    for fase in sys.argv[1:]:
        getattr(fases, fase)(ctx)
