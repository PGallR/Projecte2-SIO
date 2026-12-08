"""Model final: híbrid de 10 models (punt 6). Genera Resultats/resultats.csv.

Per a cada model de la llista:
  - prediccions de VALIDACIÓ: entrenat sense les 40.000 valoracions amagades de D;
  - prediccions de TEST: entrenat amb D sencer, sobre les cel·les de template.csv.
Els pesos de la combinació s'aprenen amb la validació (regressió L1, vegeu hibrid.py)
i s'apliquen a les prediccions de test. Les prediccions ja calculades a
Resultats/prediccions/ es reaprofiten; si s'esborra la carpeta, es recalcula tot (~25 min).

Execució (des de l'arrel del repositori):  python Codi/final.py
"""
import numpy as np

from avaluacio import mae
from carrega import escriu_resultats
from experiments import Context, DIR_PRED, ARREL, DADES
from hibrid import regressio_l1, matriu, combina, validacio_creuada
from model import Predictor, KMeansUsuaris, FunkSVD

# Models triats per la selecció pas a pas (seleccio_hibrid.py)
MODELS = {
    "svd_norm_f120_lam0.09": lambda: FunkSVD(factors=120, lam=0.09, normalitza=True, pes_escala=False),
    "svd_norm_l2_f40_lam0.2": lambda: FunkSVD(factors=40, lam=0.2, perdua="l2", normalitza=True, pes_escala=False),
    "kmeans_K250_x8_norm_med": lambda: KMeansUsuaris(k=250, execucions=8, normalitza=True, agregacio="mediana"),
    "kmeans_K400_x8_norm_med": lambda: KMeansUsuaris(k=400, execucions=8, normalitza=True, agregacio="mediana"),
    "svd_f40_norm": lambda: FunkSVD(normalitza=True),
    "knn_k50_s0": lambda: Predictor(k=50, shrink=0),
    "knn_med_k99_p3": lambda: Predictor(k=99, potencia=3, agregacio="mediana"),
    "svd_l2_f20_lam0.2": lambda: FunkSVD(factors=20, lam=0.2, perdua="l2"),
    "svd_norm_f120_lam0.08": lambda: FunkSVD(factors=120, lam=0.08, normalitza=True, pes_escala=False),
    "svd_norm_f80_lam0.11": lambda: FunkSVD(factors=80, lam=0.11, normalitza=True, pes_escala=False),
}


def prediccions(ctx, nom, fabrica, tipus):
    fitxer = DIR_PRED / f"{nom}_{tipus}.npy"
    if not fitxer.exists():
        print(f"  entrenant {nom} ({tipus})...", flush=True)
        if tipus == "val":
            p = fabrica().fit(ctx.Dv).predict(ctx.vu, ctx.vi)
        else:
            p = fabrica().fit(ctx.D).predict(ctx.tu, ctx.ti)
        np.save(fitxer, p.astype(np.float32))
    return np.load(fitxer)


def main():
    ctx = Context()
    noms = list(MODELS)
    val = [prediccions(ctx, n, MODELS[n], "val") for n in noms]
    test = [prediccions(ctx, n, MODELS[n], "test") for n in noms]

    w = regressio_l1(matriu(val), ctx.vy)
    print("\nPesos de l'híbrid:")
    print(f"  {'terme independent':26s} {w[0]:+.4f}")
    for n, wi, pv, pt in zip(noms, w[1:], val, test):
        print(f"  {n:26s} {wi:+.4f}   (sol: val {mae(ctx.vy, pv):.3f}, test {mae(ctx.ty, pt):.3f})")

    cv = validacio_creuada(val, ctx.vy)
    p_val = combina(w, val)
    p_test = combina(w, test)
    mae_test = mae(ctx.ty, p_test)
    print(f"\nHíbrid: validació creuada {cv:.4f} | validació (pesos apresos amb tota) {mae(ctx.vy, p_val):.4f} "
          f"| TEST {mae_test:.4f}")

    sortida = ARREL / "Resultats" / "resultats.csv"
    escriu_resultats(DADES / "template.csv", p_test, sortida)
    ctx.registra("hibrid_final_10_models", "Punt 6: híbrid lineal (regressió L1) dels 10 models de final.py",
                 cv, f"{mae_test:.3f}", 0)
    print(f"Escrit {sortida}")


if __name__ == "__main__":
    main()
