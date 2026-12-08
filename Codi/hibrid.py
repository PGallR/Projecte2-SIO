"""Punt 6: model híbrid = combinació lineal de les prediccions de diversos models.

pred_híbrid = w0 + w1 * pred_model1 + w2 * pred_model2 + ...

Els pesos w es trien minimitzant el MAE sobre el conjunt de VALIDACIÓ (40.000 valoracions
conegudes amagades). És una regressió L1 (mínima desviació absoluta), resolta amb
IRLS (Iteratively Reweighted Least Squares): es repeteix una regressió per mínims
quadrats ponderada amb pesos 1 / |residu|, que convergeix a la solució de mínim MAE.

Per comprovar que els pesos no sobreajusten la validació, es fa validació creuada
de 2 particions: s'aprenen amb una meitat i s'avaluen amb l'altra (i al revés).
"""
import numpy as np


def regressio_l1(X, y, iteracions=100, eps=1e-3):
    """Retorna w tal que mean|y - X w| és mínim (X ja inclou una columna d'uns)."""
    reg = 1e-6 * len(y) * np.eye(X.shape[1])   # petita regularització per si dos models són gairebé iguals
    w = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(iteracions):
        r = np.abs(y - X @ w)
        pes = 1.0 / np.maximum(r, eps)
        Xw = X * pes[:, None]
        w_nou = np.linalg.solve(X.T @ Xw + reg, Xw.T @ y)
        if np.max(np.abs(w_nou - w)) < 1e-7:
            return w_nou
        w = w_nou
    return w


def matriu(prediccions):
    """Apila les prediccions (llista de vectors) i hi afegeix la columna d'uns del terme independent."""
    P = np.column_stack([np.asarray(p, dtype=np.float64) for p in prediccions])
    return np.column_stack([np.ones(len(P)), P])


def combina(w, prediccions):
    return np.clip(matriu(prediccions) @ w, -10.0, 10.0).astype(np.float32)


def validacio_creuada(prediccions_val, y, llavor=0):
    """MAE mitjà quan els pesos s'aprenen amb una meitat i s'avaluen amb l'altra."""
    X = matriu(prediccions_val)
    rng = np.random.default_rng(llavor)
    ordre = rng.permutation(len(y))
    a, b = ordre[: len(y) // 2], ordre[len(y) // 2:]
    errors = []
    for apren, aval in [(a, b), (b, a)]:
        w = regressio_l1(X[apren], y[apren])
        errors.append(np.mean(np.abs(y[aval] - np.clip(X[aval] @ w, -10, 10))))
    return float(np.mean(errors))
