"""Models de predicció. Cada model té fit(D) i predict(usuaris, restaurants)."""
import numpy as np


class Predictor:
    """Filtratge col·laboratiu item-item amb similitud de Pearson ajustada
    (cosinus sobre valoracions centrades per la mitjana de l'usuari).

    pred(u, i) = mitjana_u + sum_j s(i,j) * (r_uj - mitjana_u) / sum_j |s(i,j)|
    on j recorre els restaurants valorats per u (opcionalment els k més similars).
    """

    def __init__(self, k=None, shrink=0.0):
        self.k = k            # nº màxim de veïns (None = tots els valorats per l'usuari)
        self.shrink = shrink  # shrinkage: s = s * n / (n + shrink)

    def fit(self, D):
        M = ~np.isnan(D)                                   # màscara de valors coneguts
        n_u = M.sum(axis=1)

        self.mitjana_global = float(np.nansum(D, dtype=np.float64) / M.sum())
        suma_u = np.nansum(D, axis=1, dtype=np.float64)
        self.mitjana_usuari = np.where(
            n_u > 0, suma_u / np.maximum(n_u, 1), self.mitjana_global
        ).astype(np.float32)

        # Valoracions centrades; els desconeguts valen 0 (així no aporten res als productes)
        Dc = np.where(M, D - self.mitjana_usuari[:, None], 0.0).astype(np.float64)
        Mf = M.astype(np.float64)
        self.M = M
        self.Dc = Dc

        # Matriu de similituds restaurant-restaurant (només usuaris que han valorat tots dos)
        num = Dc.T @ Dc                                    # sum a*b
        sq_i = (Dc ** 2).T @ Mf                            # sum a^2 sobre usuaris amb i i j
        den = np.sqrt(sq_i) * np.sqrt(sq_i.T)
        co = Mf.T @ Mf                                     # nº usuaris en comú

        with np.errstate(divide="ignore", invalid="ignore"):
            S = np.where(den > 0, num / den, 0.0)
        if self.shrink > 0:
            S = S * co / (co + self.shrink)
        np.fill_diagonal(S, 0.0)                           # un restaurant no és veí de si mateix
        self.S = S
        return self

    def predict(self, usuaris, restaurants):
        Dcu = self.Dc[usuaris]                             # (n, R) valoracions centrades de l'usuari
        Mu = self.M[usuaris].astype(np.float64)            # (n, R) què ha valorat
        Si = self.S[restaurants] * Mu                      # similituds només amb restaurants valorats

        if self.k is not None and self.k < Si.shape[1]:
            # Ens quedem amb els k veïns de major |similitud|
            idx = np.argpartition(-np.abs(Si), self.k - 1, axis=1)[:, self.k:]
            np.put_along_axis(Si, idx, 0.0, axis=1)

        num = (Si * Dcu).sum(axis=1)
        den = np.abs(Si).sum(axis=1)

        base = self.mitjana_usuari[usuaris].astype(np.float64)
        ajust = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        return np.clip(base + ajust, -10.0, 10.0).astype(np.float32)