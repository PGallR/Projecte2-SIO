"""Models de predicció. Cada model té fit(D) i predict(usuaris, restaurants)."""
import warnings

import numpy as np


class Predictor:
    """Filtratge col·laboratiu item-item amb similitud de Pearson ajustada
    (cosinus sobre valoracions centrades per la mitjana de l'usuari).

    pred(u, i) = mitjana_u + sum_j s(i,j) * (r_uj - mitjana_u) / sum_j |s(i,j)|
    on j recorre els restaurants valorats per u (opcionalment els k més similars).
    """

    def __init__(self, k=None, shrink=0.0, potencia=1.0, agregacio="mitjana"):
        self.agregacio = agregacio  # 'mitjana' ponderada (original) o 'mediana' ponderada
        self.k = k            # nº màxim de veïns (None = tots els valorats per l'usuari)
        self.shrink = shrink  # shrinkage: s = s * n / (n + shrink)
        self.potencia = potencia  # s -> sign(s)*|s|^p: p > 1 dona més pes als veïns més semblants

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
        if self.potencia != 1.0:
            S = np.sign(S) * np.abs(S) ** self.potencia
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

        base = self.mitjana_usuari[usuaris].astype(np.float64)
        if self.agregacio == "mediana":
            # Mediana ponderada: valor (s * desviació) / |s| = sign(s)*desviació amb pes |s|
            vals = np.sign(Si) * Dcu
            w = np.abs(Si)
            ordre = np.argsort(vals, axis=1)
            vals = np.take_along_axis(vals, ordre, axis=1)
            w = np.take_along_axis(w, ordre, axis=1)
            acum = np.cumsum(w, axis=1)
            meitat = acum[:, -1:] / 2.0
            pos = np.minimum((acum < meitat).sum(axis=1), vals.shape[1] - 1)
            ajust = np.where(acum[:, -1] > 0, vals[np.arange(len(pos)), pos], 0.0)
            return np.clip(base + ajust, -10.0, 10.0).astype(np.float32)

        num = (Si * Dcu).sum(axis=1)
        den = np.abs(Si).sum(axis=1)
        ajust = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        return np.clip(base + ajust, -10.0, 10.0).astype(np.float32)

class MitjanaGlobal:
    """Punt 1 de l'enunciat: imputació per valor central (mitjana de totes les valoracions conegudes)."""

    def fit(self, D):
        self.mitjana = float(np.nanmean(D, dtype=np.float64))
        return self

    def predict(self, usuaris, restaurants):
        return np.full(len(usuaris), self.mitjana, dtype=np.float32)


class MitjanesUsuariRestaurant:
    """Punt 2 (versió V1): predicció = w * mitjana_usuari + (1 - w) * mitjana_restaurant."""

    def __init__(self, pes_usuari=0.5):
        self.pes_usuari = pes_usuari

    def fit(self, D):
        conegut = ~np.isnan(D)
        suma_u = np.nansum(D, axis=1, dtype=np.float64)
        suma_i = np.nansum(D, axis=0, dtype=np.float64)
        n_u = conegut.sum(axis=1)
        n_i = conegut.sum(axis=0)
        self.mitjana_global = float(suma_u.sum() / n_u.sum())
        # Si un usuari/restaurant no té cap vot, fem servir la mitjana global
        self.mitjana_usuari = np.where(
            n_u > 0, suma_u / np.maximum(n_u, 1), self.mitjana_global
        ).astype(np.float32)
        self.mitjana_restaurant = np.where(
            n_i > 0, suma_i / np.maximum(n_i, 1), self.mitjana_global
        ).astype(np.float32)
        return self

    def predict(self, usuaris, restaurants):
        p = (
            self.pes_usuari * self.mitjana_usuari[usuaris]
            + (1.0 - self.pes_usuari) * self.mitjana_restaurant[restaurants]
        )
        return np.clip(p, -10.0, 10.0)


class KMeansUsuaris:
    """Punt 4: clustering d'usuaris amb k-means (implementat a mà).

    1. Centrem cada usuari restant-li la seva mitjana: x_uj = r_uj - mitjana_u.
    2. k-means amb distància "emmascarada": per a cada usuari només es comparen
       els restaurants que ha valorat, i es divideix pel nombre de valorats
       (d(u,c) = sum_j m_uj (x_uj - c_j)^2 / n_u). Així els desconeguts no compten.
       Els centroides són la mitjana de les valoracions centrades dels membres
       del clúster, també només sobre valors coneguts.
       Inicialització k-means++ sobre una mostra de 20.000 usuaris.
    3. Predicció: pred(u, i) = mitjana_u + desviació mitjana del clúster de u al restaurant i,
       amb shrinkage: dev = suma / (n + beta), perquè els clústers amb pocs vots a i
       s'acostin a 0 (= mitjana de l'usuari).
    4. Com que k-means depèn de la inicialització, es repeteix amb 'execucions' llavors
       diferents i es fa la mitjana de les prediccions (redueix molt la variància).
    """

    def __init__(self, k=80, beta=5.0, execucions=16, iteracions=30, llavor=0,
                 normalitza=False, agregacio="mitjana"):
        # normalitza: divideix les valoracions centrades per la desviació típica de l'usuari
        # agregacio:  'mitjana' o 'mediana' de les desviacions dels membres del clúster
        self.normalitza = normalitza
        self.agregacio = agregacio
        self.k = k
        self.beta = beta
        self.execucions = execucions
        self.iteracions = iteracions
        self.llavor = llavor

    def fit(self, D):
        M = ~np.isnan(D)
        self.Mf = M.astype(np.float32)
        n_u = M.sum(axis=1)
        mitjana_global = float(np.nanmean(D, dtype=np.float64))
        self.mitjana_usuari = np.where(
            n_u > 0, np.nansum(D, axis=1, dtype=np.float64) / np.maximum(n_u, 1), mitjana_global
        ).astype(np.float32)
        if self.normalitza:
            var_u = np.nansum((D - self.mitjana_usuari[:, None]) ** 2, axis=1, dtype=np.float64) / np.maximum(n_u, 1)
            self.esc_u = np.maximum(np.sqrt(var_u), 1.0).astype(np.float32)
        else:
            self.esc_u = np.ones(D.shape[0], dtype=np.float32)
        self.X = np.where(M, (D - self.mitjana_usuari[:, None]) / self.esc_u[:, None], 0.0).astype(np.float32)
        self.n_u = np.maximum(n_u, 1).astype(np.float32)
        self.x2 = (self.X ** 2).sum(axis=1)

        # Per a cada execució guardem l'etiqueta de cada usuari i les desviacions de cada clúster
        self.resultats = []
        for e in range(self.execucions):
            etiquetes, _ = self._kmeans(np.random.default_rng(self.llavor + e))
            un_hot = self._un_hot(etiquetes)
            vots = un_hot.T @ self.Mf
            if self.agregacio == "mediana":
                desviacio = np.zeros((self.k, D.shape[1]), dtype=np.float32)
                Xn = np.where(M, self.X, np.nan)
                for c in range(self.k):
                    membres = Xn[etiquetes == c]
                    if len(membres):
                        with warnings.catch_warnings():   # restaurant sense cap vot al clúster -> 0
                            warnings.simplefilter("ignore", RuntimeWarning)
                            desviacio[c] = np.nan_to_num(np.nanmedian(membres, axis=0))
                desviacio = desviacio * vots / (vots + self.beta)
            else:
                desviacio = (un_hot.T @ self.X) / (vots + self.beta)
            self.resultats.append((etiquetes, desviacio.astype(np.float32)))
        return self

    def _un_hot(self, etiquetes):
        oh = np.zeros((len(etiquetes), self.k), dtype=np.float32)
        oh[np.arange(len(etiquetes)), etiquetes] = 1.0
        return oh

    def _distancies(self, X, Mf, x2, n_u, C):
        # sum_j m_uj (x_uj - c_j)^2 = sum x^2 - 2 x·c + sum_j m_uj c_j^2  (x ja és 0 on no es coneix)
        return (x2[:, None] - 2.0 * (X @ C.T) + Mf @ (C ** 2).T) / n_u[:, None]

    def _kmeans(self, rng):
        X, Mf = self.X, self.Mf
        n, R = X.shape

        # k-means++ sobre una mostra
        mostra = rng.choice(n, min(n, 20000), replace=False)
        Xs, Ms, x2s, ns = X[mostra], Mf[mostra], self.x2[mostra], self.n_u[mostra]
        C = np.empty((self.k, R), dtype=np.float32)
        C[0] = Xs[rng.integers(len(mostra))]
        dmin = np.full(len(mostra), np.inf, dtype=np.float32)
        for c in range(1, self.k):
            dmin = np.minimum(dmin, self._distancies(Xs, Ms, x2s, ns, C[c - 1:c])[:, 0])
            p = np.maximum(dmin, 0.0)
            C[c] = Xs[rng.choice(len(mostra), p=p / p.sum())]

        # Iteracions de Lloyd
        for it in range(self.iteracions):
            etiquetes = self._distancies(X, Mf, self.x2, self.n_u, C).argmin(axis=1)
            oh = self._un_hot(etiquetes)
            num, den = oh.T @ X, oh.T @ Mf
            C_nou = np.where(den > 0, num / np.maximum(den, 1.0), 0.0).astype(np.float32)
            if np.allclose(C_nou, C, atol=1e-4):
                C = C_nou
                break
            C = C_nou
        return etiquetes, C

    def predict(self, usuaris, restaurants):
        dev = np.mean([d[e[usuaris], restaurants] for e, d in self.resultats], axis=0)
        return np.clip(self.mitjana_usuari[usuaris] + self.esc_u[usuaris] * dev, -10.0, 10.0).astype(np.float32)


class FunkSVD:
    """Punt 5: factorització de matrius (Funk-SVD amb biaixos), implementada a mà.

    pred(u, i) = mu + b_u + b_i + p_u · q_i
      mu  = mitjana global, b_u / b_i = biaix de l'usuari / del restaurant,
      p_u, q_i = vectors latents de dimensió f.

    Entrenament per descens de gradient sobre TOTA la matriu alhora (la matriu
    és densa, 73k x 100, i cap en memòria amb float32): l'error es calcula només on
    coneixem la valoració (màscara). L'optimitzador és Adam.

    Pèrdua: per defecte 'l1' (error absolut), perquè el MAE és exactament la mètrica
    que s'avalua; el gradient de |e| és sign(e). Amb 'l2' (error quadràtic, el Funk-SVD
    clàssic) el MAE surt pitjor. Els gradients de cada usuari/restaurant es divideixen
    pel seu nombre de valoracions, i 'lam' és la regularització L2 dels paràmetres.
    """

    def __init__(self, factors=40, lam=0.1, lr=0.01, epoques=300, perdua="l1", llavor=0,
                 decaiment=False, normalitza=False, pes_escala=True):
        # decaiment:  el pas d'aprenentatge baixa fins a 0 seguint un cosinus (convergeix més fi)
        # normalitza: cada usuari es passa a (r - mitjana_u) / desviacio_u abans de factoritzar
        # pes_escala: amb normalitza, l'error de cada usuari es multiplica per desviacio_u perquè
        #             la pèrdua continuï sent el MAE en l'escala original
        self.decaiment = decaiment
        self.normalitza = normalitza
        self.pes_escala = pes_escala
        self.factors = factors
        self.lam = lam
        self.lr = lr
        self.epoques = epoques
        self.perdua = perdua
        self.llavor = llavor

    def fit(self, D):
        rng = np.random.default_rng(self.llavor)
        M = ~np.isnan(D)
        Mf = M.astype(np.float32)
        n_usuaris, n_rest = D.shape
        n_u = np.maximum(M.sum(axis=1), 1)
        mitjana_u = (np.nansum(D, axis=1, dtype=np.float64) / n_u).astype(np.float32)
        if self.normalitza:
            # desviació típica de cada usuari (amb un mínim perquè no divideixi per ~0)
            var_u = np.nansum((D - mitjana_u[:, None]) ** 2, axis=1, dtype=np.float64) / n_u
            self.esc_u = np.maximum(np.sqrt(var_u), 1.0).astype(np.float32)
            self.desp_u = mitjana_u
        else:
            self.esc_u = np.ones(n_usuaris, dtype=np.float32)
            self.desp_u = np.zeros(n_usuaris, dtype=np.float32)
        R = np.where(M, (D - self.desp_u[:, None]) / self.esc_u[:, None], 0.0).astype(np.float32)
        pes = self.esc_u[:, None] if (self.normalitza and self.pes_escala) else np.float32(1.0)
        self.mu = np.float32(R.sum(dtype=np.float64) / Mf.sum())

        P = (rng.standard_normal((n_usuaris, self.factors)) * 0.1).astype(np.float32)
        Q = (rng.standard_normal((n_rest, self.factors)) * 0.1).astype(np.float32)
        bu = np.zeros(n_usuaris, dtype=np.float32)
        bi = np.zeros(n_rest, dtype=np.float32)
        params = [P, Q, bu, bi]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1, b2, eps = 0.9, 0.999, 1e-8
        nu = np.maximum(Mf.sum(axis=1, keepdims=True), 1.0)    # (U,1)
        ni = np.maximum(Mf.sum(axis=0, keepdims=True).T, 1.0)  # (R,1)

        for t in range(1, self.epoques + 1):
            E = (R - (self.mu + bu[:, None] + bi[None, :] + P @ Q.T)) * Mf  # error on coneixem
            if self.perdua == "l1":
                E = np.sign(E)                                              # ja és 0 on no coneixem
            E = E * pes
            lr = self.lr * 0.5 * (1 + np.cos(np.pi * t / self.epoques)) if self.decaiment else self.lr
            grads = [
                -(E @ Q) / nu + self.lam * P,
                -(E.T @ P) / ni + self.lam * Q,
                -E.sum(axis=1) / nu[:, 0] + self.lam * bu,
                -E.sum(axis=0) / ni[:, 0] + self.lam * bi,
            ]
            for k, (p, g) in enumerate(zip(params, grads)):
                m[k] = b1 * m[k] + (1 - b1) * g
                v[k] = b2 * v[k] + (1 - b2) * g * g
                p -= lr * (m[k] / (1 - b1 ** t)) / (np.sqrt(v[k] / (1 - b2 ** t)) + eps)

        self.P, self.Q, self.bu, self.bi = P, Q, bu, bi
        return self

    def predict(self, usuaris, restaurants):
        p = (self.mu + self.bu[usuaris] + self.bi[restaurants]
             + (self.P[usuaris] * self.Q[restaurants]).sum(axis=1))
        p = self.desp_u[usuaris] + self.esc_u[usuaris] * p   # desfà la normalització (si no n'hi ha, no fa res)
        return np.clip(p, -10.0, 10.0).astype(np.float32)
