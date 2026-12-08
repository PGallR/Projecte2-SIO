"""Fases d'experiments (s'executen amb: python Codi/experiments.py <fase>)."""
from model import Predictor, MitjanaGlobal, MitjanesUsuariRestaurant, KMeansUsuaris, FunkSVD


def f0_base(ctx):
    """Models ja fets (V1, V2, V3) amb els paràmetres que teníem."""
    ctx.prova("global", MitjanaGlobal, "Punt 1: mitjana global", test=True)
    ctx.prova("mitjanes_w0.5", lambda: MitjanesUsuariRestaurant(0.5), "Punt 2: 0.5*usuari + 0.5*restaurant (V1)", test=True)
    ctx.prova("mitjanes_w1.0", lambda: MitjanesUsuariRestaurant(1.0), "Punt 2: només mitjana de l'usuari", test=True)
    ctx.prova("knn_tots", lambda: Predictor(), "Punt 3: k-NN item-item, tots els veïns, sense shrink (V2)", test=True)
    ctx.prova("kmeans_K80_x16", lambda: KMeansUsuaris(k=80, execucions=16), "Punt 4: k-means K=80, 16 execucions (V3)", test=True)
    ctx.prova("svd_f40_l1", lambda: FunkSVD(factors=40, lam=0.1), "Punt 5: Funk-SVD f=40 lam=0.1 L1 (V3)", test=True)


def f1_knn(ctx):
    """Ajust del k-NN item-item: nombre de veïns k i shrinkage."""
    for k in [10, 20, 30, 50]:
        for s in [0, 50, 200]:
            ctx.prova(f"knn_k{k}_s{s}", lambda k=k, s=s: Predictor(k=k, shrink=s),
                      f"k-NN item-item k={k} shrink={s}")


def f2_svd_variants(ctx):
    """Funk-SVD: decaïment del pas i normalització per usuari (f=40, lam=0.1, L1)."""
    ctx.prova("svd_f40_decai", lambda: FunkSVD(decaiment=True), "Funk-SVD + decaïment cosinus del pas")
    ctx.prova("svd_f40_norm", lambda: FunkSVD(normalitza=True), "Funk-SVD + normalització per usuari (pèrdua ponderada)")
    ctx.prova("svd_f40_norm_sp", lambda: FunkSVD(normalitza=True, pes_escala=False),
              "Funk-SVD + normalització per usuari (pèrdua sense ponderar)")
    ctx.prova("svd_f40_norm_decai", lambda: FunkSVD(normalitza=True, decaiment=True),
              "Funk-SVD + normalització + decaïment")


def f3_svd_norm_grid(ctx):
    """Reajust de lam i factors per al Funk-SVD normalitzat (pèrdua sense ponderar)."""
    for f, lam in [(40, 0.05), (40, 0.15), (40, 0.2), (20, 0.1), (80, 0.1), (80, 0.15)]:
        ctx.prova(f"svd_norm_f{f}_lam{lam}", lambda f=f, lam=lam: FunkSVD(factors=f, lam=lam, normalitza=True, pes_escala=False),
                  f"Funk-SVD normalitzat f={f} lam={lam}")
    ctx.prova("svd_norm_f40_decai", lambda: FunkSVD(normalitza=True, pes_escala=False, decaiment=True),
              "Funk-SVD normalitzat f=40 lam=0.1 + decaïment")


def f4_svd_norm_fi(ctx):
    """λ és molt sensible: graella fina al voltant de 0.1, amb f=80 i f=120."""
    for f in [80, 120]:
        for lam in [0.08, 0.09, 0.11, 0.12]:
            ctx.prova(f"svd_norm_f{f}_lam{lam}", lambda f=f, lam=lam: FunkSVD(factors=f, lam=lam, normalitza=True, pes_escala=False),
                      f"Funk-SVD normalitzat f={f} lam={lam}")
    ctx.prova("svd_norm_f120_lam0.1", lambda: FunkSVD(factors=120, lam=0.1, normalitza=True, pes_escala=False),
              "Funk-SVD normalitzat f=120 lam=0.1")


def f5_knn_kmeans_variants(ctx):
    """k-NN: potència de la similitud. k-means: normalització per usuari i mediana."""
    for k, p in [(20, 2), (30, 2), (50, 2), (30, 3), (50, 3)]:
        ctx.prova(f"knn_k{k}_p{p}", lambda k=k, p=p: Predictor(k=k, potencia=p), f"k-NN item-item k={k} potència={p}")
    ctx.prova("kmeans_K80_x8_mitj", lambda: KMeansUsuaris(k=80, execucions=8), "k-means K=80, 8 exec. (referència)")
    ctx.prova("kmeans_K80_x8_norm", lambda: KMeansUsuaris(k=80, execucions=8, normalitza=True),
              "k-means K=80, 8 exec., normalitzat")
    ctx.prova("kmeans_K80_x8_med", lambda: KMeansUsuaris(k=80, execucions=8, agregacio="mediana"),
              "k-means K=80, 8 exec., mediana")
    ctx.prova("kmeans_K80_x8_norm_med", lambda: KMeansUsuaris(k=80, execucions=8, normalitza=True, agregacio="mediana"),
              "k-means K=80, 8 exec., normalitzat + mediana")


def f6_knn_mediana_kmeans_grid(ctx):
    """k-NN amb mediana ponderada; k-means normalitzat + mediana amb diferents K i execucions."""
    for k, p in [(30, 1), (30, 3), (50, 3), (99, 3), (50, 4)]:
        ctx.prova(f"knn_med_k{k}_p{p}", lambda k=k, p=p: Predictor(k=k, potencia=p, agregacio="mediana"),
                  f"k-NN item-item mediana ponderada k={k} potència={p}")
    for K in [40, 150]:
        ctx.prova(f"kmeans_K{K}_x8_norm_med", lambda K=K: KMeansUsuaris(k=K, execucions=8, normalitza=True, agregacio="mediana"),
                  f"k-means K={K}, 8 exec., normalitzat + mediana")


def f7_kmeans_K_gran(ctx):
    """k-means normalitzat + mediana amb més clústers."""
    for K in [250, 400]:
        ctx.prova(f"kmeans_K{K}_x8_norm_med", lambda K=K: KMeansUsuaris(k=K, execucions=8, normalitza=True, agregacio="mediana"),
                  f"k-means K={K}, 8 exec., normalitzat + mediana")


def f8_diversitat(ctx):
    """Models pensats per a l'híbrid: varien el tipus d'error (L2, molt regularitzats, altres llavors)."""
    ctx.prova("svd_norm_f40_lam0.3", lambda: FunkSVD(factors=40, lam=0.3, normalitza=True, pes_escala=False),
              "Funk-SVD normalitzat f=40 lam=0.3 (molt regularitzat)")
    ctx.prova("svd_norm_f20_lam0.2", lambda: FunkSVD(factors=20, lam=0.2, normalitza=True, pes_escala=False),
              "Funk-SVD normalitzat f=20 lam=0.2")
    ctx.prova("svd_norm_l2_f40_lam0.2", lambda: FunkSVD(factors=40, lam=0.2, perdua="l2", normalitza=True, pes_escala=False),
              "Funk-SVD normalitzat amb pèrdua L2, f=40 lam=0.2")
    ctx.prova("svd_l2_f20_lam0.2", lambda: FunkSVD(factors=20, lam=0.2, perdua="l2"), "Funk-SVD clàssic (L2) f=20 lam=0.2")
    ctx.prova("svd_norm_f80_lam0.1_ll1", lambda: FunkSVD(factors=80, lam=0.1, normalitza=True, pes_escala=False, llavor=1),
              "Funk-SVD normalitzat f=80 lam=0.1, llavor 1")
    ctx.prova("kmeans_K250_x8_norm_mitj", lambda: KMeansUsuaris(k=250, execucions=8, normalitza=True),
              "k-means K=250, 8 exec., normalitzat + mitjana")
