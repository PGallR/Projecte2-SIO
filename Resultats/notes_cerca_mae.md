# Cerca del MAE més baix: tots els passos (notes per a l'informe)

**Resultat final: MAE = 2.989** (`Resultats/resultats.csv`, comprovat amb `compute_mae.py`).
El model és un híbrid lineal de 10 models (punt 6 de l'enunciat) generat amb `python Codi/final.py`.

Totes les proves, amb data, descripció, MAE de validació i MAE de test, són a
`Resultats/registre_experiments.csv`. Cada prova es pot repetir amb
`python Codi/experiments.py <fase>`; les fases són a `Codi/fases.py`.

## Mètode experimental

- **Validació pròpia.** Amaguem 40.000 valoracions conegudes de D, la mateixa mida que el test, amb llavor 0. Els models s'entrenen sense aquestes valoracions i el seu MAE sobre elles és el **MAE de validació**. **Totes les decisions s'han pres amb aquest MAE, mai amb el target.**
- **MAE de test.** El calculem, contra `target_recommendations.csv`, només per als models finals i per als de les versions V1–V3, i és informatiu. Per al test, cada model es torna a entrenar amb D sencer.
- **Coherència entre els dos.** El MAE de validació i el de test coincideixen gairebé sempre a ±0.01, per exemple 2.9887 de validació i 2.989 de test a l'híbrid final. Això indica que no hem sobreajustat.

## Evolució del millor MAE

| Pas | Què canvia | MAE test |
| --- | --- | --- |
| Punt 1 | Mitjana global | 4.430 |
| V1 (punt 2) | 0.5·mitjana usuari + 0.5·mitjana restaurant | 3.813 |
| V2 (punt 3) | k-NN item-item, Pearson ajustat | 3.290 |
| V3 (punt 4) | k-means K=80, 16 execucions | 3.164 |
| V3 (punt 5) | Funk-SVD f=40, λ=0.1, **pèrdua L1** | 3.096 |
| V4 | Funk-SVD amb **normalització per usuari**, f=80, λ=0.11 | 3.076 |
| V4 | k-means **normalitzat + mediana**, K=250 | 3.109 |
| **V4 (punt 6)** | **Híbrid lineal de 10 models, pesos per regressió L1** | **2.989** |

## 1. k-NN item-item (punt 3, ajust)

| Prova | MAE validació |
| --- | --- |
| Tots els veïns (V2) | 3.289 |
| k = 10 / 20 / 30 / 50 | 3.283 / **3.256** / 3.257 / 3.273 |
| shrink = 0 / 50 / 200 | Gairebé idèntic: cada parell de restaurants té milers d'usuaris en comú, i el shrinkage no hi fa res. |
| Similitud elevada a p = 2 / 3 (s → sign(s)·\|s\|^p) | 3.240 / **3.233** (k=50, p=3). Dona més pes als veïns més semblants. |
| Mediana ponderada en lloc de mitjana ponderada | 3.246 en el millor cas, no millora. |

**Conclusió.** El k-NN item-item té un sostre de ~3.23, però al final aporta diversitat a l'híbrid.

## 2. Funk-SVD (punt 5, millores)

| Prova | MAE validació |
| --- | --- |
| V3: f=40, λ=0.1, L1 | 3.102 |
| Amb decaïment cosinus del pas d'aprenentatge | 3.119, no millora |
| **Normalització per usuari**: (r − mitjana_u) / desviació_u, factoritzar i desfer | **3.075** |
| Normalització amb pèrdua ponderada per desviació_u (equivalent al MAE original) | 3.614. Amb aquesta ponderació, λ = 0.1 regularitza massa. |
| Normalitzat, graella de λ (f=40): 0.05 / 0.1 / 0.15 / 0.2 | 3.235 / 3.075 / 3.185 / 3.320 |
| Normalitzat, f = 20 / 40 / 80 / 120 (λ = 0.1) | 3.089 / 3.075 / **3.067** / 3.068 |
| Normalitzat, f=80, λ = 0.08 / 0.09 / 0.11 / 0.12 | 3.080 / 3.069 / 3.075 / 3.097 |
| Normalitzat + decaïment (f=40) | 3.074, millora mínima |
| Llavor diferent (f=80, λ=0.1) | 3.067. El resultat és estable. |

**Per què ajuda la normalització.** Cada usuari fa servir l'escala d'una manera diferent: uns puntuen sempre a ±9 i d'altres entre −2 i 2. Si es divideixen les valoracions per la desviació típica de l'usuari, els factors latents comparen gustos i no l'amplitud de l'escala.

**Sensibilitat a λ.** El MAE és molt sensible a λ: el mínim és estret, al voltant de 0.09–0.11.

## 3. k-means (punt 4, millores)

Totes les proves d'aquesta taula són amb 8 execucions.

| Prova | MAE validació |
| --- | --- |
| K=80, mitjana de desviacions (referència) | 3.176 |
| + normalització per usuari | 3.156 |
| + mediana de desviacions en lloc de mitjana | 3.144 |
| **+ normalització i mediana** | **3.116** |
| Normalitzat + mediana, K = 40 / 150 / 250 / 400 | 3.129 / 3.105 / **3.099** / 3.104 |
| Normalitzat + mitjana, K=250 | 3.143 |

**Per què ajuda la mediana.** El MAE el minimitza la mediana, no la mitjana. És la mateixa idea que fer servir la pèrdua L1 a l'SVD.

## 4. Híbrid (punt 6)

- **Com funciona.** La predicció final és w0 + Σ w_m · pred_m.
- **Pesos.** Els pesos es troben minimitzant el MAE sobre la validació amb una regressió L1 resolta per IRLS, a `Codi/hibrid.py`.
- **Control del sobreajust.** Es fa validació creuada de 2 particions: els pesos s'aprenen amb una meitat de la validació i s'avaluen amb l'altra.
- **Selecció de models.** Es fa pas a pas amb `Codi/seleccio_hibrid.py`: a cada pas s'afegeix el model que més baixa el MAE de validació creuada, fins que cap no millora més de 0.0005.

| Models a l'híbrid | Validació creuada |
| --- | --- |
| 1 (només l'SVD, amb pes i terme independent) | 3.052. Reescalar ja millora, perquè les prediccions L1 són massa "conservadores". |
| 2 (+ SVD L2 molt regularitzat) | 3.016 |
| 3 (+ k-means K=250) | 2.998 |
| 4 (+ k-means K=400) | 2.996 |
| 6 (+ SVD normalitzat amb pèrdua ponderada, k-NN k=50) | 2.994 |
| 8 (+ k-NN mediana, SVD L2 clàssic) | 2.990 |
| **10 (+ 2 SVD normalitzats més)** | **2.989**. El test dona 2.989. |
| Pesos diferents segons el tipus d'usuari | 2.985–2.992. Descartat: guanya ≤ 0.003 i complica el model. |

**Observacions per a l'entrevista:**
- **Els models dolents sols poden ajudar a l'híbrid.** L'SVD L2 molt regularitzat, que sol fa 3.41, és el segon que s'hi afegeix. Ho fa perquè s'equivoca de manera diferent: L2 estima la mitjana, L1 la mediana, i la regularització forta el fa més "suau".
- **Hi ha pesos negatius.** Alguns SVD tenen pesos negatius, que es compensen amb el pes +1.06 d'un SVD gairebé idèntic. Com que aquests models es correlacionen molt, l'híbrid fa servir la *diferència* entre dos models amb una regularització lleugerament diferent. La validació creuada confirma que no és sobreajust: 2.989 de validació i 2.989 de test.
- **Una alternativa més senzilla d'explicar.** Amb només 3 models (SVD L1 + SVD L2 + k-means) s'arriba a 2.998, només 0.009 pitjor.

## Restriccions de l'enunciat

- **Llibreries.** Tot està implementat a mà amb numpy: k-means, Funk-SVD amb Adam, k-NN i la regressió L1 per IRLS. No s'usa cap llibreria que implementi aquests algorismes.
- **Memòria i precisió.** Es treballa en float32 i les matrius de similitud i les estadístiques es calculen una sola vegada.
- **Temps.** El model final tarda uns 25 minuts a entrenar-se des de zero, perquè cal entrenar 10 models dues vegades: per a la validació i per al test. Les prediccions dels 10 models es guarden a `Resultats/prediccions/`, i així `final.py` torna a generar `resultats.csv` en pocs segons.
