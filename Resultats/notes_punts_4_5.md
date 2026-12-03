# Punts 4 i 5: clustering i factorització de matrius (notes per a l'informe)

## Resum de resultats (MAE sobre `target_recommendations.csv`, calculat amb `compute_mae.py`)

| Mètode (punt de l'enunciat) | Comanda | MAE |
| --- | --- | --- |
| 1. Mitjana global | `python Codi/main.py --model global` | 4.430 |
| 2. Mitjanes usuari/restaurant, w = 0.5 (V1) | `python Codi/main.py --model mitjanes` | 3.813 |
| 3. k-NN item-item, Pearson ajustat (V2) | `python Codi/main.py --model knn` | 3.290 |
| 4. k-means d'usuaris, K = 80, 16 execucions | `python Codi/main.py --model kmeans` | 3.164 |
| 5. Funk-SVD, f = 40, λ = 0.1, pèrdua L1 | `python Codi/main.py --model svd` | **3.096** |

- `Resultats/resultats.csv` és ara la sortida del Funk-SVD (el millor resultat). Cada model també deixa `Resultats/resultats_<model>.csv`.
- La mitjana global dona 4.430, el mateix valor que l'enunciat (4.43). Això confirma que la càrrega de dades i el càlcul del MAE estan bé.
- Amb la mateixa llavor, els resultats són reproduïbles: dues execucions generen fitxers idèntics.
- Observació sobre el punt 2: amb w = 0.5 el MAE és 3.813, per sobre del llindar d'aprovat (3.77). Amb només la mitjana de l'usuari (w = 1) baixa a 3.750.

## Com es van triar els paràmetres

Els paràmetres es van triar amb `python Codi/validacio.py`. L'script amaga 40.000 valoracions conegudes de D, entrena el model sense elles i calcula el MAE sobre aquestes valoracions. Així no s'ajusta res directament amb el fitxer de test.

| Model | Paràmetres | MAE de validació |
| --- | --- | --- |
| k-means | K = 20 / 40 / 80, 1 execució | 3.291 / 3.286 / 3.285 |
| k-means | K = 40, 8 execucions | 3.191 |
| k-means | K = 80, 8 / 16 execucions | 3.177 / **3.168** |
| Funk-SVD L2 | f = 20, λ = 0.05 / 0.2 | 3.388 / 3.200 |
| Funk-SVD L1 | f = 20, λ = 0.1 | 3.118 |
| Funk-SVD L1 | f = 40, λ = 0.05 / 0.1 / 0.15 | 3.238 / **3.102** / 3.241 |

## Punt 4: k-means d'usuaris (`KMeansUsuaris` a `Codi/model.py`)

1. **Centrat.** A cada valoració se li resta la mitjana de l'usuari: x_uj = r_uj − mitjana_u. Així s'agrupen usuaris amb *gustos* semblants, encara que un puntuï sempre més alt que l'altre.
2. **Distància amb màscara.** Per a cada usuari només es comparen els restaurants que ha valorat, i el resultat es divideix pel nombre de valorats: d(u,c) = Σ_j m_uj (x_uj − c_j)² / n_u. Si els desconeguts s'omplissin amb 0, els usuaris amb molts forats acabarien tots junts. El càlcul es fa amb productes de matrius: Σx² − 2·X·Cᵀ + M·(C²)ᵀ.
3. **Centroides.** El centroide de cada clúster és la mitjana de les valoracions centrades dels seus membres, calculada només amb valors coneguts.
4. **Inicialització.** S'usa k-means++ sobre una mostra de 20.000 usuaris. Després es fan iteracions de Lloyd, com a màxim 30.
5. **Predicció.** pred(u,i) = mitjana_u + suma_desviacions_clúster(i) / (n_vots_clúster(i) + β), amb β = 5. El β fa de *shrinkage*: si el clúster té pocs vots al restaurant i, la predicció s'acosta a la mitjana de l'usuari.
6. **Conjunt d'execucions.** Una sola execució de k-means depèn molt de la inicialització i dona un MAE de validació de 3.285. Si es fa la mitjana de 16 execucions amb llavors diferents, el MAE baixa a 3.168. En la pràctica és com un "clustering tou": cada usuari queda representat per diverses particions alhora.

## Punt 5: Funk-SVD (`FunkSVD` a `Codi/model.py`)

- **Model.** pred(u,i) = μ + b_u + b_i + p_u·q_i, on p_u i q_i són vectors latents de dimensió f = 40.
- **Entrenament.** És un descens de gradient sobre tota la matriu alhora. La matriu de 73k × 100 en float32 ocupa uns 29 MB i hi cap sencera. L'error només es calcula on hi ha valoració (màscara). L'optimitzador és Adam, amb lr = 0.01 i 300 èpoques, i tarda uns 45 s.
- **Normalització dels gradients.** El gradient de cada usuari o restaurant es divideix pel seu nombre de valoracions, i λ = 0.1 és la regularització L2.
- **La decisió clau: la pèrdua L1.** El Funk-SVD clàssic minimitza l'error quadràtic, i el millor que dona és 3.200 de validació. Com que s'avalua el MAE, minimitzem directament l'error absolut, amb gradient sign(e). Així baixa a 3.102 de validació i 3.096 de test. La justificació teòrica és que l'error quadràtic aproxima la *mitjana* condicional i l'error absolut aproxima la *mediana*, que és l'estimador que minimitza el MAE.
- **Sensibilitat a λ.** El MAE és molt sensible a λ: amb 0.05 el model sobreajusta (3.238) i amb 0.15 queda massa restringit (3.241).

## Restriccions de l'enunciat

- **Llibreries.** No s'ha fet servir cap llibreria que implementi els algorismes; tot està fet amb numpy (només operacions matricials). En concret, no s'usa sklearn.
- **Memòria.** Tot es calcula en float32 i no es fan còpies innecessàries de la matriu.

## Pista per al punt 6 (híbrid), encara no implementat

Una prova ràpida, també amb el conjunt de validació: 0.7·SVD + 0.3·k-means dona 3.094 de validació, una mica millor que l'SVD sol (3.102). La millora és petita, però suggereix que un híbrid ben ajustat pot treure alguna centèsima més.
