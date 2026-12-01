# Description des données — Indian Pines (AVIRIS, Site 3)

## Source

- **Dataset Kaggle :** `ankitgaidhar/indian-pines-hyperspectral-dataset`
- **Jeu de données original :** doi:10.4231/R7RX991C
- **Auteurs :** Marion F. Baumgardner, Larry L. Biehl, David A. Landgrebe (Purdue University)
- **Licence :** Attribution 3.0 Unported (CC BY 3.0)
- **Acquisition :** capteur AVIRIS (JPL / NASA Ames), vol du 12 juin 1992, environ 6 miles à l'ouest de West Lafayette (Indiana, USA)

Chemin local après téléchargement par `kagglehub` :

```
~/.cache/kagglehub/datasets/ankitgaidhar/indian-pines-hyperspectral-dataset/versions/1/10_4231_R7RX991C/
```

## Fichiers utilisés

| Fichier | Contenu | Forme | Type |
|---|---|---|---|
| `bundle/aviris_hyperspectral_data/19920612_AVIRIS_IndianPine_Site3.tif` | Cube hyperspectral (valeurs brutes DN) | 220 × 145 × 145 (bandes, lignes, colonnes) | uint16 |
| `documentation/.../19920612_AVIRIS_IndianPine_Site3_gr.tif` | Vérité terrain (label par pixel) | 145 × 145 | uint8 |
| `documentation/.../19920612_AVIRIS_IndianPine_Site3_gr.clr` | Noms et couleurs des classes | texte (CRLF) | — |
| `documentation/Calibration_Information_for_220_Channel_Data_Band_Set.txt` | Longueurs d'onde et FWHM par canal | texte | — |

Les fichiers `19920612_AVIRIS_IndianPine_EW-line_R.tif` et `19920612_AVIRIS_IndianPine_NS-line.tif` (et leur vérité terrain `NS-line_gr.tif`) sont présents dans le dataset mais ne sont pas utilisés dans le notebook d'exploration.

Il n'y a **pas de fichiers `.mat`** dans ce dataset, contrairement à la version souvent citée d'Indian Pines.

## Cube hyperspectral

- **Dimensions :** 220 bandes spectrales, 145 lignes, 145 colonnes (21 025 pixels)
- **Plage spectrale :** 400,0 nm à 2499,0 nm
- **Format :** GeoTIFF, une seule image, uint16, ordre des axes `(bandes, lignes, colonnes)`
- **Ordre habituel en Python :** transposer en `(lignes, colonnes, bandes)` avec `np.transpose(raw, (1, 2, 0))`
- **Valeurs brutes (DN) :** données calibrées, décalées de +1000 pour rester positives
- **Conversion en radiance :** `RV = (DN − 1000) / 500`, en W · cm⁻² · nm⁻¹ · sr⁻¹
- **Valeurs (notebook) :** radiance entre −0,09 et 17,21 ; aucune valeur NaN ; aucune bande constante

La documentation indique que la bande 1 n'est pas utilisée (elle ne contenait que des zéros). Les 220 canaux utilisés vont du canal 1 (400,02 nm) au canal 220 (2499 nm) ; le notebook fait la correspondance canal → longueur d'onde via le fichier de calibration.

Les bandes proches de 1400 nm et 1900 nm sont en général fortement affectées par l'absorption atmosphérique (vapeur d'eau) et sont souvent retirées avant classification. Ce choix n'est pas appliqué dans le notebook.

## Vérité terrain

- **Dimensions :** 145 × 145, alignée sur le cube
- **Valeurs :** 0 à 16 (0 = background, sans étiquette)
- **Pixels étiquetés :** 10 366 sur 21 025 (49,3 %)

Distribution (pixels étiquetés) :

| ID | Classe | Pixels | Part |
|---:|---|---:|---:|
| 1 | Alfalfa | 54 | 0,5 % |
| 2 | Corn-notill | 1 434 | 13,8 % |
| 3 | Corn-min | 834 | 8,0 % |
| 4 | Corn | 234 | 2,3 % |
| 5 | Grass/Pasture | 497 | 4,8 % |
| 6 | Grass/Trees | 747 | 7,2 % |
| 7 | Grass/pasture-mowed | 26 | 0,3 % |
| 8 | Hay-windrowed | 489 | 4,7 % |
| 9 | Oats | 20 | 0,2 % |
| 10 | Soybeans-notill | 968 | 9,3 % |
| 11 | Soybeans-min | 2 468 | 23,8 % |
| 12 | Soybean-clean | 614 | 5,9 % |
| 13 | Wheat | 212 | 2,0 % |
| 14 | Woods | 1 294 | 12,5 % |
| 15 | Bldg-Grass-Tree-Drives | 380 | 3,7 % |
| 16 | Stone-steel towers | 95 | 0,9 % |

**Points d'attention :**
- Les classes sont très déséquilibrées : Oats (20 pixels) et Alfalfa (54) sont très rares, alors que Soybeans-min représente près d'un quart des pixels étiquetés.
- Le découpage train/test doit être stratifié, et les métriques doivent tenir compte de ce déséquilibre (par exemple F1 macro ou matrice de confusion).
- Les pixels voisins d'une même parcelle sont fortement corrélés spatialement ; un découpage aléatoire pixel par pixel peut surestimer les performances. Un découpage par zone est plus sûr.

## Résultats de l'exploration (notebook)

- ACP sur les pixels étiquetés : CP1 ≈ 70,3 %, CP2 ≈ 27,3 % de la variance (≈ 97,6 % à deux composantes ; ≈ 99,8 % à 10 composantes).

## Pipeline PySpark ML (ACP + Random Forest)

Notebook : `notebooks/pipeline_pyspark_pca_rf.ipynb`. Pipeline : centrage → `PCA(k)` → `RandomForestClassifier`
(100 arbres, profondeur 15), `k` choisi sur l'entraînement seul (variance cumulée ≥ 99,9 %, soit k ≈ 30).
Spark 4.3.0 en mode local (22 coeurs), classification des 10 366 pixels étiquetés (16 classes).

Protocoles (5 graines chacun, moyenne ± écart-type) :
- **stratifié :** 10 % par classe en entraînement (minimum 5) ;
- **blocs spatiaux :** blocs de 9 × 9 pixels, 30 % des blocs en entraînement (14 classes sur 16 présentes dans l'entraînement pour la graine 0).

| Protocole | Config | k | OA | AA | Kappa | F1 macro | Apprentissage (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| stratifié | RF seule | 220 | 0,740 ± 0,004 | 0,599 ± 0,012 | 0,700 ± 0,004 | 0,618 ± 0,012 | 13,7 ± 1,6 |
| stratifié | ACP + RF | 30 | 0,778 ± 0,012 | 0,682 ± 0,017 | 0,743 ± 0,014 | 0,725 ± 0,020 | 9,5 ± 1,2 |
| blocs spatiaux | RF seule | 220 | 0,659 ± 0,016 | 0,563 ± 0,029 | 0,608 ± 0,015 | 0,541 ± 0,040 | 25,5 ± 2,0 |
| blocs spatiaux | ACP + RF | 29 | 0,701 ± 0,018 | 0,596 ± 0,023 | 0,653 ± 0,021 | 0,598 ± 0,036 | 18,4 ± 2,1 |

Points à retenir :
- Le split par blocs spatiaux donne des scores plus bas (environ 8 points d'OA) que le split stratifié aléatoire : le second surestime les performances à cause de la corrélation spatiale.
- La Random Forest PySpark est cohérente avec scikit-learn sur le même split (OA 0,738 contre 0,742).
- **La standardisation avant l'ACP dégrade fortement le résultat** (OA 0,61 avec k = 32 contre 0,78 en centrage seul) : elle donne le même poids aux bandes bruitées.
- Le seuil de variance est un guide imparfait pour `k` : à 99 %, il donne k = 4 ; dans l'ablation (3 graines, split stratifié), le meilleur `k` observé est 20 (OA 0,793), puis les scores baissent au-delà de k ≈ 30 (OA 0,732 à k = 64). Ce balayage est mesuré sur le test et sert à comprendre la méthode, pas à choisir `k`.
- Les classes les plus difficiles (recall moyen, split stratifié, ACP + RF) sont Corn (0,22), Grass/pasture-mowed (0,28), Bldg-Grass-Tree-Drives (0,42) et Alfalfa (0,43). Le détail par classe est dans `results.md`.

Temps d'apprentissage avec pixels répliqués (50 arbres, profondeur 12, k = 30) :

| Pixels | RF seule | ACP + RF |
|---:|---:|---:|
| 10 366 | 22,2 s | 12,2 s |
| 51 830 | 28,0 s | 14,4 s |
| 207 320 | 34,2 s | 22,4 s |

Ce test réplique les mêmes pixels : il ne mesure que le temps de calcul, pas la précision. Il s'agit d'une seule mesure par taille, sans répétition.

## Fichiers et reproductibilité

- Notebook d'exploration : `notebooks/exploration_indian_pines.ipynb`
- Notebook du pipeline : `notebooks/pipeline_pyspark_pca_rf.ipynb`
- Chargement partagé : `src/projet/data.py` (`tifffile` pour les GeoTIFF, `kagglehub` pour le téléchargement)
- Les deux notebooks ont été exécutés de bout en bout en mode headless avec Python 3.13 (environnement uv du projet). Le pipeline demande Java (testé avec OpenJDK 21) et environ 10 Go de mémoire pour le driver Spark.
- Les notebooks sont enregistrés sans sorties : il faut les exécuter pour voir les tableaux et les figures.
