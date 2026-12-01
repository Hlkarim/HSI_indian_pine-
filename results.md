# Classification distribuée d'Indian Pines par ACP + Random Forest sous PySpark ML : résultats

## Objectif

Appliquer un pipeline de classification distribué sous PySpark ML, associant une réduction de dimension par
Analyse en Composantes Principales (ACP) à une Forêt Aléatoire (Random Forest), sur le jeu de données public
Indian Pines. Deux questions sont évaluées :

1. L'ACP réduit-elle le temps de calcul ?
2. Quelle précision obtient-on avec une évaluation rigoureuse, malgré la rareté des échantillons annotés ?

---

## 1. Termes, méthodes et métriques

### 1.1 Termes

| Terme | Définition |
|---|---|
| **Image hyperspectrale** | Image où chaque pixel est décrit par un spectre complet, mesuré dans des centaines de bandes spectrales contiguës, et non par 3 couleurs. |
| **Cube hyperspectral** | Tableau 3D `(lignes, colonnes, bandes)`. Ici 145 × 145 pixels × 220 bandes. |
| **Bande spectrale** | Mesure dans un intervalle étroit de longueur d'onde (ici d'environ 10 nm, de 400 à 2499 nm). |
| **Radiance** | Énergie lumineuse mesurée par le capteur, en W·cm⁻²·nm⁻¹·sr⁻¹. Obtenue par `(DN − 1000) / 500`, où DN est la valeur brute du fichier. |
| **Vérité terrain** | Carte qui donne la classe réelle (type de culture ou de sol) de chaque pixel, relevée sur le terrain. |
| **Pixel étiqueté** | Pixel qui a une classe dans la vérité terrain. Les autres (background, classe 0) ne servent ni à l'entraînement ni à l'évaluation. |
| **Jeu d'entraînement / de test** | Pixels utilisés pour apprendre le modèle / pixels gardés à part pour mesurer sa qualité. Le modèle ne voit jamais le test pendant l'apprentissage. |
| **Graine (seed)** | Nombre qui fixe le hasard (tirage du split, construction des arbres). Changer de graine donne un autre tirage ; répéter avec plusieurs graines mesure la stabilité des résultats. |
| **Fuite d'information** | Situation où une information issue du test influence l'apprentissage ou les réglages, ce qui rend les scores trop optimistes. |
| **Corrélation spatiale** | Des pixels voisins (souvent de la même parcelle) ont des spectres très proches. Si l'un est en entraînement et son voisin en test, le test devient trop facile. |
| **Déséquilibre de classes** | Certaines classes ont beaucoup plus de pixels que d'autres (ici de 20 à 2 468 pixels). |

### 1.2 Méthodes

| Méthode | Définition |
|---|---|
| **Spark / PySpark** | Spark est un moteur de calcul distribué : il découpe les données en partitions traitées en parallèle sur plusieurs coeurs ou machines. PySpark est son interface Python. |
| **PySpark ML (pipeline)** | Bibliothèque d'apprentissage de Spark. Un `Pipeline` enchaîne des étapes (transformations puis modèle) qui s'apprennent ensemble sur l'entraînement et s'appliquent telles quelles au test. |
| **Centrage** | Soustraire à chaque bande sa moyenne (calculée sur l'entraînement). Les écarts d'amplitude entre bandes sont conservés. |
| **Standardisation** | Centrer puis diviser chaque bande par son écart-type : toutes les bandes ont alors la même variance, y compris les bandes bruitées. |
| **ACP (Analyse en Composantes Principales)** | Change de repère pour obtenir de nouveaux axes (composantes) non corrélés, rangés par variance décroissante. Garder les `k` premières composantes réduit la dimension de 220 à `k` en conservant l'essentiel de la variance. |
| **Variance expliquée cumulée** | Part de la variance totale des données conservée par les `k` premières composantes. Sert ici à choisir `k`. |
| **Random Forest (forêt aléatoire)** | Ensemble d'arbres de décision. Chaque arbre est appris sur un tirage aléatoire des pixels, et à chaque découpage il ne regarde qu'un sous-ensemble aléatoire des variables (par défaut sous Spark : racine carrée du nombre de variables). La classe prédite est le vote majoritaire des arbres. |
| **Split stratifié** | Tirage du jeu d'entraînement classe par classe, avec la même proportion dans chaque classe, pour que toutes les classes soient représentées. |
| **Split par blocs spatiaux** | L'image est découpée en carrés (blocs). Chaque bloc entier va soit en entraînement, soit en test. Cela limite l'effet de la corrélation spatiale. |
| **Ablation** | Expérience où l'on fait varier un seul élément du pipeline (ici `k` et la standardisation) pour mesurer son effet. |

### 1.3 Métriques

Toutes les métriques sont calculées sur le jeu de test à partir de la **matrice de confusion** `C`, où `C[i, j]` est
le nombre de pixels de classe réelle `i` prédits dans la classe `j`. On note `N` le nombre total de pixels de test.

| Métrique | Formule | Interprétation |
|---|---|---|
| **Recall (rappel) d'une classe** | `C[i,i] / Σⱼ C[i,j]` | Part des pixels de la classe `i` correctement retrouvés. |
| **Précision d'une classe** | `C[i,i] / Σᵢ C[i,j]` | Part des prédictions « classe `i` » qui sont justes. |
| **F1 d'une classe** | `2 · précision · recall / (précision + recall)` | Compromis entre précision et recall (0 si la classe n'est jamais prédite). |
| **OA (Overall Accuracy)** | `Σᵢ C[i,i] / N` | Part des pixels bien classés. Dominée par les grandes classes. |
| **AA (Average Accuracy)** | moyenne des recalls par classe | Chaque classe compte autant : sensible aux classes rares. |
| **F1 macro** | moyenne des F1 par classe | Comme AA, mais tient aussi compte des fausses alertes. |
| **Kappa de Cohen** | `(p_o − p_e) / (1 − p_e)`, avec `p_o` = OA et `p_e = Σᵢ (ligneᵢ · colonneᵢ) / N²` | Accord entre prédiction et vérité, corrigé de l'accord dû au hasard. 0 = hasard, 1 = parfait. |
| **Temps d'apprentissage** | secondes (horloge) | Inclut le choix de `k`, le centrage, l'ACP et la forêt. |
| **Temps de prédiction** | secondes (horloge) | Application du pipeline au test et rapatriement des prédictions. |

AA et F1 macro sont calculés sur les classes présentes dans le test. Les résultats sont donnés en
**moyenne ± écart-type sur 5 graines**.

---

## 2. Données

Indian Pines, scène AVIRIS « Site 3 » du 12 juin 1992 (Indiana, USA), doi:10.4231/R7RX991C, licence CC BY 3.0.
Le détail est dans `data_description.md`.

- 145 × 145 pixels, 220 bandes de 400 à 2499 nm, convertis en radiance.
- 16 classes (cultures, prairies, bois, bâti), 10 366 pixels étiquetés sur 21 025 (49,3 %).
- Fort déséquilibre : de 20 pixels (Oats) à 2 468 pixels (Soybeans-min).

---

## 3. Méthodologie

### 3.1 Pipeline

```
pixels étiquetés (220 bandes)
   → centrage (StandardScaler, withMean=True, withStd=False)
   → ACP (k composantes)
   → Random Forest (100 arbres, profondeur max 15)
```

- **Choix de `k`** : plus petit `k` tel que la variance expliquée cumulée atteigne 99,9 %, calculé **sur
  l'entraînement uniquement** (pas de fuite depuis le test). On obtient k = 30 en moyenne (stratifié) et
  k = 29 (blocs).
- **Référence** : la même forêt sur les 220 bandes centrées, sans ACP (« RF seule »).
- Les deux configurations utilisent **exactement les mêmes splits** pour chaque graine.

### 3.2 Protocoles d'évaluation

| Protocole | Construction | Taille (graine 0) | Ce qu'il mesure |
|---|---|---|---|
| **Stratifié** | Par classe, `ceil(10 % × n)` pixels en entraînement (minimum 5, au moins 1 laissé en test) | 1 048 train / 9 318 test, 16 classes en train | Performance avec très peu d'annotations |
| **Blocs spatiaux** | Blocs de 9 × 9 pixels ; 30 % des blocs (tirage reproductible par hachage) en entraînement | 3 165 train / 7 201 test, 14 classes en train | Capacité à classer des zones jamais vues |

Le split stratifié à 10 % reflète la rareté des annotations. Le split par blocs corrige l'optimisme dû à la
corrélation spatiale. Avec ce découpage, une classe rare peut être absente de l'entraînement : elle compte alors
comme non reconnue.

### 3.3 Expériences

1. **Comparaison principale** : 2 protocoles × 2 configurations (RF seule, ACP + RF) × 5 graines = 20 apprentissages.
2. **Analyse par classe** : recall moyen par classe sur les 5 graines.
3. **Contrôle de cohérence** : même split (stratifié, graine 0) et même forêt sous scikit-learn, pour vérifier que
   l'implémentation PySpark donne des scores du même ordre.
4. **Ablation** : `k` ∈ {5, 10, 20, 32, 64, 128} × {centrage seul, standardisation}, split stratifié, 3 graines.
5. **Passage à l'échelle** : les 10 366 pixels étiquetés sont répliqués ×1, ×5 et ×20 (jusqu'à 207 320 lignes),
   puis on mesure le temps d'apprentissage avec et sans ACP (50 arbres, profondeur 12, k = 30).

### 3.4 Environnement

Spark 4.3.0 en **mode local** (une machine, 22 coeurs, 10 Go pour le driver), Java 21, Python 3.13.
Code : `notebooks/pipeline_pyspark_pca_rf.ipynb`, chargement des données dans `src/projet/data.py`.

---

## 4. Résultats

### 4.1 Comparaison principale (5 graines)

| Protocole | Config | k | OA | AA | Kappa | F1 macro | Apprentissage (s) | Prédiction (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Stratifié | RF seule | 220 | 0,740 ± 0,004 | 0,599 ± 0,012 | 0,700 ± 0,004 | 0,618 ± 0,012 | 13,7 ± 1,6 | 0,6 ± 0,1 |
| Stratifié | **ACP + RF** | 30 | **0,778 ± 0,012** | **0,682 ± 0,017** | **0,743 ± 0,014** | **0,725 ± 0,020** | **9,5 ± 1,2** | 0,6 ± 0,1 |
| Blocs spatiaux | RF seule | 220 | 0,659 ± 0,016 | 0,563 ± 0,029 | 0,608 ± 0,015 | 0,541 ± 0,040 | 25,5 ± 2,0 | 0,7 ± 0,1 |
| Blocs spatiaux | **ACP + RF** | 29 | **0,701 ± 0,018** | **0,596 ± 0,023** | **0,653 ± 0,021** | **0,598 ± 0,036** | **18,4 ± 2,1** | 0,8 ± 0,1 |

Écarts ACP + RF par rapport à la RF seule :

| Protocole | OA | AA | Kappa | F1 macro | Temps d'apprentissage |
|---|---:|---:|---:|---:|---:|
| Stratifié | +3,8 pts | +8,3 pts | +4,3 pts | +10,7 pts | −31 % |
| Blocs spatiaux | +4,2 pts | +3,3 pts | +4,5 pts | +5,7 pts | −28 % |

### 4.2 Recall par classe (moyenne sur 5 graines)

| Classe | Pixels | Strat. RF | Strat. ACP+RF | Blocs RF | Blocs ACP+RF |
|---|---:|---:|---:|---:|---:|
| Alfalfa | 54 | 0,24 | 0,43 | 0,44 | 0,45 |
| Corn-notill | 1 434 | 0,64 | 0,75 | 0,58 | 0,71 |
| Corn-min | 834 | 0,50 | 0,52 | 0,47 | 0,43 |
| Corn | 234 | 0,22 | 0,22 | 0,38 | 0,36 |
| Grass/Pasture | 497 | 0,84 | 0,87 | 0,70 | 0,74 |
| Grass/Trees | 747 | 0,93 | 0,96 | 0,87 | 0,90 |
| Grass/pasture-mowed | 26 | 0,09 | 0,28 | 0,00 ¹ | 0,00 ¹ |
| Hay-windrowed | 489 | 0,97 | 0,99 | 0,84 | 0,98 |
| Oats | 20 | 0,17 | 0,57 | 0,19 ² | 0,13 ² |
| Soybeans-notill | 968 | 0,63 | 0,56 | 0,60 | 0,50 |
| Soybeans-min | 2 468 | 0,87 | 0,88 | 0,79 | 0,85 |
| Soybean-clean | 614 | 0,48 | 0,66 | 0,41 | 0,47 |
| Wheat | 212 | 0,94 | 0,99 | 0,37 | 0,40 |
| Woods | 1 294 | 0,95 | 0,99 | 0,95 | 0,98 |
| Bldg-Grass-Tree-Drives | 380 | 0,34 | 0,42 | 0,27 | 0,39 |
| Stone-steel towers | 95 | 0,79 | 0,83 | 0,74 | 0,82 |

¹ Classe absente du test pour 3 graines sur 5 (tous ses pixels tombaient dans des blocs d'entraînement) : moyenne sur 2 graines.
² Classe absente du test pour 1 graine sur 5 : moyenne sur 4 graines.

### 4.3 Contrôle de cohérence (stratifié, graine 0, RF seule)

| Implémentation | OA | Kappa | F1 macro |
|---|---:|---:|---:|
| PySpark ML | 0,738 | 0,698 | 0,616 |
| scikit-learn | 0,742 | 0,703 | 0,622 |

### 4.4 Ablation : `k` et standardisation (stratifié, 3 graines)

| k | OA standardisé | OA centré seul | F1 macro standardisé | F1 macro centré seul | Apprentissage centré (s) |
|---:|---:|---:|---:|---:|---:|
| 5 | 0,679 | 0,739 | 0,600 | 0,689 | 7,1 |
| 10 | 0,663 | 0,773 | 0,563 | 0,724 | 6,8 |
| 20 | 0,631 | **0,793** | 0,484 | **0,730** | 7,4 |
| 32 | 0,615 | 0,775 | 0,460 | 0,703 | 8,3 |
| 64 | 0,645 | 0,732 | 0,480 | 0,594 | 10,5 |
| 128 | 0,605 | 0,677 | 0,416 | 0,506 | 14,6 |

RF seule sur les mêmes graines : OA = 0,738.

Sur les pixels étiquetés centrés, le seuil de variance donne : 99 % → k = 4 ; 99,5 % → k = 6 ; 99,9 % → k = 30 ;
99,99 % → k = 112.

### 4.5 Passage à l'échelle (pixels répliqués, une mesure par taille)

| Lignes d'entraînement | RF seule (s) | ACP + RF (s) | Réduction |
|---:|---:|---:|---:|
| 10 366 | 22,2 | 12,2 | −45 % |
| 51 830 | 28,0 | 14,4 | −49 % |
| 207 320 | 34,2 | 22,4 | −35 % |

---

## 5. Discussion

**L'ACP améliore à la fois la précision et le temps.** Dans les deux protocoles, ACP + RF dépasse la RF seule
d'environ 4 points d'OA, soit 2 à 3 fois l'écart-type entre graines. Le gain est plus net sur les métriques qui
donnent le même poids à chaque classe (+8,3 pts d'AA et +10,7 pts de F1 macro en stratifié). Il vient surtout de
classes peu représentées : Oats passe de 0,17 à 0,57 de recall, Grass/pasture-mowed de 0,09 à 0,28 et Alfalfa de
0,24 à 0,43. Une explication plausible, non testée directement ici : à chaque découpage, la forêt ne tire qu'environ
15 bandes sur 220, très corrélées et parfois bruitées, alors qu'après l'ACP elle tire parmi 30 axes décorrélés qui
concentrent l'information. Avec peu d'exemples d'entraînement, cela compte davantage.

**Le gain n'est pas uniforme.** Soybeans-notill perd 7 à 10 points de recall avec l'ACP, et Corn-min et Oats
baissent légèrement en blocs spatiaux. Corn reste très mal reconnue dans toutes les configurations (recall de
0,22 à 0,38), sans doute parce que son spectre est proche de ceux de Corn-notill et Corn-min. Les confusions entre
variantes de maïs et de soja sont la principale source d'erreur restante.

**La standardisation est à éviter avant l'ACP.** Avec centrage et réduction, l'ACP + RF fait moins bien que la RF
seule pour toutes les valeurs de `k` testées (OA de 0,605 à 0,679 contre 0,738). La réduction donne la même
variance à toutes les bandes, donc autant de poids aux bandes bruitées (notamment celles d'absorption de la vapeur
d'eau) qu'aux bandes informatives. L'ACP construit alors ses axes en partie sur le bruit. Le centrage seul conserve
les écarts d'amplitude naturels entre bandes.

**Le choix de `k` par seuil de variance est un compromis imparfait.** La précision augmente jusqu'à k ≈ 20, puis
diminue nettement au-delà (0,677 à k = 128) : les composantes de faible variance ajoutent surtout du bruit pour la
forêt. Le seuil de 99 % aurait donné k = 4, trop peu, et le seuil de 99,9 % donne k = 30, proche de l'optimum sans
l'atteindre. Le meilleur `k` observé (20) n'a pas été retenu, car il est mesuré sur le test : l'utiliser serait une
fuite d'information.

**La corrélation spatiale gonfle les scores du split aléatoire.** Le passage au split par blocs fait perdre
environ 8 points d'OA aux deux configurations, alors que ce protocole dispose de 3 fois plus de pixels
d'entraînement. Le cas de Wheat est le plus frappant : 0,94 à 0,99 de recall en stratifié, mais 0,37 à 0,40 en
blocs. Les parcelles de blé sont peu nombreuses, et classer de nouvelles parcelles est beaucoup plus difficile que
classer des pixels voisins de ceux déjà vus. Les scores en blocs sont donc les plus représentatifs d'une
utilisation réelle.

**Le gain de temps est réel mais modeste à cette échelle.** L'ACP réduit l'apprentissage de 28 à 31 % dans la
comparaison principale, et de 35 à 49 % dans le test de passage à l'échelle. Le temps de prédiction ne change pas
(moins d'une seconde). Sur 10 366 pixels, une grande partie du temps vient du fonctionnement de Spark (planification
des tâches, échanges entre partitions) et non du calcul lui-même. Le temps augmente beaucoup moins vite que le
volume de données (×20 lignes pour environ ×1,5 à ×1,8 de temps), ce qui est cohérent avec ce surcoût fixe.

**L'implémentation PySpark est fiable.** Sur le même split, la RF PySpark et la RF scikit-learn donnent des
scores très proches (OA 0,738 contre 0,742). Les différences s'expliquent par des détails d'implémentation des
arbres, comme la discrétisation des valeurs.

---

## 6. Limites

**Données**
- Une seule scène, petite (145 × 145 pixels, 10 366 pixels étiquetés). Les conclusions sur un « cube volumineux »
  sont extrapolées.
- Les données sont en radiance et non en réflectance (pas de correction atmosphérique), et les bandes bruitées
  d'absorption de l'eau n'ont pas été retirées. Leur retrait pourrait changer l'effet de la standardisation.
- Les classes très rares (Oats : 20 pixels, Grass/pasture-mowed : 26) ont si peu d'exemples de test que leur recall
  varie beaucoup d'une graine à l'autre.

**Protocole**
- Les blocs de 9 × 9 pixels ne suppriment pas toute corrélation : les pixels au bord d'un bloc de test restent
  voisins de pixels d'entraînement. Une zone tampon entre blocs, ou des blocs alignés sur les parcelles, serait plus
  stricte.
- En blocs, deux classes sont absentes de l'entraînement pour la graine 0, et Grass/pasture-mowed est absente du test
  pour 3 graines sur 5. Les scores de ces classes en blocs sont donc peu fiables.
- 5 graines par configuration, sans test statistique formel. Les écarts principaux (environ 4 points d'OA) dépassent
  nettement les écarts-types, mais les écarts par classe sont plus fragiles.
- L'ablation est mesurée sur le test : elle sert à comprendre la méthode, pas à régler le modèle. Un choix de `k`
  par validation croisée sur l'entraînement serait plus rigoureux.

**Modèle**
- Hyperparamètres de la forêt fixés (100 arbres, profondeur 15), non optimisés.
- Aucune pondération des classes malgré le fort déséquilibre.
- Seule l'information spectrale est utilisée. Les méthodes spectro-spatiales (prise en compte des pixels voisins)
  donnent en général de meilleurs résultats sur ce jeu de données.

**Calcul distribué**
- Spark fonctionne en **mode local** sur une seule machine : le pipeline est distribuable, mais aucun cluster n'a
  été testé. Les gains de temps sur plusieurs machines ne sont pas mesurés.
- Le test de passage à l'échelle réplique des pixels identiques, avec une seule mesure par taille et sur une machine
  partagée : les temps sont indicatifs.
- Les temps incluent le surcoût de Spark, important à cette taille de données. Sur une si petite scène, une
  implémentation non distribuée (scikit-learn) serait probablement plus rapide.

---

## 7. Reproductibilité

```bash
cd projet
uv sync
# puis ouvrir le notebook dans l'IDE avec l'interpréteur .venv/bin/python
```

- Notebook : `notebooks/pipeline_pyspark_pca_rf.ipynb` (environ 15 minutes sur 22 coeurs).
- Prérequis : Java 17+ (testé avec OpenJDK 21), environ 10 Go de mémoire pour le driver Spark, et un compte Kaggle
  pour le téléchargement via `kagglehub`.
- Toutes les graines sont fixées : les splits sont reproductibles. Les temps varient selon la charge de la machine.
