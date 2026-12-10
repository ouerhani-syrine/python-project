# Rapport de projet — Système de recommandation avec LightGCN et BPR

**Thème :** Recommandation de contenu par filtrage collaboratif et apprentissage sur graphe  
**Algorithme étudié :** LightGCN entraîné par Bayesian Personalized Ranking (BPR)  
**Implémentation :** Python, NumPy et SciPy Sparse  
**Auteurs :** Syrine Ouerhani et Tessnim Nouira  
**Emails :** ouerhanisyrin@gmail.com && tessnimnouira@gmail.com

**Année universitaire :** 2026–2027


---

# 1. Objectif du projet

L'objectif de ce projet est de concevoir et d'implémenter un système de recommandation de contenu fondé sur le filtrage collaboratif et l'apprentissage sur graphe.

Le système cherche à prédire les éléments susceptibles d'intéresser un utilisateur à partir de ses interactions précédentes avec les éléments. L'algorithme choisi est LightGCN (*Light Graph Convolutional Network*), entraîné avec la fonction de perte BPR (*Bayesian Personalized Ranking*).

Le projet poursuit quatre objectifs techniques :

1. Représenter les interactions utilisateurs–éléments sous forme d'un graphe biparti.
2. Apprendre des représentations vectorielles (embeddings) des utilisateurs et des éléments par propagation sur le graphe.
3. Optimiser ces représentations afin que les éléments observés soient mieux classés que les éléments non observés.
4. Réduire la consommation mémoire et le coût des opérations en utilisant des structures de données creuses, notamment CSR (*Compressed Sparse Row*).

Une attention particulière est accordée à la limite de la représentation dense : dans un système réel, la plupart des utilisateurs n'interagissent qu'avec une très petite partie du catalogue. Une matrice dense stocke donc un grand nombre de zéros inutiles.

# 2. Définition du problème

## 2.1. Présentation

Un système de recommandation propose à un utilisateur une liste personnalisée d'éléments : produits, films, musiques, articles, vidéos ou cours.

On note :

- \(U=\{u_1,\ldots,u_M\}\) l'ensemble des utilisateurs ;
- \(I=\{i_1,\ldots,i_N\}\) l'ensemble des éléments ;
- \(O^+\subseteq U\times I\) l'ensemble des interactions observées.

La matrice d'interaction \(R\) est définie par :

\[
R_{ui} =
\begin{cases}
1 & \text{si l'interaction }(u,i)\text{ est observée}\\
0 & \text{sinon}
\end{cases}
\]

Le problème consiste à attribuer un score à chaque paire utilisateur–élément, puis à classer les éléments non encore observés afin de retourner les meilleurs candidats.

Une valeur nulle ne signifie pas nécessairement que l'utilisateur n'aime pas l'élément : elle signifie seulement qu'aucune interaction n'est présente dans les données.

## 2.2. Applications

- Commerce électronique : recommander des produits.
- Plateformes vidéo : recommander des films ou vidéos.
- Streaming musical : recommander des chansons ou artistes.
- Réseaux sociaux : proposer des publications ou comptes.
- Formation en ligne : recommander des cours ou ressources pédagogiques.
- Bibliothèques numériques : suggérer des livres ou documents.

## 2.3. Exemples d'algorithmes

| Famille | Algorithmes | Principe |
|---|---|---|
| Filtrage collaboratif mémoire | User-based, Item-based, Similarité cosinus | Exploiter les utilisateurs ou éléments similaires |
| Factorisation matricielle | Matrix Factorization, SVD, ALS | Décomposer la matrice d'interaction en facteurs latents |
| Recommandation neuronale | Neural Collaborative Filtering | Apprendre une fonction non linéaire entre utilisateurs et éléments |
| Apprentissage sur graphe | NGCF, LightGCN | Propager l'information dans un graphe utilisateur–élément |
| Classement pairwise | BPR | Apprendre à classer un élément positif devant un élément non observé |

## 2.4. Pourquoi LightGCN et BPR ?

LightGCN exploite la structure du graphe biparti et transmet l'information entre utilisateurs et éléments connectés. Il utilise une propagation simplifiée, sans transformations non linéaires ni matrices de poids à chaque couche.

BPR fournit l'objectif d'apprentissage adapté au classement personnalisé : pour un utilisateur, un élément observé doit recevoir un score supérieur à celui d'un élément non observé échantillonné.

Les deux méthodes sont complémentaires :

- LightGCN définit la représentation des utilisateurs et des éléments.
- BPR définit comment apprendre ces représentations pour le classement.

# 3. Algorithme ALGO : LightGCN avec BPR et structures creuses

## 3.1. Description formelle

On construit un graphe biparti \(G=(V,E)\), où :

\[
V=U\cup I
\]

Chaque interaction observée entre un utilisateur et un élément crée une arête non orientée.

La matrice d'adjacence du graphe est :

\[
A=
\begin{bmatrix}
0 & R\\
R^T & 0
\end{bmatrix}
\]

La matrice diagonale des degrés est notée \(D\). La matrice d'adjacence normalisée est :

\[
\hat A=D^{-1/2}AD^{-1/2}
\]

Pour un nœud isolé, le coefficient correspondant de \(D^{-1/2}\) est défini comme zéro.

Les embeddings initiaux sont regroupés dans :

\[
E^{(0)}\in\mathbb{R}^{(M+N)\times d}
\]

où \(d\) est la dimension d'embedding.

La propagation LightGCN est :

\[
E^{(k+1)}=\hat A E^{(k)}
\]

Les embeddings finaux sont la moyenne des embeddings de toutes les couches :

\[
E^*=\frac{1}{K+1}\sum_{k=0}^{K}E^{(k)}
\]

On sépare ensuite les embeddings finaux des utilisateurs et des éléments. Le score d'une paire est le produit scalaire :

\[
\hat y_{ui}=(e_u^*)^T e_i^*
\]

Pour chaque triplet d'entraînement \((u,i,j)\) :

- \(i\) est un élément positif observé pour l'utilisateur \(u\) ;
- \(j\) est un élément non observé échantillonné pour cet utilisateur.

La perte BPR est :

\[
L_{BPR}=-\sum_{(u,i,j)\in D}
\ln \sigma(\hat y_{ui}-\hat y_{uj})
\]

avec :

\[
\sigma(x)=\frac{1}{1+e^{-x}}
\]

Une régularisation L2 est ajoutée pour limiter la croissance des embeddings. Dans le programme, la perte est moyennée sur le mini-lot et la régularisation porte sur les embeddings initiaux des utilisateurs et éléments échantillonnés.

## 3.2. Pseudo-code

```text
ALGO LightGCN_BPR(Dataset, K, d, epochs, batch_size)

    Construire le graphe biparti A à partir des interactions
    Calculer les degrés D
    Calculer A_norm = D^(-1/2) * A * D^(-1/2)
    Stocker A_norm sous forme CSR

    Initialiser les embeddings E0

    POUR epoch = 1 À epochs

        Échantillonner un mini-lot de triplets (u, i, j)
        où i est observé et j est non observé pour u

        E[0] = E0

        POUR k = 0 À K-1
            E[k+1] = A_norm * E[k]
        FIN POUR

        E_final = moyenne(E[0], ..., E[K])

        Calculer les scores y_ui et y_uj
        Calculer la perte BPR et la régularisation

        Calculer le gradient par rapport à E_final
        Rétropropager le gradient à travers les K couches
        Ajouter le gradient de régularisation

        Mettre à jour E0 par descente de gradient

    FIN POUR

    POUR chaque utilisateur cible u
        Calculer les scores des éléments
        Exclure les éléments déjà observés
        Trier les scores par ordre décroissant
        Retourner les Top-N éléments
    FIN POUR
```

## 3.3. Description détaillée des étapes

### Étape 1 — Préparation des interactions

Chaque interaction est convertie en indices entiers. Par exemple, `User1` peut être associé à l'indice 0 et l'élément `A` à l'indice 0 dans son propre espace d'indices.

Les indices des éléments sont décalés de \(M\) lorsqu'ils sont placés dans le graphe combiné, afin de distinguer les nœuds utilisateurs des nœuds éléments.

### Étape 2 — Construction du graphe

Pour chaque interaction \((u,i)\), on ajoute deux coefficients non nuls :

\[
A_{u,M+i}=1,\quad A_{M+i,u}=1
\]

On obtient un graphe biparti symétrique.

### Étape 3 — Normalisation

On calcule les degrés des nœuds puis la normalisation symétrique :

\[
\hat A=D^{-1/2}AD^{-1/2}
\]

Cette normalisation réduit l'effet des différences de degrés entre les nœuds.

### Étape 4 — Propagation

Les embeddings sont propagés à travers le graphe. Un utilisateur reçoit indirectement de l'information provenant des éléments avec lesquels il est connecté et des autres utilisateurs connectés à ces éléments.

### Étape 5 — Échantillonnage BPR

On choisit un utilisateur, un élément positif et un élément négatif échantillonné parmi les éléments non observés par cet utilisateur.

### Étape 6 — Calcul de la perte

On calcule les scores positif et négatif, puis leur différence. La fonction BPR pénalise les cas où le score positif n'est pas suffisamment supérieur au score négatif.

### Étape 7 — Optimisation

On calcule les gradients, on les rétropropage à travers la propagation LightGCN et on met à jour les embeddings initiaux par descente de gradient.

### Étape 8 — Recommandation

Après l'entraînement, on calcule les scores des éléments candidats, on exclut les éléments déjà observés et on retourne les \(N\) meilleurs scores.

## 3.4. Illustration par une exécution à la main

Considérons quatre utilisateurs et quatre éléments :

| Utilisateur | A | B | C | D |
|---|---:|---:|---:|---:|
| User1 | 1 | 1 | 0 | 1 |
| User2 | 1 | 1 | 1 | 0 |
| User3 | 0 | 0 | 1 | 1 |
| Target | 1 | 1 | 0 | 0 |

Pour `Target`, les éléments positifs sont A et B. Les éléments C et D sont non observés.

Un triplet possible est :

\[
(Target,A,C)
\]

Supposons, uniquement pour illustrer le calcul, que le modèle produise :

\[
\hat y_{Target,A}=0.8,\qquad
\hat y_{Target,C}=0.3
\]

La différence est :

\[
x=0.8-0.3=0.5
\]

La probabilité pairwise est :

\[
\sigma(0.5)=\frac{1}{1+e^{-0.5}}\approx0.6225
\]

La perte est :

\[
-\ln(0.6225)\approx0.4741
\]

Le modèle cherchera à réduire cette perte en augmentant le score de A par rapport à celui de C.

Ces scores sont des valeurs hypothétiques destinées à illustrer BPR ; ils ne sont pas des résultats mesurés sur le programme.

## 3.5. Avantages et inconvénients

**Avantages**

- Exploite les relations indirectes du graphe.
- Adapté aux interactions implicites.
- LightGCN possède une propagation relativement simple.
- BPR optimise directement un objectif de classement.
- CSR évite de stocker les zéros de la matrice d'adjacence.
- La propagation ne nécessite pas de construire une matrice dense \(P\).

**Inconvénients**

- Les interactions non observées sont considérées comme négatives lors de l'échantillonnage, alors qu'elles peuvent être des préférences inconnues.
- Le choix du nombre de couches, de la dimension des embeddings et du taux d'apprentissage influence les résultats.
- Le graphe et les embeddings peuvent devenir volumineux à très grande échelle.
- Le système dépend de la qualité et de la quantité des interactions.
- Un nouvel utilisateur ou un nouvel élément sans interaction pose le problème du démarrage à froid (*cold start*).

# 4. Analyse de l'algorithme

## 4.1. Structures de données

| Structure | Rôle | Représentation |
|---|---|---|
| Liste des utilisateurs | Identifier les utilisateurs | Liste Python |
| Liste des éléments | Identifier les éléments | Liste Python |
| Dictionnaire utilisateur–indice | Accès rapide à l'indice | `dict` |
| Dictionnaire élément–indice | Accès rapide à l'indice | `dict` |
| Interactions positives | Stocker les interactions observées | Liste de tuples |
| Ensemble des éléments positifs | Éviter les doublons et filtrer | `set` |
| Graphe normalisé | Stocker les connexions | Matrice SciPy CSR |
| Embeddings initiaux | Paramètres entraînables | Tableau NumPy dense |
| Embeddings propagés | Représentations calculées | Tableaux NumPy denses |

**Pourquoi les embeddings restent-ils denses ?**

La matrice du graphe est creuse, mais les embeddings possèdent généralement des valeurs non nulles dans presque toutes leurs dimensions. Les stocker en dense est donc approprié dans cette architecture.

## 4.2. CSR : Compressed Sparse Row

CSR stocke une matrice creuse à l'aide de trois tableaux principaux :

- `data` : valeurs non nulles ;
- `indices` : indices des colonnes correspondantes ;
- `indptr` : positions de début et de fin de chaque ligne.

Pour une matrice avec \(n\) lignes et \(z\) valeurs non nulles, en utilisant des valeurs float32 et des indices int32, la mémoire approximative est :

\[
S_{CSR}\approx 8z+4(n+1)\text{ octets}
\]

La mémoire d'une matrice dense float32 est :

\[
S_{dense}=4n^2\text{ octets}
\]

Les tailles exactes dépendent du type d'indices et de la bibliothèque. SciPy peut utiliser des indices de 64 bits lorsque cela est nécessaire.

## 4.3. Diagramme de classes

```mermaid
classDiagram
    class RecommendationDataset {
        +users
        +items
        +interactions
        +user_to_idx
        +item_to_idx
        +get_interactions()
        +get_user_positive_items(user)
    }

    class LightGCN {
        +norm_adj
        +E0
        +num_layers
        +build_normalized_adjacency()
        +propagate()
        +sample_triplets()
        +train()
        +score_all_items(user)
        +recommend(user, top_n)
    }

    RecommendationDataset <-- LightGCN : utilise
```

## 4.4. Sous-programmes

| Sous-programme | Fonction |
|---|---|
| `_build_normalized_adjacency()` | Construire et normaliser le graphe CSR |
| `propagate()` | Calculer les embeddings finaux LightGCN |
| `_sample_triplets()` | Générer les triplets BPR |
| `train()` | Calculer la perte, les gradients et mettre à jour les embeddings |
| `score_all_items()` | Calculer les scores d'un utilisateur |
| `recommend()` | Retourner les Top-N éléments non observés |

## 4.5. Complexité spatiale

Notations :

- \(M\) : nombre d'utilisateurs ;
- \(N\) : nombre d'éléments ;
- \(V=M+N\) : nombre total de nœuds ;
- \(E\) : nombre d'interactions ;
- \(d\) : dimension des embeddings ;
- \(K\) : nombre de couches ;
- \(B\) : taille du mini-lot.

Pour le graphe biparti non orienté, il existe \(2E\) coefficients non nuls dans l'adjacence.

La représentation CSR nécessite :

\[
O(V+E)
\]

Les embeddings nécessitent :

\[
O(Vd)
\]

Les embeddings des couches peuvent nécessiter temporairement :

\[
O(KVd)
\]

La complexité spatiale principale est donc :

\[
\boxed{O(V+E+KVd)}
\]

Dans l'implémentation, la liste des couches est conservée pendant la propagation, tandis que l'entraînement conserve aussi les gradients et les embeddings intermédiaires. La mémoire réelle inclut ces constantes supplémentaires.

À comparer à une représentation dense du graphe :

\[
O(V^2)
\]

et à la matrice de propagation dense \(P\) de l'ancienne version, qui nécessitait également :

\[
O(V^2)
\]

## 4.6. Complexité temporelle

Une multiplication sparse-dense entre une matrice CSR ayant \(O(E)\) coefficients non nuls et une matrice d'embeddings de taille \(V\times d\) coûte :

\[
O(Ed)
\]

Pour \(K\) couches, la propagation coûte :

\[
O(KEd)
\]

L'agrégation des couches coûte :

\[
O(KVd)
\]

Le calcul BPR pour un mini-lot de taille \(B\) coûte :

\[
O(Bd)
\]

La rétropropagation à travers le graphe coûte également :

\[
O(KEd)
\]

La complexité dominante d'une époque, avec un recalcul de la propagation, est donc :

\[
\boxed{O(KEd+KVd+Bd)}
\]

Le terme \(O(KEd)\) domine généralement lorsque le graphe est suffisamment grand.

Pour la recommandation d'un utilisateur, le calcul des scores sur tous les éléments coûte \(O(Nd)\), puis le tri complet coûte \(O(N\log N)\). Une sélection Top-N optimisée peut éviter le tri complet.

**Remarque :** cette analyse suppose une multiplication sparse-dense avec un nombre de coefficients non nuls proportionnel au nombre d'interactions. Les temps réels dépendent aussi du matériel, des formats d'indices, de la distribution des degrés et de l'implémentation SciPy.

# 5. Implémentation des structures de données et de l'algorithme ALGO

## 5.1. Environnement

- Python 3.10 ou supérieur recommandé.
- NumPy : calcul numérique et embeddings.
- SciPy : matrices creuses et opérations CSR.
- Matplotlib : visualisation des résultats expérimentaux.

Installation :

```bash
pip install -r requirements.txt
```

## 5.2. Organisation du projet

```text
lightgcn_sparse_project/
│
├── dataset.py
├── lightgcn_sparse.py
├── lightgcn_dense_reference.py
├── main.py
├── benchmark.py
├── requirements.txt
├── README.md
└── rapport.md
```

## 5.3. Implémentation du dataset

Le fichier `dataset.py` contient la classe `RecommendationDataset`.

Elle définit les utilisateurs, les éléments et les interactions. Elle construit également les dictionnaires permettant de convertir les identifiants en indices entiers.

Les interactions positives sont stockées sous forme de liste de tuples et d'ensembles Python.

## 5.4. Implémentation du graphe creux

Dans `lightgcn_sparse.py`, la méthode `_build_normalized_adjacency()` :

1. Parcourt les interactions.
2. Ajoute les arêtes dans les deux sens.
3. Construit une matrice COO temporaire.
4. Convertit la matrice en CSR.
5. Calcule les degrés.
6. Construit la matrice diagonale de normalisation.
7. Retourne la matrice normalisée CSR.

L'utilisation de COO facilite la construction à partir de coordonnées. CSR est ensuite adapté aux multiplications répétées par les embeddings.

## 5.5. Implémentation de LightGCN

La méthode `propagate()` calcule successivement :

\[
E^{(1)},E^{(2)},\ldots,E^{(K)}
\]

Elle utilise l'opération :

```python
current = self.norm_adj @ current
```

Il s'agit d'une multiplication entre une matrice creuse et une matrice dense. La matrice d'adjacence n'est pas convertie en dense.

## 5.6. Implémentation de BPR

La méthode `train()` :

1. Échantillonne les triplets.
2. Calcule les embeddings propagés.
3. Calcule les scores positifs et négatifs.
4. Calcule la perte BPR.
5. Calcule la régularisation.
6. Calcule les gradients.
7. Rétropropage les gradients dans les couches LightGCN.
8. Met à jour les embeddings initiaux.

La mise à jour est :

\[
E^{(0)}\leftarrow E^{(0)}-\alpha\nabla_{E^{(0)}}L
\]

La version fournie implémente explicitement cette rétropropagation avec NumPy et SciPy, sans utiliser un framework d'autodifférentiation.

## 5.7. Exécution

```bash
python main.py
```

Le programme affiche les informations du dataset, la matrice normalisée sur le petit exemple, la mémoire occupée par le graphe CSR, les pertes d'entraînement et les recommandations.

**Important :** l'affichage avec `.toarray()` dans `main.py` est uniquement destiné au petit exemple pédagogique. Il ne faut jamais convertir un grand graphe en matrice dense pour l'entraînement.

# 6. Implémentation de l'algorithme ALG : version de référence dense

Afin de comprendre l'amélioration apportée par les structures creuses, une deuxième implémentation de référence est proposée dans `lightgcn_dense_reference.py`.

Cette version construit une matrice d'adjacence dense et effectue la propagation avec les opérations matricielles NumPy classiques.

Elle est utile pour :

- vérifier les résultats numériques sur de petits graphes ;
- illustrer le fonctionnement mathématique de LightGCN ;
- comparer le stockage dense et CSR ;
- mettre en évidence les limites mémoire de la version dense.

Elle ne doit pas être utilisée pour les graphes de grande taille.

La comparaison des deux implémentations doit porter sur les mêmes données et les mêmes embeddings initiaux.

On peut vérifier que :

\[
E^*_{dense}\approx E^*_{CSR}
\]

Les petites différences éventuelles sont dues à l'ordre des opérations en virgule flottante.

# 7. Implémentation avec des structures de données et bibliothèques existantes

## 7.1. Utilisation de SciPy Sparse

SciPy propose plusieurs formats de matrices creuses :

| Format | Utilisation principale |
|---|---|
| COO | Construction à partir de coordonnées |
| CSR | Multiplication par des matrices denses et accès par lignes |
| CSC | Accès efficace par colonnes |
| DOK | Construction et modification élément par élément |
| LIL | Construction progressive par lignes |

Dans notre projet :

- COO est utilisé pour construire le graphe.
- CSR est utilisé pour stocker le graphe et effectuer la propagation.
- `scipy.sparse.diags` permet de construire la matrice diagonale de normalisation.

## 7.2. Comparaison avec une bibliothèque de haut niveau

Une autre possibilité est d'utiliser un framework de recommandation comme **RecBole**, qui propose des modèles de recommandation et des implémentations de LightGCN.

RecBole permet notamment de configurer les données, l'entraînement, les paramètres du modèle et l'évaluation à travers une infrastructure déjà construite.

Notre implémentation a un objectif pédagogique : rendre visibles les opérations de propagation, le calcul de la perte BPR et la rétropropagation des gradients.

Une implémentation de haut niveau réduit le travail de développement, mais masque une partie des détails internes. Il est donc intéressant de comparer les résultats avec les mêmes données, le même découpage entraînement/test et des paramètres aussi proches que possible.

# 8. Résultats expérimentaux

## 8.1. Résultat textuel

Sur le petit dataset pédagogique, l'utilisateur `Target` possède déjà les interactions A et B.

Le système doit donc retourner uniquement C et D comme éléments candidats.

Exemple de sortie attendue :

```text
Recommendations for Target:
    Item C: score=...
    Item D: score=...
```

L'ordre et les scores exacts sont déterminés par l'entraînement. Il ne faut pas considérer une seule exécution sur quatre utilisateurs comme une preuve de performance générale.

## 8.2. Exemple de visualisation

Une visualisation des scores peut être réalisée avec Matplotlib :

```python
import matplotlib.pyplot as plt

recommendations = model.recommend("Target", top_n=2)

items = [x[0] for x in recommendations]
scores = [x[1] for x in recommendations]

plt.bar(items, scores)
plt.xlabel("Éléments recommandés")
plt.ylabel("Score de recommandation")
plt.title("Top-2 recommandations pour Target")
plt.show()
```

Les scores sont des scores de classement, pas des probabilités calibrées.

## 8.3. Impression étape par étape

Pendant l'entraînement, `train()` affiche périodiquement :

```text
Epoch    1/300 | BPR=... | Reg=... | Total=...
Epoch   50/300 | BPR=... | Reg=... | Total=...
Epoch  100/300 | BPR=... | Reg=... | Total=...
...
```

Interprétation :

- `BPR` : perte de classement.
- `Reg` : pénalité de régularisation.
- `Total` : somme des deux.

Une baisse de la perte d'entraînement indique que le modèle optimise son objectif, mais ne garantit pas à elle seule de bonnes recommandations sur des interactions jamais vues.

## 8.4. Étude de l'efficacité et de la scalabilité

Le fichier `benchmark.py` construit un graphe synthétique et compare :

1. La mémoire de la matrice CSR.
2. La mémoire théorique de la matrice dense.
3. Le temps d'une multiplication CSR par les embeddings.
4. Le temps d'une multiplication dense.
5. L'écart numérique entre les deux résultats.

Exécution :

```bash
python benchmark.py
```

Le script produit :

- `storage_comparison.png`
- `multiplication_time.png`
- `benchmark_results.txt`

Les graphiques sont générés à partir des mesures de la machine sur laquelle le script est exécuté.

### Mesure illustrative obtenue avec le script fourni

Une exécution du benchmark synthétique fourni a été réalisée dans l’environnement de préparation du projet avec 4 000 nœuds, 15 000 interactions (soit 30 000 coefficients non nuls dans le graphe non orienté) et des embeddings de dimension 32. Les mesures observées sont :

| Mesure | CSR | Dense |
|---|---:|---:|
| Stockage de l’adjacence | 0,244 MiB | 61,035 MiB |
| Temps d’une multiplication | 0,000279 s | 0,011697 s |

Le stockage dense était environ 250,5 fois plus important dans cet essai. L’écart maximal entre les résultats des multiplications était de 0,00000286. La construction CSR a pris environ 0,001054 s.

Ces chiffres sont un exemple mesuré sur un environnement donné, pour une seule exécution et une génération de données synthétique. Ils ne constituent pas une garantie de performance sur l’ordinateur de l’étudiant. Il faut relancer `python benchmark.py` sur la machine de travail et remplacer ou compléter ces mesures. Le temps d’une seule multiplication est particulièrement sensible au cache, à la charge système et au nombre de répétitions.

Figures générées par le benchmark :

- `storage_comparison.png` : comparaison de la mémoire occupée.
- `multiplication_time.png` : comparaison du temps d’une multiplication.

### Illustration théorique du stockage

Pour une matrice carrée de \(V\) nœuds et \(z\) coefficients non nuls :

\[
S_{dense}=4V^2
\]

\[
S_{CSR}\approx 8z+4(V+1)
\]

avec float32 et indices int32.

La représentation CSR devient particulièrement intéressante lorsque \(z\ll V^2\).

### Limites du benchmark

Les temps de multiplication dépendent de l'ordinateur, de la version de NumPy/SciPy, du processeur, du nombre de threads et de la distribution des interactions.

Un seul temps de mesure ne suffit pas pour établir une conclusion robuste. Pour une étude plus sérieuse, il est recommandé de répéter chaque expérience plusieurs fois et de présenter la médiane.

Le benchmark fourni utilise un graphe synthétique de taille modérée, car il convertit également la matrice en dense. Il ne faut pas augmenter arbitrairement la taille de ce test : la version dense peut rapidement épuiser la mémoire.

## 8.5. Évaluation de la qualité des recommandations

Pour mesurer la qualité du modèle, il faut séparer les interactions en ensembles d'entraînement et de test, sans utiliser les interactions de test dans le graphe d'entraînement.

Les métriques recommandées sont :

### Precision@K

\[
Precision@K=
\frac{\text{nombre d'éléments pertinents dans Top-K}}{K}
\]

### Recall@K

\[
Recall@K=
\frac{\text{nombre d'éléments pertinents dans Top-K}}
{\text{nombre total d'éléments pertinents du test}}
\]

### NDCG@K

NDCG tient compte de la position des éléments pertinents dans la liste recommandée. Un élément pertinent placé en haut de la liste contribue davantage qu'un élément placé plus bas.

Le dataset de démonstration est trop petit pour fournir une évaluation statistique fiable. Une expérimentation pertinente nécessite un dataset plus volumineux, par exemple MovieLens ou un dataset e-commerce tel qu'Olist, après définition précise des interactions positives.

# 9. Comparaison avec une autre implémentation Python

La comparaison peut être menée entre :

- notre version LightGCN + BPR utilisant NumPy et SciPy CSR ;
- une implémentation existante de LightGCN, par exemple celle disponible dans RecBole.

| Critère | Notre implémentation | RecBole |
|---|---|---|
| Objectif | Compréhension et expérimentation | Framework de recommandation |
| Propagation | Implémentée explicitement | Implémentée dans le modèle |
| Fonction BPR | Implémentée explicitement | Disponible selon le modèle/configuration |
| Gestion du graphe | SciPy CSR | Structures et opérations du framework |
| Optimisation | Gradient calculé manuellement | Entraînement avec PyTorch |
| Évaluation | À programmer dans le projet | Outils d'évaluation intégrés |
| Facilité de modification | Forte pour l'apprentissage | Forte dans le cadre du framework |
| Transparence pédagogique | Très élevée | Plus abstraite |

Pour une comparaison expérimentale juste :

1. Utiliser le même dataset.
2. Utiliser exactement le même découpage entraînement/test.
3. Fixer la même dimension d'embedding.
4. Fixer le même nombre de couches.
5. Utiliser la même stratégie de négatifs si possible.
6. Comparer Recall@K, Precision@K et NDCG@K.
7. Comparer le temps d'entraînement et la mémoire.
8. Documenter les versions logicielles et le matériel.

Les résultats de RecBole doivent être obtenus en exécutant réellement son modèle. Aucun résultat chiffré n'est inventé dans ce rapport.

# 10. Conclusion

Ce projet a permis d'étudier la conception d'un système de recommandation basé sur LightGCN et BPR.

La première implémentation utilisait des matrices denses pour représenter le graphe et calculer la propagation. Cette solution est simple à comprendre sur un petit exemple, mais elle devient coûteuse en mémoire lorsque le nombre d'utilisateurs et d'éléments augmente.

La nouvelle implémentation utilise une matrice d'adjacence creuse au format CSR avec SciPy. Elle évite de stocker les zéros et réalise la propagation par multiplication sparse-dense. Elle évite également la construction d'une matrice de propagation complète \(P\), qui pourrait devenir dense.

BPR permet d'apprendre à classer les éléments observés devant les éléments non observés échantillonnés. L'optimisation des embeddings est réalisée par descente de gradient, avec rétropropagation à travers les couches de propagation LightGCN.

Cette solution améliore la représentation mémoire et rend l'approche plus adaptée aux graphes creux de grande taille. Elle ne supprime toutefois pas toutes les limites de scalabilité : le coût de propagation dépend encore du nombre d'interactions, de la dimension des embeddings et du nombre de couches.

Enfin, une évaluation sur un dataset plus important, avec un découpage entraînement/test et des métriques de classement, est nécessaire pour conclure sur la qualité réelle des recommandations.

---

# Références bibliographiques

1. He, X., Deng, K., Wang, X., Li, Y., Zhang, Y., & Wang, M. (2020). *LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation*. SIGIR 2020. https://arxiv.org/abs/2002.02126
2. Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009). *BPR: Bayesian Personalized Ranking from Implicit Feedback*. UAI 2009. https://arxiv.org/abs/1205.2618
3. SciPy Documentation — Sparse matrices: https://docs.scipy.org/doc/scipy/reference/sparse.html
4. NumPy Documentation: https://numpy.org/doc/
5. RecBole Documentation: https://recbole.io/
