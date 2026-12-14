# 📚 Guide des Algorithmes & Datasets Recommandés

Ce document explique tous les algorithmes implémentés dans **Dual-Engine ML Studio** (Anomaly Detection, Time Series Forecasting, Manifold Learning) ainsi que les datasets recommandés du dossier `Datasets/`.

---

## 1. 🔍 Détection d'Anomalies (Anomaly Detection)

L'objectif est d'identifier automatiquement les observations rares ou aberrantes (*outliers*) sans étiquettes préalables (apprentissage non supervisé).

| Algorithme | Principe Mathématique | Hyperparamètres Clés | Points Forts |
|---|---|---|---|
| **One-Class SVM (`OneClassSVM`)** | Apprend une frontière de décision non-linéaire (hyperplan dans l'espace noyau) englobant la majorité des données normales. | `kernel` (`rbf`, `linear`, `poly`), `nu` (proportion max d'anomalies), `gamma` | Très efficace sur des frontières complexes et non-convexes. |
| **Isolation Forest (`IsolationForest`)** | Construit des arbres de partitionnement aléatoire ; les anomalies sont isolées en beaucoup moins de coupures (profondeur moyenne plus faible). | `n_estimators`, `contamination`, `max_samples` | Très rapide ($O(N \log N)$), gère bien la haute dimension. |
| **Local Outlier Factor (`LocalOutlierFactor`)** | Compare la densité locale d'un point à celle de ses $K$ plus proches voisins. Un point en zone peu dense entouré de voisins denses est un outlier. | `n_neighbors` ($K$), `contamination`, `metric` | Détecte les anomalies **locales** même si les clusters ont des densités différentes. |
| **Elliptic Envelope (`EllipticEnvelope`)** | Ajuste une ellipse de covariance robuste (MCD) autour du cœur des données et calcule la **distance de Mahalanobis**. | `contamination`, `support_fraction` | Optimal lorsque les données normales suivent une distribution approximativement gaussienne. |
| **Consensus Ensemble** | Normalise les scores par rang ($[0, 1]$) et combine les 4 détecteurs par vote majoritaire ($\ge 2$ accords). | — | Réduit les faux positifs individuels en croisant 4 approches différentes. |

### 📁 Datasets Suggérés dans `Datasets/` pour l'Anomaly Detection
- **`Datasets/weather-dataset/weatherHistory.csv`** : Séries horaires météo (Température, Humidité, Pression, Vitesse du vent) — idéal pour détecter les pics climatiques ou erreurs de capteurs (ex. pression à 0).
- **`Datasets/ElectricalLoad/ElectricalLoad/continuous dataset.csv`** : Charge électrique nationale — détecte les pics de consommation anormaux ou jours fériés atypiques.
- **`Datasets/parkinson/parkinson/data1.csv`** & **`data2.csv`** : Mesures biomédicales — utile pour repérer des profils patients atypiques.
- **`Datasets/Heart_Attack_Analysis/heart.csv`** & **`Datasets/heartdiseasedatasetcomprehensive/`** : Données cliniques cardiovasculaires.

---

## 2. 📈 Prévision Temporelle (Time Series Forecasting)

Le studio transforme la série temporelle en problème de régression supervisée via **Fenêtrage Glissant (*Sliding Window*)** :
- **Entrées ($X$)** : Les $W$ valeurs passées (`lag_(t-W+1) … lag_(t)`) + statistiques glissantes (`mean`, `std`, `min`, `max`) + variables exogènes en mode **Multivarié** (ou uniquement la cible en mode **Univarié**).
- **Sorties ($y$)** : Valeur future à $t+1$ (ou vecteur multi-step $t+1 \dots t+H$ pour $H \in \{3, 6, 12, 24\}$).

### 🏛️ Modèles Classiques
| Algorithme | Principe | Tuning Automatique | Quand l'utiliser ? |
|---|---|---|---|
| **KNN Regressor** | Prédit la moyenne (ou moyenne pondérée par la distance) des $K$ fenêtres passées les plus similaires (avec `StandardScaler`). | Teste plusieurs $K \in \{2, 3, 4, 5, 6\}$ et sélectionne le meilleur $K$. | Séries très périodiques/répétitives (cycles journaliers ou hebdomadaires). |
| **SVM Regressor (`SVR`)** | Trouve une fonction lisse dans un tube de tolérance $\epsilon$ via noyau (`rbf`, `linear`, `poly`, `sigmoid`) avec `StandardScaler`. | Teste plusieurs noyaux (`RBF`, `Linear`, `Poly`, `Sigmoid`) et sélectionne le meilleur. | Tendances linéaires ou non-linéaires régulières sans trop de bruit. |
| **Decision Tree Regressor** | Partitionne récursivement l'espace des lags par règles seuils (`if lag_t <= s`). | `max_depth`, `min_samples_split` | Rapide et interprétable, sert de référence (*baseline*) avant les ensembles. |

### 🚀 Modèles Ensemblistes
| Algorithme | Principe | Hyperparamètres Clés | Points Forts |
|---|---|---|---|
| **XGBoost Regressor** | *Gradient Boosting* régularisé construisant des arbres séquentiels pour corriger les erreurs résiduelles. | `n_estimators`, `max_depth`, `learning_rate` | Très haute précision sur données tabulaires et séries fenêtrées. |
| **LightGBM Regressor** | *Gradient Boosting* par histogrammes et croissance *leaf-wise* (`num_leaves`). | `n_estimators`, `num_leaves`, `learning_rate` | Extrêmement rapide sur de grands historiques, excellente précision. |
| **Random Forest Regressor** | *Bagging* de nombreux arbres décorrélés (supporte nativement le multi-step 2D). | `n_estimators`, `max_depth` | Très robuste au sur-apprentissage (*overfitting*) et au bruit. |

### 📁 Datasets Suggérés dans `Datasets/` pour le Forecasting
- **`Datasets/ElectricalLoad/ElectricalLoad/continuous dataset.csv`** : Série horaire de demande électrique (`nat_demand`) — **idéal** pour tester `W = 3, 6, 9, 12, 24` et multi-horizon `H = 3, 6, 12, 24` (cycles journaliers de 24h très nets).
- **`Datasets/weather-dataset/weatherHistory.csv`** : Prévision de `Temperature (C)` ou `Humidity` (univarié ou multivarié).
- **`Datasets/pvdatasets/DataSet1Power.xlsx`** & **`DataSet2PVPower.xlsx`** : Production photovoltaïque (forte saisonnalité diurne).
- **`Datasets/solar irradiance/solar irradiance/`** : Irradiance solaire horaire.
- **`Datasets/trafficdatasets/DataR1.xlsx`** & **`DataR2.xlsx`** : Flux de trafic routier.
- **`Datasets/Covid19/covid19.csv`** & **`new_data_covid.csv`** : Évolution épidémiologique temporelle.

---

## 3. 🧠 Manifold Learning (Réduction de Dimension Non-Linéaire)

Contrairement à la PCA linéaire, le **Manifold Learning** projette des données de très haute dimension (ex. images IRM `32×32 = 1,024` pixels) vers **2D ou 3D** tout en préservant la géométrie non-linéaire (*variété / manifold*).

| Algorithme | Principe | Options Comparées (Auto-Best) | Ce qu'il préserve |
|---|---|---|---|
| **MDS (`MDS`)** | Cherche une projection 2D/3D dont les distances euclidiennes reproduisent les distances (ou rangs) de l'espace d'origine. | **Metric MDS** vs **Non-Metric MDS** | Distances **globales** entre toutes les paires de points. |
| **Kernel PCA (`KernelPCA`)** | Applique l'astuce du noyau (*Kernel Trick*) pour projeter non-linéairement dans un espace de Hilbert puis extrait les composantes principales. | Noyaux **`RBF`**, **`Poly`**, **`Cosine`**, **`Sigmoid`** | Structure globale non-linéaire selon la géométrie du noyau choisi. |
| **t-SNE (`TSNE`)** | Modélise les probabilités de voisinage (Gaussienne en haute dim., loi de Student-$t$ en basse dim.) et minimise la divergence KL. | `perplexity` (équilibre local/global), `max_iter` | Voisinages **locaux** : forme des clusters visuellement très séparés. |
| **Isomap (`Isomap`)** | Construit un graphe des $K$ plus proches voisins, calcule les **distances géodésiques** (plus courts chemins) sur le graphe, puis applique un MDS classique. | Plage de **`K = 5, 10, 15, 20, 30`** | Géométrie intrinsèque (distances géodésiques le long de la variété). |

### 📊 Métriques d'Évaluation des Variétés
- **Trustworthiness ($0 \to 1$, ↑)** : Les points proches en 2D/3D étaient-ils vraiment proches en haute dimension ? (évite les faux voisins).
- **Continuity ($0 \to 1$, ↑)** : Les points proches en haute dimension restent-ils proches en 2D/3D ? (évite les déchirures).
- **Distance Correlation ($-1 \to 1$, ↑)** : Corrélation de Spearman entre les distances globales originales et projetées.
- **Silhouette Score ($-1 \to 1$, ↑)** : Qualité de séparation des classes connues dans l'espace projeté.
- **5-NN Accuracy ($\%$, ↑)** : Précision d'un classifieur 5-NN entraîné directement sur les coordonnées 2D réduites.

### 📁 Datasets Suggérés dans `Datasets/` pour le Manifold Learning
- **`Datasets/Alzheimer's Dataset/Alzheimer_s Dataset`** *(Recommandé — Images IRM)* : **6,400 scans IRM cérébraux** répartis en 4 classes cliniques (`NonDemented`, `VeryMildDemented`, `MildDemented`, `ModerateDemented`) — permet de visualiser la séparation des stades de démence en 2D et 3D.
- **`Datasets/alcohol/alcohol/alcohol.csv`** : Données tabulaires multivariées de capteurs/chimie — idéal pour comparer la séparation des classes sur données tabulaires.
- **`Datasets/heartdiseasedatasetcomprehensive/`** & **`Datasets/parkinson/parkinson/data1.csv`** : Jeux médicaux multi-caractéristiques pour visualiser les clusters cliniques en 3D.
