# Algorithms & Recommended Datasets Guide

This document explains all algorithms implemented in **ML Studio** (Anomaly Detection, Time Series Forecasting, and Manifold Learning) along with the recommended datasets from the `Datasets/` directory.

---

## 1. Anomaly Detection

The goal is to automatically identify rare or anomalous observations (*outliers*) without prior labels (unsupervised learning).

| Algorithm | Mathematical Principle | Key Hyperparameters | Strengths |
|---|---|---|---|
| **One-Class SVM (`OneClassSVM`)** | Learns a non-linear decision boundary (hyperplane in kernel space) enclosing the majority of normal data points. | `kernel` (`rbf`, `linear`, `poly`, `sigmoid`), `nu` (max anomaly fraction), `gamma` (`scale`, `auto`, `0.01`, `0.1`, `1.0`) | Very effective on complex, non-convex boundaries. Multi-kernel and multi-gamma tuning auto-selects the best variant via Jaccard consensus. |
| **Isolation Forest (`IsolationForest`)** | Builds random partitioning trees; anomalies are isolated in far fewer splits (shorter average path length). | `n_estimators`, `contamination`, `max_samples` | Very fast ($O(N \log N)$), scales well to high-dimensional data. |
| **Local Outlier Factor (`LocalOutlierFactor`)** | Compares a point's local density to that of its $K$ nearest neighbors. A point in a sparse region surrounded by dense neighbors is flagged as an outlier. | `n_neighbors` ($K$), `contamination`, `metric` | Detects **local** anomalies even when clusters have varying densities. |
| **Elliptic Envelope (`EllipticEnvelope`)** | Fits a robust covariance ellipse (Minimum Covariance Determinant) around the core of the data and computes **Mahalanobis distance**. | `contamination`, `support_fraction` | Optimal when normal data follows an approximately Gaussian distribution. |
| **Consensus Ensemble** | Rank-normalizes scores to $[0, 1]$ and combines all 4 detectors via majority voting ($\ge 2$ agreements). | — | Reduces individual false positives by cross-validating across 4 distinct approaches. |

### Suggested Datasets in `Datasets/` for Anomaly Detection
- **`Datasets/weather-dataset/weatherHistory.csv`**: Hourly weather series (Temperature, Humidity, Pressure, Wind Speed) — ideal for detecting weather spikes or sensor errors (e.g., pressure readings equal to 0).
- **`Datasets/ElectricalLoad/ElectricalLoad/continuous dataset.csv`**: National electrical load — detects abnormal consumption spikes or atypical holiday patterns.
- **`Datasets/parkinson/parkinson/data1.csv`** & **`data2.csv`**: Biomedical measurements — useful for spotting atypical patient profiles.
- **`Datasets/Heart_Attack_Analysis/heart.csv`** & **`Datasets/heartdiseasedatasetcomprehensive/`**: Cardiovascular clinical data.

---

## 2. Time Series Forecasting

The studio transforms a time series into a supervised regression problem using a **Sliding Window**:
- **Inputs ($X$)**: The $W$ past values (`lag_(t-W+1) ... lag_(t)`) + rolling statistics (`mean`, `std`, `min`, `max`) + exogenous features in **Multivariate** mode (or target-only in **Univariate** mode).
- **Outputs ($y$)**: Future value at $t+1$ (or multi-step vector $t+1 \dots t+H$ for $H \in \{3, 6, 12, 24\}$).

### Classical Models
| Algorithm | Principle | Automatic Tuning | When to Use |
|---|---|---|---|
| **KNN Regressor** | Predicts the mean (or distance-weighted mean) of the $K$ most similar historical windows (with `StandardScaler`). | Tests multiple $K \in \{2, 3, 4, 5, 6\}$ and selects the best $K$. | Highly periodic/repetitive series (daily or weekly cycles). |
| **SVM Regressor (`SVR`)** | Fits a smooth function within an $\epsilon$-insensitive tube using a kernel (`rbf`, `linear`, `poly`, `sigmoid`) with `StandardScaler`. | Tests multiple kernels (`RBF`, `Linear`, `Poly`, `Sigmoid`) and selects the best one. | Smooth linear or non-linear trends with moderate noise. |
| **Decision Tree Regressor** | Recursively partitions the lag feature space using threshold rules (`if lag_t <= s`). | `max_depth`, `min_samples_split` | Fast and interpretable; serves as a baseline against ensemble models. |

### Ensemble Models
| Algorithm | Principle | Key Hyperparameters | Strengths |
|---|---|---|---|
| **XGBoost Regressor** | Regularized gradient boosting that builds sequential trees to correct residual errors. | `n_estimators`, `max_depth`, `learning_rate` | Very high accuracy on tabular and windowed time-series features. |
| **LightGBM Regressor** | Histogram-based gradient boosting with leaf-wise tree growth (`num_leaves`). | `n_estimators`, `num_leaves`, `learning_rate` | Extremely fast on large histories with strong predictive accuracy. |
| **Random Forest Regressor** | Bagging of decorrelated decision trees (natively supports 2D multi-step outputs). | `n_estimators`, `max_depth` | Very robust against overfitting and noisy observations. |

### Suggested Datasets in `Datasets/` for Forecasting
- **`Datasets/ElectricalLoad/ElectricalLoad/continuous dataset.csv`**: Hourly electrical demand (`nat_demand`) — ideal for testing `W = 3, 6, 9, 12, 24` and multi-step horizons `H = 3, 6, 12, 24` (clear 24-hour daily cycles).
- **`Datasets/weather-dataset/weatherHistory.csv`**: Forecasting `Temperature (C)` or `Humidity` (univariate or multivariate).
- **`Datasets/pvdatasets/DataSet1Power.xlsx`** & **`DataSet2PVPower.xlsx`**: Photovoltaic power generation (strong diurnal seasonality).
- **`Datasets/solar irradiance/solar irradiance/`**: Hourly solar irradiance.
- **`Datasets/trafficdatasets/DataR1.xlsx`** & **`DataR2.xlsx`**: Road traffic flow.
- **`Datasets/Covid19/covid19.csv`** & **`new_data_covid.csv`**: Epidemiological time-series progression.

---

## 3. Manifold Learning (Non-Linear Dimensionality Reduction)

Unlike linear PCA, **Manifold Learning** projects high-dimensional data (e.g., `32x32 = 1,024`-pixel MRI scans) into **2D or 3D** while preserving non-linear geometric structure (*the manifold*).

| Algorithm | Principle | Compared Options (Auto-Best) | What It Preserves |
|---|---|---|---|
| **MDS (`MDS`)** | Finds a 2D/3D embedding whose Euclidean distances reproduce the pairwise distances (or ranks) of the original space. | **Metric MDS** vs **Non-Metric MDS** | **Global** pairwise distances across all points. |
| **Kernel PCA (`KernelPCA`)** | Applies the kernel trick to project data non-linearly into a Hilbert space, then extracts principal components. | Kernels: **`RBF`**, **`Poly`**, **`Cosine`**, **`Sigmoid`** | Global non-linear structure according to the chosen kernel geometry. |
| **t-SNE (`TSNE`)** | Models neighborhood probabilities (Gaussian in high-D, Student-$t$ in low-D) and minimizes KL divergence. | `perplexity` (local/global balance), `max_iter` | **Local** neighborhoods, producing visually well-separated clusters. |
| **Isomap (`Isomap`)** | Builds a $K$-nearest-neighbor graph, computes **geodesic distances** (shortest paths) on the graph, and applies classical MDS. | Range **`K = 5, 10, 15, 20, 30`** | Intrinsic geometry (geodesic distances along the manifold). |

### Manifold Evaluation Metrics
- **Trustworthiness ($0 \to 1$, higher is better)**: Were points that appear close in 2D/3D actually close in the original high-dimensional space? (penalizes false neighbors).
- **Continuity ($0 \to 1$, higher is better)**: Do points that were close in high dimensions remain close in 2D/3D? (penalizes tearing the manifold).
- **Distance Correlation ($-1 \to 1$, higher is better)**: Spearman correlation between original and projected pairwise distances.
- **Silhouette Score ($-1 \to 1$, higher is better)**: Separation quality of known classes in the projected embedding.
- **5-NN Accuracy ($\%$, higher is better)**: Classification accuracy of a 5-NN classifier trained directly on the reduced 2D coordinates.

### Suggested Datasets in `Datasets/` for Manifold Learning
- **`Datasets/Alzheimer's Dataset/Alzheimer_s Dataset`** *(Recommended — MRI Images)*: **6,400 brain MRI scans** across 4 clinical classes (`NonDemented`, `VeryMildDemented`, `MildDemented`, `ModerateDemented`) — visualizes dementia stage separation in 2D and 3D.
- **`Datasets/alcohol/alcohol/alcohol.csv`**: Multivariate chemical/sensor tabular data — ideal for comparing class separation on tabular features.
- **`Datasets/heartdiseasedatasetcomprehensive/`** & **`Datasets/parkinson/parkinson/data1.csv`**: Multi-feature medical datasets for visualizing clinical clusters in 3D.
