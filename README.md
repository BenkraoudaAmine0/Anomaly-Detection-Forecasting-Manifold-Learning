# 🧠 ML Studio · Anomaly Detection, Time Series Forecasting & Manifold Learning

A full-stack, interactive Machine Learning workbench built with **Flask**, **HTML5/CSS3/JavaScript**, **Chart.js**, **Three.js (3D.js)**, and **SQLite**.

It supports **tabular datasets** (`.csv`, `.xlsx`, `.parquet`) as well as **image folder datasets** (such as the Alzheimer's MRI dataset, 6,400 images across 4 classes) through a unified 5-step pipeline.

---

## ✨ Key Features

### 1. Home Hub & SQLite History
- **Dataset Explorer**: Browse local datasets (tabular & image MRI) or upload custom `.csv`, `.xlsx`, `.parquet` files.
- **Persistent Experiment History**: Save, filter (`All`, `Anomaly`, `Forecasting`, `Manifold`), reload directly into the dashboard, or delete individual runs via SQLite (`storage/app_data.db`).

### 2. Step-by-Step ML Pipeline
1. **EDA & Auto-Configuration**:
   - Automatic column type inference (`Numeric`, `Categorical`, `Datetime`) with manual override and drop/ignore toggles.
   - Missing value diagnostics, Tukey/Z-score outlier stats, correlation overview, and dedicated MRI class-distribution & sample preview for image datasets.
2. **Modular Preprocessing**:
   - **KNN Imputation** with configurable `K` neighbors.
   - Feature scaling (`StandardScaler`, `MinMaxScaler`, `RobustScaler`) and categorical encoding (`One-Hot`, `Ordinal`).
3. **Train / Test Split & Sliding Window**:
   - Configurable chronological split ratio (`70/30`, `80/20`, `90/10`).
   - **Univariate** or **Multivariate** forecasting mode.
   - Multi-value **Lookback (`W`: 3, 6, 9, 12, 24)** and **Multi-step Horizon (`H`: 1, 3, 6, 12, 24)** grid evaluation.
4. **Model Selection & Multi-Option Tuning**:
   - **🎯 Anomaly Detection (4 Models + Consensus)**:
     - **One-Class SVM** with multi-choice **Kernels** (`RBF`, `Linear`, `Poly`, `Sigmoid`) and **Gamma** (`scale`, `auto`, `0.01`, `0.1`, `1.0`) — auto-selects the best `(kernel, gamma)` via Jaccard consensus agreement.
     - **Isolation Forest**, **Local Outlier Factor (LOF)**, and **Elliptic Envelope (EE)** + **Consensus Ensemble**.
   - **📈 Time Series Forecasting (Classical vs. Ensemble)**:
     - **Classical**: `KNN Regressor` (multi-`K`: 2–6 auto-best), `SVM Regressor (SVR)` (multi-kernel `rbf`, `linear`, `poly` auto-best), `Decision Tree`.
     - **Ensemble**: `XGBoost`, `LightGBM`, `Random Forest`.
   - **🧠 Manifold Learning (4 Non-Linear Embeddings)**:
     - **MDS** (multi-mode: `Metric` & `Non-Metric` auto-best), **Kernel PCA** (multi-kernel: `rbf`, `poly`, `cosine`, `sigmoid` auto-best), **t-SNE**, and **Isomap** (multi-`K`: `5, 10, 15, 20, 30` auto-best).
5. **Zero-Scroll Comparative Dashboards**:
   - **Anomaly Dashboard**: 2D Scatter (`PC1 vs PC2`) & Sequence Signal views, **OCSVM Kernel × Gamma Tuning** chart/table, interactive **Three.js 3D** point cloud, Jaccard agreement matrix, Radar profiling, and Score histograms.
   - **Forecasting Dashboard**: Interactive `W` & `H` switchers, **`W × H` RMSE & $R^2$ Comparison Matrix**, **Classical vs. Ensemble** breakdown, **KNN K & SVR Kernel Tuning**, Residual diagnostics, Feature Importance, and **Three.js 3D Phase Space** $(y_{t-2}, y_{t-1}, y_t)$.
   - **Manifold Dashboard**: Leaderboard (`Trustworthiness`, `Continuity`, `Distance Correlation`, `Silhouette`, `5-NN Accuracy`), 2D class scatter, **MDS / KPCA / Isomap Tuning**, **Three.js 3D** manifold viewer, Radar & Metrics charts, and MRI scan gallery.

---

## 📁 Project Structure

```text
Anomaly-Forecasting-Studio/
├── app.py                          # Flask REST API & dataset/history endpoints
├── config.py                       # Paths, directories, and app settings
├── run.py                          # Application entry point (http://127.0.0.1:5050)
├── start.bat                       # Windows one-click launcher
├── test_studio.py                  # Automated unit & API test suite (9 tests)
├── ALGORITHMS_AND_DATASETS_GUIDE.md# Detailed guide to all algorithms & datasets
├── database/
│   └── db.py                       # SQLite persistence (datasets & saved runs)
├── modules/
│   ├── eda/                        # Tabular & Alzheimer's MRI EDA + image loader
│   ├── preprocessing/              # KNN imputation, scaling & encoding
│   ├── anomaly/                    # OCSVM (Kernel×Gamma), IF, LOF, EE + Consensus
│   ├── forecasting/                # Sliding window (W×H) & 6 Classical/Ensemble models
│   └── manifold/                   # MDS, Kernel PCA, t-SNE, Isomap + 3D/metrics
├── static/
│   ├── css/style.css               # Light/Dark theme & compact dashboard layout
│   └── js/
│       ├── app.js                  # Stepper, charts (Chart.js), and API client
│       └── three_visualizer.js     # Interactive Three.js 3D point cloud & phase space
└── templates/
    └── index.html                  # 5-step single-page studio UI
```

---

## ⚡ Quick Start

### Option 1: Windows Launcher
Double-click `start.bat`.

### Option 2: Terminal
```bash
# From the parent workspace directory
.\.venv\Scripts\python.exe Anomaly-Forecasting-Studio\run.py
```
Then open **`http://127.0.0.1:5050`** in your browser.

---

## 🧪 Running Tests

```bash
.\.venv\Scripts\python.exe Anomaly-Forecasting-Studio\test_studio.py
```

---

## 📚 Documentation
See [ALGORITHMS_AND_DATASETS_GUIDE.md](./ALGORITHMS_AND_DATASETS_GUIDE.md) for mathematical explanations of every algorithm and recommended datasets.
