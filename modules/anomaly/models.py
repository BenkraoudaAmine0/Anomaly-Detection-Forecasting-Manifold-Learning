"""
Anomaly Detection Models
- One-Class SVM
- Isolation Forest
- Local Outlier Factor (LOF)
- Elliptic Envelope (EE)
"""
from typing import Any, Dict
from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM


def build_anomaly_model(model_name: str, params: Dict[str, Any], contamination: float):
    """
    Instantiates an anomaly detection estimator configured with user parameters.
    """
    c = float(min(max(contamination, 0.001), 0.5))

    if model_name == "ocsvm":
        kernel = params.get("kernel", "rbf")
        nu = float(params.get("nu", c))
        gamma = params.get("gamma", "scale")
        if gamma not in ("scale", "auto"):
            try:
                gamma = float(gamma)
            except ValueError:
                gamma = "scale"
        return OneClassSVM(kernel=kernel, nu=nu, gamma=gamma)

    elif model_name == "iforest":
        n_estimators = int(params.get("n_estimators", 150))
        max_samples = params.get("max_samples", "auto")
        random_state = int(params.get("random_state", 42))
        return IsolationForest(
            n_estimators=n_estimators,
            contamination=c,
            max_samples=max_samples,
            random_state=random_state,
            n_jobs=-1
        )

    elif model_name == "lof":
        n_neighbors = int(params.get("n_neighbors", 20))
        metric = params.get("metric", "minkowski")
        return LocalOutlierFactor(
            n_neighbors=n_neighbors,
            contamination=c,
            metric=metric,
            novelty=True,
            n_jobs=-1
        )

    elif model_name == "ee":
        support_fraction = params.get("support_fraction", None)
        if support_fraction is not None:
            try:
                support_fraction = float(support_fraction)
            except ValueError:
                support_fraction = None
        assume_centered = bool(params.get("assume_centered", False))
        random_state = int(params.get("random_state", 42))
        return EllipticEnvelope(
            contamination=c,
            support_fraction=support_fraction,
            assume_centered=assume_centered,
            random_state=random_state
        )

    else:
        raise ValueError(f"Unknown anomaly detection model: {model_name}")
