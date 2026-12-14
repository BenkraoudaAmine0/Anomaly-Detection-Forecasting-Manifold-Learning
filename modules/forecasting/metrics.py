"""
Forecasting Evaluation Metrics
"""
from typing import Dict
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score


def calculate_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Computes RMSE, MAE, MSE, MAPE, and R2 score.
    """
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))

    try:
        # Avoid division by zero in MAPE
        mask = np.abs(y_true) > 1e-6
        if mask.any():
            mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)
        else:
            mape = float(mean_absolute_percentage_error(y_true, y_pred) * 100.0)
    except Exception:
        mape = 0.0

    r2 = float(r2_score(y_true, y_pred))

    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "mape": round(mape, 2),
        "r2": round(r2, 4)
    }
