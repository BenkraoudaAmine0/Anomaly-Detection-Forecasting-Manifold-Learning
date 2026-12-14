"""
Sliding Window Generator for Time Series Forecasting
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


def create_sliding_window_dataset(
    df: pd.DataFrame,
    target_col: str,
    datetime_col: Optional[str] = None,
    window_size: int = 12,
    horizon: int = 1,
    step_size: int = 1,
    include_rolling_stats: bool = True,
    split_ratio: float = 0.8,
    forecast_mode: str = "multivariate"
) -> Dict[str, Any]:
    """
    Transforms a sequential tabular dataset into a supervised regression sliding window dataset:
    - Features: Lagged values of target and exogenous numeric features from t-W+1 to t
    - Target: Value of target at t+horizon
    - Rolling Statistics: Rolling mean, std, min, max across the window
    - Returns leak-free chronological train/test partitions.
    """
    working_df = df.copy()

    # Sort by datetime if present
    if datetime_col and datetime_col in working_df.columns:
        working_df[datetime_col] = pd.to_datetime(working_df[datetime_col], errors="coerce", utc=True)
        working_df = working_df.sort_values(by=datetime_col).reset_index(drop=True)

    if target_col not in working_df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataframe.")

    target_series = pd.to_numeric(working_df[target_col], errors="coerce").ffill().bfill().values

    # Numeric exogenous features (only in multivariate mode)
    num_exog = []
    if forecast_mode != "univariate":
        for c in working_df.columns:
            if c != target_col and c != datetime_col and pd.api.types.is_numeric_dtype(working_df[c]):
                num_exog.append(c)

    exog_data = working_df[num_exog].apply(pd.to_numeric, errors="coerce").ffill().bfill().values if num_exog else None

    N = len(target_series)
    max_idx = N - horizon - window_size + 1

    if max_idx <= 10:
        raise ValueError(
            f"Dataset has {N} rows, which is too short for window_size={window_size} and horizon={horizon}."
        )

    X_rows: List[np.ndarray] = []
    y_vals: List[Any] = []
    indices: List[int] = []
    timestamps: List[str] = []

    has_dt = datetime_col and datetime_col in working_df.columns

    for start in range(0, max_idx, step_size):
        end = start + window_size
        target_window = target_series[start:end]
        if horizon > 1:
            target_future = target_series[end:end + horizon]
        else:
            target_future = float(target_series[end])

        features = list(target_window)

        if include_rolling_stats:
            w_mean = float(np.mean(target_window))
            w_std = float(np.std(target_window))
            w_min = float(np.min(target_window))
            w_max = float(np.max(target_window))
            features.extend([w_mean, w_std, w_min, w_max])

        if exog_data is not None:
            # Append latest values of exogenous features at window end
            features.extend(exog_data[end - 1])

        X_rows.append(np.array(features, dtype=np.float64))
        y_vals.append(target_future)
        ts_idx = end if horizon > 1 else end + horizon - 1
        indices.append(ts_idx)

        if has_dt:
            timestamps.append(str(working_df[datetime_col].iloc[ts_idx]))
        else:
            timestamps.append(str(ts_idx))

    X = np.array(X_rows, dtype=np.float64)
    y = np.array(y_vals, dtype=np.float64)

    # Feature names
    feature_names = [f"lag_{target_col}_(t-{window_size - 1 - i})" for i in range(window_size)]
    if include_rolling_stats:
        feature_names.extend([f"roll_mean_{window_size}", f"roll_std_{window_size}", f"roll_min_{window_size}", f"roll_max_{window_size}"])
    if num_exog:
        feature_names.extend([f"exog_{col}_(t)" for col in num_exog])

    # Chronological Split (No Shuffling)
    n_samples = len(X)
    split_idx = int(n_samples * split_ratio)

    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    test_indices = indices[split_idx:]
    test_timestamps = timestamps[split_idx:]

    # 3D Phase Space Trajectory data: (y_t-2, y_t-1, y_t)
    phase_3d = []
    sample_stride = max(1, len(target_series) // 600)
    for i in range(2, len(target_series), sample_stride):
        phase_3d.append({
            "x": round(float(target_series[i - 2]), 3),
            "y": round(float(target_series[i - 1]), 3),
            "z": round(float(target_series[i]), 3),
            "step": i
        })

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "feature_names": feature_names,
        "test_indices": test_indices,
        "test_timestamps": test_timestamps,
        "phase_3d": phase_3d,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "window_size": window_size,
        "horizon": horizon
    }
