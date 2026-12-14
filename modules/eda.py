"""
EDA & Auto-Configuration Engine
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats


def infer_column_types(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """
    Auto-detect semantic types for each column:
    - 'datetime': parseable timestamp / date series
    - 'numeric': continuous or discrete numerical values
    - 'categorical': string, category, boolean, or low-cardinality discrete values
    """
    meta: Dict[str, Dict[str, Any]] = {}
    n_rows = len(df)

    for col in df.columns:
        s = df[col]
        dtype_str = str(s.dtype)
        n_unique = int(s.nunique(dropna=True))
        n_missing = int(s.isna().sum())

        detected_type = "categorical"
        suggested_role = "feature"

        # 1. Check if datetime
        is_dt = False
        if pd.api.types.is_datetime64_any_dtype(s):
            is_dt = True
        elif s.dtype == object or isinstance(s.dtype, pd.StringDtype) or str(s.dtype).startswith("string"):
            col_lower = str(col).lower()
            if any(term in col_lower for term in ("date", "time", "timestamp", "year", "day")):
                try:
                    sample = s.dropna().iloc[:50]
                    if len(sample) > 0:
                        parsed = pd.to_datetime(sample, errors="coerce", utc=True)
                        if parsed.notna().mean() > 0.8:
                            is_dt = True
                except Exception:
                    pass

        if is_dt:
            detected_type = "datetime"
            suggested_role = "datetime_index"
        elif pd.api.types.is_numeric_dtype(s):
            if n_unique <= 5 and n_unique / max(1, n_rows) < 0.05 and not pd.api.types.is_float_dtype(s):
                detected_type = "categorical"
            else:
                detected_type = "numeric"
        else:
            detected_type = "categorical"

        # Check for potential ID column (high unique count strings)
        if detected_type == "categorical" and n_unique == n_rows and n_rows > 30:
            suggested_role = "ignore"

        meta[str(col)] = {
            "name": str(col),
            "original_dtype": dtype_str,
            "detected_type": detected_type,
            "selected_type": detected_type,  # User overrideable
            "suggested_role": suggested_role,
            "selected_role": suggested_role,  # 'feature', 'target', 'datetime_index', 'ignore'
            "n_unique": n_unique,
            "n_missing": n_missing,
            "missing_pct": round(n_missing / max(1, n_rows) * 100, 2),
            "drop": (suggested_role == "ignore")
        }

    return meta


def compute_eda_summary(df: pd.DataFrame, columns_meta: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """
    Computes comprehensive EDA statistics:
    - Overview: shape, row count, column counts by type, total missingness
    - Descriptive stats: mean, std, median, min, max, skewness, kurtosis, IQR
    - Outliers: Tukey 1.5x IQR and Z-Score (>3 sigma)
    - Correlation matrix & high collinearity pairs
    """
    n_rows, n_cols = df.shape
    if columns_meta is None:
        columns_meta = infer_column_types(df)

    num_cols = [c for c, m in columns_meta.items() if m.get("selected_type") == "numeric" and c in df.columns]
    cat_cols = [c for c, m in columns_meta.items() if m.get("selected_type") == "categorical" and c in df.columns]
    dt_cols = [c for c, m in columns_meta.items() if m.get("selected_type") == "datetime" and c in df.columns]

    # 1. Descriptive stats for numeric columns
    numeric_stats: Dict[str, Dict[str, Any]] = {}
    for col in num_cols:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(s) == 0:
            continue

        q1 = float(s.quantile(0.25))
        median = float(s.median())
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        mean = float(s.mean())
        std = float(s.std(ddof=1)) if len(s) > 1 else 0.0

        # Tukey Outliers
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        iqr_outliers = int(((s < lower_bound) | (s > upper_bound)).sum())

        # Z-score Outliers
        if std > 1e-9:
            z_scores = np.abs((s - mean) / std)
            z_outliers = int((z_scores > 3.0).sum())
        else:
            z_outliers = 0

        skewness = float(s.skew()) if len(s) > 2 else 0.0
        kurtosis = float(s.kurtosis()) if len(s) > 3 else 0.0

        numeric_stats[col] = {
            "count": int(len(s)),
            "mean": round(mean, 4),
            "std": round(std, 4),
            "min": round(float(s.min()), 4),
            "q25": round(q1, 4),
            "median": round(median, 4),
            "q75": round(q3, 4),
            "max": round(float(s.max()), 4),
            "iqr": round(iqr, 4),
            "skewness": round(skewness, 4) if not math.isnan(skewness) else 0.0,
            "kurtosis": round(kurtosis, 4) if not math.isnan(kurtosis) else 0.0,
            "iqr_outliers": iqr_outliers,
            "iqr_outliers_pct": round(iqr_outliers / len(s) * 100, 2),
            "z_outliers": z_outliers,
            "z_outliers_pct": round(z_outliers / len(s) * 100, 2),
            "missing": int(df[col].isna().sum()),
            "missing_pct": round(int(df[col].isna().sum()) / max(1, n_rows) * 100, 2)
        }

    # 2. Categorical stats
    categorical_stats: Dict[str, Dict[str, Any]] = {}
    for col in cat_cols:
        s = df[col].astype(str).replace({"nan": None, "None": None})
        top_counts = s.value_counts(dropna=True).head(5).to_dict()
        categorical_stats[col] = {
            "n_unique": int(df[col].nunique(dropna=True)),
            "missing": int(df[col].isna().sum()),
            "missing_pct": round(int(df[col].isna().sum()) / max(1, n_rows) * 100, 2),
            "top_categories": {str(k): int(v) for k, v in top_counts.items()}
        }

    # 3. Correlation Matrix (Pearson)
    corr_matrix: Dict[str, Dict[str, float]] = {}
    collinear_pairs: List[Dict[str, Any]] = []

    if len(num_cols) >= 2:
        num_df = df[num_cols].apply(pd.to_numeric, errors="coerce")
        corr = num_df.corr(method="pearson").fillna(0.0)
        for c1 in num_cols:
            corr_matrix[c1] = {}
            for c2 in num_cols:
                val = float(corr.loc[c1, c2])
                corr_matrix[c1][c2] = round(val, 3)

        cols_list = list(num_cols)
        for i in range(len(cols_list)):
            for j in range(i + 1, len(cols_list)):
                c1, c2 = cols_list[i], cols_list[j]
                r = float(corr.loc[c1, c2])
                if abs(r) >= 0.70:
                    collinear_pairs.append({
                        "col1": c1,
                        "col2": c2,
                        "correlation": round(r, 4),
                        "strength": "High Positive" if r >= 0.85 else ("Positive" if r >= 0.7 else ("High Negative" if r <= -0.85 else "Negative"))
                    })

    # Total missingness
    total_cells = n_rows * n_cols
    total_nulls = int(df.isna().sum().sum())

    return {
        "dataset_shape": {"n_rows": n_rows, "n_cols": n_cols},
        "counts": {
            "n_numeric": len(num_cols),
            "n_categorical": len(cat_cols),
            "n_datetime": len(dt_cols),
            "total_nulls": total_nulls,
            "overall_missing_pct": round(total_nulls / max(1, total_cells) * 100, 2),
            "duplicate_rows": int(df.duplicated().sum())
        },
        "columns_meta": columns_meta,
        "numeric_stats": numeric_stats,
        "categorical_stats": categorical_stats,
        "correlation": {
            "matrix": corr_matrix,
            "collinear_pairs": sorted(collinear_pairs, key=lambda x: abs(x["correlation"]), reverse=True)
        }
    }
