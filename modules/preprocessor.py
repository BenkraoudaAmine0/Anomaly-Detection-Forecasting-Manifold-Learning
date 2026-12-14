"""
Modular Data Preprocessor
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler


class TabularPreprocessor:
    """
    Handles column selection, KNN imputation, encoding, and scaling.
    """

    def __init__(
        self,
        columns_meta: Dict[str, Dict[str, Any]],
        numeric_imputation: str = "knn",
        knn_neighbors: int = 5,
        categorical_imputation: str = "mode",    # 'mode', 'missing_category'
        scaling: str = "standard",               # 'standard', 'minmax', 'robust', 'none'
        categorical_encoding: str = "onehot",    # 'onehot', 'ordinal', 'none'
    ):
        self.columns_meta = columns_meta
        self.numeric_imputation = numeric_imputation
        self.knn_neighbors = max(1, int(knn_neighbors))
        self.categorical_imputation = categorical_imputation
        self.scaling = scaling
        self.categorical_encoding = categorical_encoding

        self.scaler = None
        self.encoder = None
        self.imputer = None
        self.feature_names: List[str] = []
        self.numeric_impute_values: Dict[str, float] = {}
        self.cat_impute_values: Dict[str, str] = {}

    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, List[str], pd.DataFrame]:
        """
        Fits transformations on df and returns the preprocessed numpy matrix,
        the list of resulting feature names, and the cleaned tabular dataframe.
        """
        working_df = df.copy()

        # 1. Determine active columns (not marked as drop or ignore)
        active_cols = []
        for col, meta in self.columns_meta.items():
            if col not in working_df.columns:
                continue
            if meta.get("drop") is True or meta.get("selected_role") == "ignore":
                continue
            active_cols.append(col)

        if not active_cols:
            raise ValueError("No active features selected. Please select at least one feature.")

        working_df = working_df[active_cols]

        # Categorize active columns based on meta
        num_cols = [c for c in active_cols if self.columns_meta[c].get("selected_type") == "numeric"]
        cat_cols = [c for c in active_cols if self.columns_meta[c].get("selected_type") == "categorical"]
        dt_cols = [c for c in active_cols if self.columns_meta[c].get("selected_type") == "datetime"]

        # Parse datetime columns to epoch or cyclic if included as features
        for dt_col in dt_cols:
            parsed = pd.to_datetime(working_df[dt_col], errors="coerce", utc=True)
            working_df[f"{dt_col}_timestamp"] = parsed.astype("int64") // 10**9
            num_cols.append(f"{dt_col}_timestamp")
            working_df.drop(columns=[dt_col], inplace=True)

        # 2. Impute Numeric Features using KNNImputer
        if num_cols:
            for col in num_cols:
                working_df[col] = pd.to_numeric(working_df[col], errors="coerce")
                # Guard against 100% NaN columns so KNNImputer preserves column count
                if working_df[col].isna().all():
                    working_df[col] = 0.0

            num_matrix = working_df[num_cols].values.astype(np.float64)
            nan_mask = np.isnan(num_matrix)
            if nan_mask.any():
                k = min(self.knn_neighbors, max(1, len(num_matrix) - 1))
                self.imputer = KNNImputer(n_neighbors=k)
                if len(num_matrix) > 10000:
                    # Fit on a 5000-row sample for speed, then transform rows containing NaNs
                    sample_idx = np.random.default_rng(42).choice(len(num_matrix), size=5000, replace=False)
                    self.imputer.fit(num_matrix[sample_idx])
                    rows_with_nan = nan_mask.any(axis=1)
                    num_matrix[rows_with_nan] = self.imputer.transform(num_matrix[rows_with_nan])
                else:
                    num_matrix = self.imputer.fit_transform(num_matrix)
                working_df[num_cols] = num_matrix

        # 3. Impute Categorical Features
        for col in cat_cols:
            s = working_df[col].astype(str).replace({"nan": None, "None": None, "<NA>": None})
            if self.categorical_imputation == "mode":
                mode_series = s.mode()
                fill_val = str(mode_series.iloc[0]) if len(mode_series) > 0 else "missing"
                self.cat_impute_values[col] = fill_val
                working_df[col] = s.fillna(fill_val)
            else:
                self.cat_impute_values[col] = "Missing"
                working_df[col] = s.fillna("Missing")

        # 4. Encoding
        encoded_parts: List[np.ndarray] = []
        feature_names: List[str] = []

        if num_cols:
            num_data = working_df[num_cols].values.astype(np.float64)
            if self.scaling == "standard":
                self.scaler = StandardScaler()
                num_scaled = self.scaler.fit_transform(num_data)
            elif self.scaling == "minmax":
                self.scaler = MinMaxScaler()
                num_scaled = self.scaler.fit_transform(num_data)
            elif self.scaling == "robust":
                self.scaler = RobustScaler()
                num_scaled = self.scaler.fit_transform(num_data)
            else:
                self.scaler = None
                num_scaled = num_data

            encoded_parts.append(num_scaled)
            feature_names.extend(num_cols)

        if cat_cols:
            cat_df = working_df[cat_cols].astype(str)
            if self.categorical_encoding == "onehot":
                self.encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
                cat_encoded = self.encoder.fit_transform(cat_df)
                encoded_parts.append(cat_encoded)
                feature_names.extend(self.encoder.get_feature_names_out(cat_cols).tolist())
            elif self.categorical_encoding == "ordinal":
                self.encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
                cat_encoded = self.encoder.fit_transform(cat_df)
                encoded_parts.append(cat_encoded)
                feature_names.extend(cat_cols)

        if not encoded_parts:
            raise ValueError("Preprocessing resulted in an empty matrix.")

        final_matrix = np.hstack(encoded_parts)
        self.feature_names = feature_names

        return final_matrix, feature_names, working_df
