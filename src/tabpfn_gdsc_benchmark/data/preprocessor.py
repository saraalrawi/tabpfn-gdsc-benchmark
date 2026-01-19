"""Data preprocessor for GDSC2 dataset."""

import logging
from typing import Literal, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

logger = logging.getLogger(__name__)


class GDSCPreprocessor:
    """Preprocessor for GDSC2 data to prepare it for machine learning.

    This class handles:
    - Merging drug response with cell line and compound annotations
    - Filtering data for specific drugs
    - Binarizing IC50 values for classification
    - Encoding categorical features
    - Preparing final feature matrices for ML models

    Attributes:
        data: Dictionary containing loaded GDSC data DataFrames.
        merged_data: DataFrame with merged drug response and annotations.
    """

    def __init__(self, data: dict[str, Optional[pd.DataFrame]]) -> None:
        """Initialize the preprocessor with loaded GDSC data.

        Args:
            data: Dictionary with keys 'drug_response', 'cell_lines', 'compounds'
                  containing the respective DataFrames.
        """
        self.data = data
        self.merged_data: Optional[pd.DataFrame] = None
        self._label_encoders: dict[str, LabelEncoder] = {}
        self._one_hot_encoder: Optional[OneHotEncoder] = None

    def merge_datasets(self) -> pd.DataFrame:
        """Merge drug response data with cell line and compound annotations.

        Returns:
            DataFrame with merged data containing drug response, cell line info,
            and compound info.
        """
        logger.info("Merging datasets...")

        drug_response = self.data["drug_response"].copy()

        # Standardize column names in drug response if needed
        if "SANGER_MODEL_ID" in drug_response.columns and "COSMIC_ID" not in drug_response.columns:
            # Try to use SANGER_MODEL_ID or other identifiers
            pass

        # Merge with cell lines if available
        if self.data.get("cell_lines") is not None:
            cell_lines = self.data["cell_lines"].copy()

            # Find the common column for merging
            # GDSC uses COSMIC_ID or SANGER_MODEL_ID
            merge_col = None
            for col in ["COSMIC_ID", "SANGER_MODEL_ID", "COSMIC identifier"]:
                if col in drug_response.columns and col in cell_lines.columns:
                    merge_col = col
                    break

            if merge_col:
                logger.info(f"Merging drug response with cell lines on: {merge_col}")
                drug_response = drug_response.merge(
                    cell_lines,
                    on=merge_col,
                    how="left",
                    suffixes=("", "_cell"),
                )
            else:
                logger.warning("Could not find common column for cell line merge")

        # Merge with compounds if available
        if self.data.get("compounds") is not None:
            compounds = self.data["compounds"].copy()

            # Find the common column for merging
            merge_col = None
            for col in ["DRUG_ID", "Drug Id"]:
                if col in drug_response.columns and col in compounds.columns:
                    merge_col = col
                    break

            if merge_col:
                logger.info(f"Merging with compounds on: {merge_col}")
                drug_response = drug_response.merge(
                    compounds,
                    on=merge_col,
                    how="left",
                    suffixes=("", "_compound"),
                )
            else:
                logger.warning("Could not find common column for compound merge")

        self.merged_data = drug_response
        logger.info(f"Merged data shape: {self.merged_data.shape}")

        return self.merged_data

    def filter_drug(self, drug_name: str) -> pd.DataFrame:
        """Filter the merged data to a single drug.

        Args:
            drug_name: Name of the drug to filter for.

        Returns:
            DataFrame containing only data for the specified drug.

        Raises:
            ValueError: If drug_name is not found in the data.
        """
        if self.merged_data is None:
            self.merge_datasets()

        # Find the drug name column
        drug_col = None
        for col in ["DRUG_NAME", "Drug Name", "drug_name"]:
            if col in self.merged_data.columns:
                drug_col = col
                break

        if drug_col is None:
            raise ValueError("Could not find drug name column in data")

        # Filter for the drug
        mask = self.merged_data[drug_col].str.lower() == drug_name.lower()
        filtered = self.merged_data[mask].copy()

        if len(filtered) == 0:
            available_drugs = self.merged_data[drug_col].unique()[:10]
            raise ValueError(
                f"Drug '{drug_name}' not found. Available drugs include: {list(available_drugs)}"
            )

        logger.info(f"Filtered to {len(filtered)} samples for drug: {drug_name}")
        return filtered

    def get_drug_summary(self) -> pd.DataFrame:
        """Get summary statistics for each drug in the dataset.

        Returns:
            DataFrame with drug names and sample counts, sorted by count.
        """
        if self.merged_data is None:
            self.merge_datasets()

        # Find the drug name column
        drug_col = None
        for col in ["DRUG_NAME", "Drug Name", "drug_name"]:
            if col in self.merged_data.columns:
                drug_col = col
                break

        if drug_col is None:
            raise ValueError("Could not find drug name column in data")

        # Get IC50 column
        ic50_col = None
        for col in ["LN_IC50", "ln_IC50", "IC50"]:
            if col in self.merged_data.columns:
                ic50_col = col
                break

        summary = (
            self.merged_data.groupby(drug_col)
            .agg(
                sample_count=(drug_col, "count"),
                mean_ln_ic50=(ic50_col, "mean") if ic50_col else (drug_col, "count"),
                std_ln_ic50=(ic50_col, "std") if ic50_col else (drug_col, "count"),
            )
            .reset_index()
            .sort_values("sample_count", ascending=False)
        )

        return summary

    def binarize_ic50(
        self,
        data: pd.DataFrame,
        method: Literal["median", "quartile"] = "median",
        ic50_col: str = "LN_IC50",
    ) -> pd.Series:
        """Binarize IC50 values into sensitive/resistant classes.

        Args:
            data: DataFrame containing IC50 values.
            method: Binarization method:
                - 'median': Split at median (balanced classes)
                - 'quartile': Sensitive = bottom 25%, Resistant = top 25%
            ic50_col: Name of the IC50 column.

        Returns:
            Series with binary labels (0 = sensitive, 1 = resistant).
        """
        # Find the IC50 column
        if ic50_col not in data.columns:
            for col in ["LN_IC50", "ln_IC50", "IC50"]:
                if col in data.columns:
                    ic50_col = col
                    break

        ic50_values = data[ic50_col]

        if method == "median":
            threshold = ic50_values.median()
            labels = (ic50_values > threshold).astype(int)
            logger.info(f"Binarized at median threshold: {threshold:.3f}")

        elif method == "quartile":
            q25 = ic50_values.quantile(0.25)
            q75 = ic50_values.quantile(0.75)

            # Only keep samples in bottom 25% (sensitive) or top 25% (resistant)
            labels = pd.Series(index=data.index, dtype=float)
            labels[ic50_values <= q25] = 0  # Sensitive
            labels[ic50_values >= q75] = 1  # Resistant
            labels = labels.dropna().astype(int)

            logger.info(f"Binarized using quartiles: Q25={q25:.3f}, Q75={q75:.3f}")
            logger.info(f"Samples after quartile filtering: {len(labels)}")

        else:
            raise ValueError(f"Unknown binarization method: {method}")

        # Log class distribution
        class_counts = labels.value_counts()
        logger.info(f"Class distribution: Sensitive={class_counts.get(0, 0)}, Resistant={class_counts.get(1, 0)}")

        return labels

    def encode_features(
        self,
        data: pd.DataFrame,
        categorical_cols: Optional[list[str]] = None,
    ) -> pd.DataFrame:
        """One-hot encode categorical features.

        Args:
            data: DataFrame with features to encode.
            categorical_cols: List of categorical column names to encode.
                If None, will auto-detect tissue and cancer type columns.

        Returns:
            DataFrame with encoded features.
        """
        if categorical_cols is None:
            # Auto-detect categorical columns
            categorical_cols = []
            for col in data.columns:
                col_lower = col.lower()
                if any(
                    term in col_lower
                    for term in ["tissue", "cancer", "type", "site", "histology"]
                ):
                    if data[col].dtype == "object" or data[col].nunique() < 50:
                        categorical_cols.append(col)

        if not categorical_cols:
            logger.warning("No categorical columns found to encode")
            return data

        logger.info(f"Encoding categorical columns: {categorical_cols}")

        # One-hot encode
        encoded = pd.get_dummies(
            data,
            columns=categorical_cols,
            prefix_sep="_",
            drop_first=False,
            dtype=int,
        )

        logger.info(f"Encoded data shape: {encoded.shape}")
        return encoded

    def prepare_ml_data(
        self,
        drug_name: str,
        task: Literal["classification", "regression"] = "classification",
        binarization: Literal["median", "quartile"] = "median",
        feature_cols: Optional[list[str]] = None,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Prepare feature matrix X and target vector y for ML.

        Args:
            drug_name: Name of the drug to prepare data for.
            task: 'classification' for binary sensitive/resistant,
                  'regression' for continuous IC50 prediction.
            binarization: Method for binarizing IC50 (only for classification).
            feature_cols: Specific feature columns to use. If None, will
                auto-detect tissue and cancer type features.

        Returns:
            Tuple of (X, y) where X is the feature DataFrame and y is the target Series.
        """
        # Filter to the specific drug
        drug_data = self.filter_drug(drug_name)

        # Determine target
        ic50_col = None
        for col in ["LN_IC50", "ln_IC50", "IC50"]:
            if col in drug_data.columns:
                ic50_col = col
                break

        if ic50_col is None:
            raise ValueError("Could not find IC50 column in data")

        if task == "classification":
            y = self.binarize_ic50(drug_data, method=binarization, ic50_col=ic50_col)
            # Filter data to match y index (important for quartile method)
            drug_data = drug_data.loc[y.index]
        else:
            y = drug_data[ic50_col]

        # Determine feature columns
        if feature_cols is None:
            # Auto-detect tissue and cancer type columns
            feature_cols = []
            for col in drug_data.columns:
                col_lower = col.lower()
                if any(
                    term in col_lower
                    for term in ["tissue", "cancer_type", "tcga", "site", "histology"]
                ):
                    if col not in [ic50_col] and drug_data[col].dtype == "object":
                        feature_cols.append(col)

            if not feature_cols:
                # Fallback: look for any categorical columns
                for col in drug_data.columns:
                    if drug_data[col].dtype == "object" and drug_data[col].nunique() < 100:
                        if col not in ["DRUG_NAME", "Drug Name", "CELL_LINE_NAME", ic50_col]:
                            feature_cols.append(col)

        if not feature_cols:
            raise ValueError(
                "No feature columns found. Please specify feature_cols explicitly."
            )

        logger.info(f"Using feature columns: {feature_cols}")

        # Extract features and encode
        X = drug_data[feature_cols].copy()
        X = self.encode_features(X, categorical_cols=feature_cols)

        # Handle missing values
        X = X.fillna(0)

        # Ensure y index matches X
        y = y.loc[X.index]

        logger.info(f"Prepared data: X shape = {X.shape}, y shape = {y.shape}")
        logger.info(f"Features: {list(X.columns)[:10]}...")

        return X, y
