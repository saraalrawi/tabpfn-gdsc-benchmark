"""TabPFN model implementation."""

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd

from tabpfn_gdsc_benchmark.models.base import BaseModel

logger = logging.getLogger(__name__)


class TabPFNModel(BaseModel):
    """TabPFN model wrapper for classification.

    TabPFN is a transformer-based model pre-trained on synthetic tabular data.
    It has constraints: max 1000 training samples and 100 features.

    Attributes:
        name: Model name (default: "TabPFN").
        task: Must be 'classification' or regression
        params: Model hyperparameters.
    """

    MAX_SAMPLES = 1000
    MAX_FEATURES = 100

    def __init__(
        self,
        task: str = "classification",
        n_ensemble: int = 32,
        device: str = "auto",
        random_state: int = 42,
        **kwargs: Any,
    ) -> None:
        """Initialize TabPFN model.

        Args:
            task: Must be 'classification'.
            n_ensemble: Number of ensemble configurations.
            device: Device to run on ('auto', 'cpu', 'cuda', or 'mps').
                    'auto' will use MPS on Mac, CUDA if available, else CPU.
            random_state: Random seed for subsampling.
            **kwargs: Additional parameters.
        """
        if task != "classification":
            logger.warning("TabPFN only supports classification. Switching to classification.")
            task = "classification"

        # Auto-detect best device
        if device == "auto":
            import torch
            if torch.backends.mps.is_available():
                device = "mps"
                logger.info("Using MPS (Apple Silicon GPU) for TabPFN")
            elif torch.cuda.is_available():
                device = "cuda"
                logger.info("Using CUDA GPU for TabPFN")
            else:
                device = "cpu"
                logger.info("Using CPU for TabPFN")

        super().__init__(
            name="TabPFN",
            task=task,
            n_ensemble=n_ensemble,
            device=device,
            random_state=random_state,
            **kwargs,
        )

        self._classifier = None
        self._rng = np.random.RandomState(random_state)
        self._sample_indices: Optional[np.ndarray] = None
        self._feature_indices: Optional[np.ndarray] = None

    def _init_model(self) -> None:
        """Initialize the TabPFN classifier (lazy loading)."""
        if self._classifier is None:
            try:
                from tabpfn import TabPFNClassifier
                from tabpfn.constants import ModelVersion

                # Use TabPFN V2 which may have different authentication requirements
                device = self.params.get("device", "cpu")
                random_state = self.params.get("random_state", 42)
                
                try:
                    # Try to use V2 model first (may work without auth)
                    self._classifier = TabPFNClassifier.create_default_for_version(
                        ModelVersion.V2,
                        device=device,
                        random_state=random_state,
                    )
                    logger.info(f"TabPFN V2 classifier initialized with device={device}")
                except Exception as e:
                    logger.warning(f"Could not load TabPFN V2, trying default: {e}")
                    # Fall back to default (V2.5)
                    self._classifier = TabPFNClassifier(
                        device=device,
                        random_state=random_state,
                    )
                    logger.info(f"TabPFN default classifier initialized with device={device}")
            except ImportError as e:
                raise ImportError(
                    "TabPFN is not installed. Install with: pip install tabpfn"
                ) from e

    def _subsample_data(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        fit: bool = False,
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Subsample data to meet TabPFN constraints.

        Args:
            X: Feature matrix.
            y: Target vector (only needed during fit).
            fit: Whether this is during fitting (determines subsampling strategy).

        Returns:
            Tuple of (X_subsampled, y_subsampled).
        """
        n_samples, n_features = X.shape

        # Handle feature subsampling
        if n_features > self.MAX_FEATURES:
            if fit:
                # During fit, select features based on variance
                variances = np.var(X, axis=0)
                self._feature_indices = np.argsort(variances)[-self.MAX_FEATURES:]
                logger.warning(
                    f"TabPFN: Reducing features from {n_features} to {self.MAX_FEATURES} "
                    f"(selecting highest variance features)"
                )
            X = X[:, self._feature_indices]

        # Handle sample subsampling (only during fit)
        if fit and n_samples > self.MAX_SAMPLES:
            # Stratified subsampling to maintain class balance
            if y is not None:
                unique_classes = np.unique(y)
                samples_per_class = self.MAX_SAMPLES // len(unique_classes)
                indices = []

                for cls in unique_classes:
                    cls_indices = np.where(y == cls)[0]
                    n_select = min(samples_per_class, len(cls_indices))
                    selected = self._rng.choice(cls_indices, n_select, replace=False)
                    indices.extend(selected)

                self._sample_indices = np.array(indices)
                self._rng.shuffle(self._sample_indices)
            else:
                self._sample_indices = self._rng.choice(
                    n_samples, self.MAX_SAMPLES, replace=False
                )

            logger.warning(
                f"TabPFN: Subsampling from {n_samples} to {len(self._sample_indices)} samples"
            )
            X = X[self._sample_indices]
            if y is not None:
                y = y[self._sample_indices]

        return X, y

    def fit(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series,
    ) -> "TabPFNModel":
        """Fit the TabPFN model.

        Args:
            X: Feature matrix of shape (n_samples, n_features).
            y: Target vector of shape (n_samples,).

        Returns:
            Self for method chaining.
        """
        self._init_model()
        X_arr, y_arr = self._convert_to_numpy(X, y)

        logger.info(f"Fitting {self.name} on {X_arr.shape[0]} samples with {X_arr.shape[1]} features")

        # Subsample if needed
        X_sub, y_sub = self._subsample_data(X_arr, y_arr, fit=True)

        # Store training data (TabPFN uses it at prediction time)
        self._X_train = X_sub
        self._y_train = y_sub

        # Fit the classifier
        self._classifier.fit(X_sub, y_sub)
        self._is_fitted = True

        logger.info(f"{self.name} training complete (using {len(y_sub)} samples)")
        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Make predictions.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Predictions of shape (n_samples,).
        """
        if not self._is_fitted:
            raise ValueError("Model must be fitted before prediction")

        X_arr, _ = self._convert_to_numpy(X)

        # Apply same feature subsampling as during fit
        if self._feature_indices is not None:
            X_arr = X_arr[:, self._feature_indices]

        return self._classifier.predict(X_arr)

    def predict_proba(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Predict class probabilities.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Class probabilities of shape (n_samples, n_classes).
        """
        if not self._is_fitted:
            raise ValueError("Model must be fitted before prediction")

        X_arr, _ = self._convert_to_numpy(X)

        # Apply same feature subsampling as during fit
        if self._feature_indices is not None:
            X_arr = X_arr[:, self._feature_indices]

        return self._classifier.predict_proba(X_arr)
