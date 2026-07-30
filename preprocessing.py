import numpy as np


class StandardScalerFromScratch:
    """Z-score standardization learned exclusively from ``fit`` data."""

    def __init__(self):
        self.mean_ = None
        self.scale_ = None
        self.n_features_in_ = None
        self.is_fitted_ = False

    @staticmethod
    def _validate_features(features):
        array = np.asarray(features)

        if array.ndim != 2:
            raise ValueError("features must be a two-dimensional array")
        if array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError("features must not be empty")
        if not np.issubdtype(array.dtype, np.number):
            raise ValueError("features must contain numeric values")
        if not np.all(np.isfinite(array)):
            raise ValueError("features must contain only finite values")

        return array

    def fit(self, features):
        array = self._validate_features(features)
        float_array = np.asarray(array, dtype=float)

        mean = np.mean(float_array, axis=0)
        scale = np.std(float_array, axis=0)
        scale = np.where(scale == 0.0, 1.0, scale)

        self.mean_ = mean
        self.scale_ = scale
        self.n_features_in_ = array.shape[1]
        self.is_fitted_ = True
        return self

    def transform(self, features):
        if not self.is_fitted_:
            raise RuntimeError("StandardScalerFromScratch must be fit before transform")

        array = self._validate_features(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError(
                "features has a different number of features than the fitted data"
            )

        float_array = np.array(array, dtype=float, copy=True)
        return (float_array - self.mean_) / self.scale_

    def fit_transform(self, features):
        return self.fit(features).transform(features)
