"""Small, explicit polynomial feature mapping for two-dimensional inputs."""

from numbers import Integral

import numpy as np


class PolynomialFeatures2DFromScratch:
    """Map ``[x1, x2]`` to monomials up to degree 1, 2, or 3.

    Columns are ordered by total degree.  Within each degree, the exponent of
    the first feature decreases: ``x1², x1*x2, x2²`` for degree two.
    """

    def __init__(self, degree, include_bias=False):
        if isinstance(degree, (bool, np.bool_)) or not isinstance(degree, Integral):
            raise TypeError("degree must be an integer")
        if degree not in (1, 2, 3):
            raise ValueError("degree must be one of 1, 2, or 3")
        if not isinstance(include_bias, (bool, np.bool_)):
            raise TypeError("include_bias must be a bool")
        self.degree = int(degree)
        self.include_bias = bool(include_bias)
        self.is_fitted_ = False

    @staticmethod
    def _validate_features(features):
        array = np.asarray(features)
        if array.ndim != 2:
            raise ValueError("features must be a two-dimensional array")
        if array.shape[0] == 0:
            raise ValueError("features must contain at least one sample")
        if array.shape[1] != 2:
            raise ValueError("PolynomialFeatures2DFromScratch requires exactly 2 features")
        if not np.issubdtype(array.dtype, np.number):
            raise ValueError("features must contain numeric values")
        try:
            float_array = np.array(array, dtype=float, copy=True)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("features must be safely convertible to float") from error
        if not np.all(np.isfinite(float_array)):
            raise ValueError("features must contain only finite values")
        return float_array

    def _build_powers(self):
        powers = []
        if self.include_bias:
            powers.append((0, 0))
        for total_degree in range(1, self.degree + 1):
            for first_power in range(total_degree, -1, -1):
                powers.append((first_power, total_degree - first_power))
        return np.asarray(powers, dtype=int)

    @staticmethod
    def _names_from_powers(powers, input_features):
        names = []
        for first_power, second_power in powers:
            terms = []
            for name, power in zip(input_features, (first_power, second_power)):
                if power == 1:
                    terms.append(str(name))
                elif power > 1:
                    terms.append(f"{name}^{power}")
            names.append(" ".join(terms) if terms else "1")
        return np.asarray(names, dtype=object)

    def fit(self, features, targets=None):
        feature_array = self._validate_features(features)
        self.n_features_in_ = feature_array.shape[1]
        self.powers_ = self._build_powers()
        self.n_output_features_ = len(self.powers_)
        self.feature_names_out_ = self._names_from_powers(
            self.powers_, ("x1", "x2")
        )
        self.is_fitted_ = True
        return self

    def transform(self, features):
        if not self.is_fitted_:
            raise RuntimeError("transformer must be fit before transform")
        feature_array = self._validate_features(features)
        columns = [
            feature_array[:, 0] ** first_power
            * feature_array[:, 1] ** second_power
            for first_power, second_power in self.powers_
        ]
        return np.column_stack(columns)

    def fit_transform(self, features, targets=None):
        return self.fit(features, targets).transform(features)

    def get_feature_names_out(self, input_features=None):
        if not self.is_fitted_:
            raise RuntimeError("transformer must be fit before feature names are available")
        if input_features is None:
            return self.feature_names_out_.copy()
        names = np.asarray(input_features, dtype=object)
        if names.ndim != 1 or names.size != 2:
            raise ValueError("input_features must contain exactly two names")
        return self._names_from_powers(self.powers_, names)

