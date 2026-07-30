"""Educational binary linear classifiers implemented with NumPy."""

from .datasets import generate_moons_dataset
from .feature_mapping import PolynomialFeatures2DFromScratch
from .models import (
    ClassicalPerceptronFromScratch,
    LinearHingeClassifierFromScratch,
    LogisticRegressionFromScratch,
)

__all__ = [
    "ClassicalPerceptronFromScratch",
    "LinearHingeClassifierFromScratch",
    "LogisticRegressionFromScratch",
    "PolynomialFeatures2DFromScratch",
    "generate_moons_dataset",
]
