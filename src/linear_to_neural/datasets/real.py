"""Validated loaders for bundled real binary-classification datasets."""

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from sklearn.datasets import load_breast_cancer as sklearn_load_breast_cancer


@dataclass(frozen=True)
class RealBinaryDataset:
    """Store real binary dataset values."""
    features: np.ndarray
    targets: np.ndarray
    feature_names: tuple[str, ...]
    negative_class_name: str
    positive_class_name: str
    dataset_name: str
    source_name: str
    original_target_mapping: Mapping[int, str]
    applied_target_mapping: Mapping[int, str]


def load_breast_cancer_dataset():
    """Load sklearn's bundled Wisconsin dataset with malignant as class 1."""
    bunch = sklearn_load_breast_cancer()
    features = np.array(bunch.data, dtype=np.float64, copy=True)
    original_targets = np.array(bunch.target, copy=True)
    feature_names = tuple(str(value) for value in bunch.feature_names)

    if features.shape != (569, 30):
        raise ValueError(f"unexpected breast-cancer feature shape: {features.shape}")
    if original_targets.shape != (569,):
        raise ValueError(f"unexpected breast-cancer target shape: {original_targets.shape}")
    if len(feature_names) != 30:
        raise ValueError("breast-cancer dataset must contain 30 feature names")
    if not np.issubdtype(features.dtype, np.number):
        raise ValueError("breast-cancer features must be numeric")
    if not np.all(np.isfinite(features)):
        raise ValueError("breast-cancer features must contain only finite values")
    if not np.issubdtype(original_targets.dtype, np.integer):
        raise ValueError("breast-cancer targets must be integers")
    if not np.all(np.isfinite(original_targets)):
        raise ValueError("breast-cancer targets must contain only finite values")
    if not np.array_equal(np.unique(original_targets), np.array([0, 1])):
        raise ValueError("unexpected sklearn breast-cancer target labels")

    targets = (original_targets == 0).astype(np.int64)
    if np.count_nonzero(targets == 1) != 212:
        raise ValueError("expected 212 malignant samples after target remapping")
    if np.count_nonzero(targets == 0) != 357:
        raise ValueError("expected 357 benign samples after target remapping")

    return RealBinaryDataset(
        features=features,
        targets=targets,
        feature_names=feature_names,
        negative_class_name="benign",
        positive_class_name="malignant",
        dataset_name="breast_cancer_wisconsin_diagnostic",
        source_name="sklearn.datasets.load_breast_cancer",
        original_target_mapping={0: "malignant", 1: "benign"},
        applied_target_mapping={0: "benign", 1: "malignant"},
    )
