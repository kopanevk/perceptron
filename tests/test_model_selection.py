import inspect

import numpy as np
import pytest

import model_selection
from model_selection import (
    ModelConfiguration,
    cross_validate_configuration,
    select_best_configuration,
    stratified_k_fold,
    stratified_train_test_split,
)
from preprocessing import StandardScalerFromScratch


def _dataset(n_samples=40):
    sample_ids = np.arange(n_samples, dtype=float)
    features = np.column_stack((sample_ids, (sample_ids % 7) - 3.0))
    targets = np.tile([0, 1], n_samples // 2)
    return features, targets


class SpyScaler(StandardScalerFromScratch):
    instances = []

    def __init__(self):
        super().__init__()
        self.fit_features = None
        type(self).instances.append(self)

    def fit(self, features):
        self.fit_features = np.array(features, copy=True)
        return super().fit(features)


class SpyModel:
    instances = []

    def __init__(self, n_features, **kwargs):
        self.fit_features = None
        self.fit_targets = None
        self.validation_features = None
        self.majority_class = 0
        type(self).instances.append(self)

    def fit(
        self,
        X_train,
        y_train,
        X_val=None,
        y_val=None,
        **kwargs,
    ):
        self.fit_features = np.array(X_train, copy=True)
        self.fit_targets = np.array(y_train, copy=True)
        self.validation_features = (
            None if X_val is None else np.array(X_val, copy=True)
        )
        values, counts = np.unique(y_train, return_counts=True)
        self.majority_class = values[np.argmax(counts)]
        return self

    def predict(self, features):
        return np.full(len(features), self.majority_class)


@pytest.fixture(autouse=True)
def _clear_spies():
    SpyScaler.instances.clear()
    SpyModel.instances.clear()


def test_outer_train_and_test_do_not_overlap():
    features, targets = _dataset()

    split = stratified_train_test_split(features, targets, random_state=7)

    assert set(split.train_indices).isdisjoint(split.test_indices)
    assert sorted(np.concatenate((split.train_indices, split.test_indices))) == list(
        range(len(targets))
    )


def test_outer_split_preserves_class_ratio_reasonably():
    features, targets = _dataset()

    split = stratified_train_test_split(
        features, targets, test_size=0.25, random_state=7
    )

    assert np.mean(split.train_targets) == pytest.approx(np.mean(targets), abs=0.05)
    assert np.mean(split.test_targets) == pytest.approx(np.mean(targets), abs=0.05)


def test_fold_train_and_validation_do_not_overlap():
    _, targets = _dataset()

    for train_indices, validation_indices in stratified_k_fold(
        targets, n_splits=5, random_state=11
    ):
        assert set(train_indices).isdisjoint(validation_indices)


def test_each_sample_is_validation_exactly_once():
    _, targets = _dataset()
    folds = stratified_k_fold(targets, n_splits=5, random_state=11)

    validation_indices = np.concatenate([validation for _, validation in folds])

    np.testing.assert_array_equal(np.sort(validation_indices), np.arange(len(targets)))


def test_outer_test_never_appears_in_cv_fold():
    features, targets = _dataset()
    split = stratified_train_test_split(features, targets, random_state=13)
    folds = stratified_k_fold(split.train_targets, n_splits=5, random_state=13)

    for train_local, validation_local in folds:
        train_original = split.train_indices[train_local]
        validation_original = split.train_indices[validation_local]
        assert set(train_original).isdisjoint(split.test_indices)
        assert set(validation_original).isdisjoint(split.test_indices)


def test_each_fold_scaler_is_fit_only_on_fold_train(monkeypatch):
    features, targets = _dataset()
    folds = stratified_k_fold(targets, n_splits=4, random_state=5)
    monkeypatch.setattr(model_selection, "StandardScalerFromScratch", SpyScaler)
    monkeypatch.setattr(model_selection, "SingleLayerPerceptron", SpyModel)

    cross_validate_configuration(
        features,
        targets,
        ModelConfiguration(epochs=1),
        folds=4,
        random_state=5,
    )

    assert len(SpyScaler.instances) == 4
    for scaler, (train_indices, _) in zip(SpyScaler.instances, folds):
        np.testing.assert_array_equal(scaler.fit_features, features[train_indices])


def test_validation_outlier_does_not_affect_fold_train_statistics(monkeypatch):
    features, targets = _dataset()
    folds = stratified_k_fold(targets, n_splits=4, random_state=17)
    first_train, first_validation = folds[0]
    features[first_validation[0], 0] = 1_000_000.0
    monkeypatch.setattr(model_selection, "StandardScalerFromScratch", SpyScaler)
    monkeypatch.setattr(model_selection, "SingleLayerPerceptron", SpyModel)

    cross_validate_configuration(
        features,
        targets,
        ModelConfiguration(epochs=1),
        folds=4,
        random_state=17,
    )

    np.testing.assert_allclose(
        SpyScaler.instances[0].mean_, np.mean(features[first_train], axis=0)
    )
    assert SpyScaler.instances[0].mean_[0] != pytest.approx(
        np.mean(features[:, 0])
    )


def test_cross_validation_creates_a_new_model_for_each_fold(monkeypatch):
    features, targets = _dataset()
    monkeypatch.setattr(model_selection, "SingleLayerPerceptron", SpyModel)

    cross_validate_configuration(
        features, targets, ModelConfiguration(epochs=1), folds=5, random_state=3
    )

    assert len(SpyModel.instances) == 5
    assert len({id(model) for model in SpyModel.instances}) == 5


def test_cross_validation_creates_a_new_scaler_for_each_fold(monkeypatch):
    features, targets = _dataset()
    monkeypatch.setattr(model_selection, "StandardScalerFromScratch", SpyScaler)
    monkeypatch.setattr(model_selection, "SingleLayerPerceptron", SpyModel)

    cross_validate_configuration(
        features, targets, ModelConfiguration(epochs=1), folds=5, random_state=3
    )

    assert len(SpyScaler.instances) == 5
    assert len({id(scaler) for scaler in SpyScaler.instances}) == 5


def test_model_selection_api_does_not_accept_test_data():
    parameters = inspect.signature(select_best_configuration).parameters
    forbidden = {"X_test", "y_test", "test_features", "test_targets"}

    assert forbidden.isdisjoint(parameters)
    features, targets = _dataset()
    with pytest.raises(TypeError):
        select_best_configuration(
            features,
            targets,
            [ModelConfiguration(epochs=1)],
            test_features=features,
        )


def test_same_seed_reproduces_split_and_cv_result():
    features, targets = _dataset()
    first_split = stratified_train_test_split(features, targets, random_state=23)
    second_split = stratified_train_test_split(features, targets, random_state=23)
    configuration = ModelConfiguration(epochs=3, learning_rate=0.05)

    first_result = cross_validate_configuration(
        first_split.train_features,
        first_split.train_targets,
        configuration,
        folds=4,
        random_state=23,
    )
    second_result = cross_validate_configuration(
        second_split.train_features,
        second_split.train_targets,
        configuration,
        folds=4,
        random_state=23,
    )

    np.testing.assert_array_equal(first_split.train_indices, second_split.train_indices)
    np.testing.assert_allclose(first_result.fold_metrics, second_result.fold_metrics)
