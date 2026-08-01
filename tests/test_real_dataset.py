import numpy as np
from sklearn.datasets import load_breast_cancer

from linear_to_neural.datasets import load_breast_cancer_dataset


def test_real_loader_dimensions_dtype_mapping_and_counts():
    dataset = load_breast_cancer_dataset()

    assert dataset.features.shape == (569, 30)
    assert dataset.targets.shape == (569,)
    assert len(dataset.feature_names) == 30
    assert dataset.features.dtype == np.float64
    assert np.issubdtype(dataset.targets.dtype, np.integer)
    np.testing.assert_array_equal(np.unique(dataset.targets), np.array([0, 1]))
    assert dataset.negative_class_name == "benign"
    assert dataset.positive_class_name == "malignant"
    assert np.count_nonzero(dataset.targets == 1) == 212
    assert np.count_nonzero(dataset.targets == 0) == 357
    assert dataset.original_target_mapping == {0: "malignant", 1: "benign"}
    assert dataset.applied_target_mapping == {0: "benign", 1: "malignant"}
    assert np.all(np.isfinite(dataset.features))
    assert np.all(np.isfinite(dataset.targets))


def test_loader_is_reproducible_returns_independent_arrays_and_preserves_rng():
    np.random.seed(801)
    expected = np.random.random(8)
    np.random.seed(801)
    first = load_breast_cancer_dataset()
    second = load_breast_cancer_dataset()

    np.testing.assert_array_equal(first.features, second.features)
    np.testing.assert_array_equal(first.targets, second.targets)
    assert first.feature_names == second.feature_names
    assert not np.shares_memory(first.features, second.features)
    assert not np.shares_memory(first.targets, second.targets)
    np.testing.assert_array_equal(np.random.random(8), expected)


def test_loader_does_not_mutate_sklearn_bunch(monkeypatch):
    original = load_breast_cancer()
    features_before = original.data.copy()
    targets_before = original.target.copy()
    names_before = original.feature_names.copy()

    monkeypatch.setattr(
        "linear_to_neural.datasets.real.sklearn_load_breast_cancer",
        lambda: original,
    )
    loaded = load_breast_cancer_dataset()

    np.testing.assert_array_equal(original.data, features_before)
    np.testing.assert_array_equal(original.target, targets_before)
    np.testing.assert_array_equal(original.feature_names, names_before)
    assert not np.shares_memory(loaded.features, original.data)


def test_loader_uses_bundled_sklearn_data_without_fetch_api(monkeypatch):
    import sklearn.datasets

    monkeypatch.setattr(
        sklearn.datasets,
        "fetch_openml",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("network fetch")),
    )
    assert load_breast_cancer_dataset().features.shape == (569, 30)
