import numpy as np
import pytest

from linear_to_neural.preprocessing import StandardScalerFromScratch


def test_fit_returns_self():
    scaler = StandardScalerFromScratch()

    assert scaler.fit(np.array([[1.0, 2.0], [3.0, 4.0]])) is scaler


def test_fit_stores_training_mean():
    features = np.array([[1.0, 4.0], [3.0, 8.0], [5.0, 12.0]])
    scaler = StandardScalerFromScratch().fit(features)

    np.testing.assert_allclose(scaler.mean_, np.mean(features, axis=0))


def test_fit_stores_training_standard_deviation():
    features = np.array([[1.0, 4.0], [3.0, 8.0], [5.0, 12.0]])
    scaler = StandardScalerFromScratch().fit(features)

    np.testing.assert_allclose(scaler.scale_, np.std(features, axis=0))


def test_transform_uses_saved_training_statistics():
    train = np.array([[0.0, 10.0], [2.0, 14.0]])
    validation = np.array([[4.0, 18.0]])
    scaler = StandardScalerFromScratch().fit(train)

    transformed = scaler.transform(validation)

    np.testing.assert_allclose(transformed, [[3.0, 3.0]])


def test_transform_does_not_refit_scaler():
    scaler = StandardScalerFromScratch().fit(
        np.array([[0.0, 10.0], [2.0, 14.0]])
    )
    mean_before = scaler.mean_.copy()
    scale_before = scaler.scale_.copy()

    scaler.transform(np.array([[1000.0, -1000.0]]))

    np.testing.assert_array_equal(scaler.mean_, mean_before)
    np.testing.assert_array_equal(scaler.scale_, scale_before)


def test_transform_does_not_modify_input_and_returns_float():
    train = np.array([[0, 10], [2, 14]])
    features = np.array([[4, 18]], dtype=np.int64)
    original = features.copy()
    scaler = StandardScalerFromScratch().fit(train)

    transformed = scaler.transform(features)

    np.testing.assert_array_equal(features, original)
    assert np.issubdtype(transformed.dtype, np.floating)


def test_fit_transform_matches_fit_then_transform():
    features = np.array([[1.0, 3.0], [2.0, 6.0], [4.0, 9.0]])

    direct = StandardScalerFromScratch().fit_transform(features)
    separate_scaler = StandardScalerFromScratch().fit(features)

    np.testing.assert_allclose(direct, separate_scaler.transform(features))


def test_constant_feature_becomes_zero():
    features = np.array([[7.0, 1.0], [7.0, 2.0], [7.0, 3.0]])
    scaler = StandardScalerFromScratch()

    transformed = scaler.fit_transform(features)

    assert scaler.scale_[0] == 1.0
    np.testing.assert_array_equal(transformed[:, 0], np.zeros(3))


def test_constant_feature_never_produces_nan_or_inf():
    features = np.array([[7.0, 1.0], [7.0, 2.0], [7.0, 3.0]])

    transformed = StandardScalerFromScratch().fit_transform(features)

    assert np.all(np.isfinite(transformed))


def test_transform_before_fit_raises_clear_error():
    with pytest.raises(RuntimeError, match="fit"):
        StandardScalerFromScratch().transform(np.ones((2, 2)))


def test_transform_rejects_different_number_of_features():
    scaler = StandardScalerFromScratch().fit(np.ones((2, 2)))

    with pytest.raises(ValueError, match="features"):
        scaler.transform(np.ones((2, 3)))


@pytest.mark.parametrize(
    "features",
    [
        np.empty((0, 2)),
        np.empty((2, 0)),
        np.array([[1.0, np.nan]]),
        np.array([[1.0, np.inf]]),
        np.array([1.0, 2.0]),
    ],
)
def test_fit_rejects_empty_non_finite_or_non_matrix_input(features):
    with pytest.raises(ValueError):
        StandardScalerFromScratch().fit(features)


def test_repeated_fit_replaces_old_statistics():
    scaler = StandardScalerFromScratch().fit(
        np.array([[0.0, 2.0], [2.0, 4.0]])
    )
    new_features = np.array([[100.0, 200.0], [104.0, 208.0]])

    scaler.fit(new_features)

    np.testing.assert_allclose(scaler.mean_, np.mean(new_features, axis=0))
    np.testing.assert_allclose(scaler.scale_, np.std(new_features, axis=0))
    assert scaler.n_features_in_ == 2
    assert scaler.is_fitted_
