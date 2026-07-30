import numpy as np
import pytest
from sklearn.preprocessing import PolynomialFeatures

from linear_to_neural.datasets import generate_moons_dataset
from linear_to_neural.feature_mapping import PolynomialFeatures2DFromScratch


FEATURES = np.array([[2.0, 3.0], [-1.0, 4.0]])


def test_degree_one_returns_original_two_features():
    transformed = PolynomialFeatures2DFromScratch(degree=1).fit_transform(FEATURES)
    np.testing.assert_array_equal(transformed, FEATURES)


def test_degree_two_values_and_order_are_exact():
    transformed = PolynomialFeatures2DFromScratch(degree=2).fit_transform(FEATURES)
    expected = np.array([[2, 3, 4, 6, 9], [-1, 4, 1, -4, 16]], dtype=float)
    np.testing.assert_array_equal(transformed, expected)


def test_degree_three_values_and_order_are_exact():
    transformed = PolynomialFeatures2DFromScratch(degree=3).fit_transform(FEATURES)
    expected = np.array(
        [
            [2, 3, 4, 6, 9, 8, 12, 18, 27],
            [-1, 4, 1, -4, 16, -1, 4, -16, 64],
        ],
        dtype=float,
    )
    np.testing.assert_array_equal(transformed, expected)


def test_powers_names_and_column_order_are_deterministic():
    first = PolynomialFeatures2DFromScratch(degree=3).fit(FEATURES)
    second = PolynomialFeatures2DFromScratch(degree=3).fit(FEATURES)

    expected_powers = np.array(
        [[1, 0], [0, 1], [2, 0], [1, 1], [0, 2], [3, 0], [2, 1], [1, 2], [0, 3]]
    )
    np.testing.assert_array_equal(first.powers_, expected_powers)
    np.testing.assert_array_equal(first.powers_, second.powers_)
    np.testing.assert_array_equal(
        first.get_feature_names_out(),
        ["x1", "x2", "x1^2", "x1 x2", "x2^2", "x1^3", "x1^2 x2", "x1 x2^2", "x2^3"],
    )
    np.testing.assert_array_equal(
        first.get_feature_names_out(["a", "b"]),
        ["a", "b", "a^2", "a b", "b^2", "a^3", "a^2 b", "a b^2", "b^3"],
    )


def test_include_bias_adds_leading_constant_column():
    mapper = PolynomialFeatures2DFromScratch(degree=2, include_bias=True)
    transformed = mapper.fit_transform(FEATURES)

    np.testing.assert_array_equal(transformed[:, 0], np.ones(len(FEATURES)))
    np.testing.assert_array_equal(mapper.powers_[0], [0, 0])
    assert mapper.get_feature_names_out()[0] == "1"
    assert mapper.n_output_features_ == 6


def test_mapping_does_not_modify_input_and_converts_integers_to_float():
    integer_features = np.array([[2, 3], [-1, 4]], dtype=int)
    original = integer_features.copy()

    transformed = PolynomialFeatures2DFromScratch(degree=2).fit_transform(integer_features)

    np.testing.assert_array_equal(integer_features, original)
    assert np.issubdtype(transformed.dtype, np.floating)


@pytest.mark.parametrize(
    "features",
    [
        np.array([[1.0, np.nan]]),
        np.array([[1.0, np.inf]]),
        np.ones((3, 1)),
        np.ones((3, 3)),
        np.ones(3),
    ],
)
def test_invalid_feature_values_or_shape_are_rejected(features):
    with pytest.raises(ValueError):
        PolynomialFeatures2DFromScratch(degree=2).fit(features)


@pytest.mark.parametrize("degree", [True, 0, 4, 1.5, "2"])
def test_invalid_degree_is_rejected(degree):
    with pytest.raises((TypeError, ValueError)):
        PolynomialFeatures2DFromScratch(degree=degree)


def test_transform_before_fit_and_invalid_feature_names_are_rejected():
    mapper = PolynomialFeatures2DFromScratch(degree=2)
    with pytest.raises(RuntimeError):
        mapper.transform(FEATURES)
    mapper.fit(FEATURES)
    with pytest.raises(ValueError):
        mapper.get_feature_names_out(["only_one"])


@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("include_bias", [False, True])
def test_supported_mapping_matches_sklearn(degree, include_bias):
    custom = PolynomialFeatures2DFromScratch(
        degree=degree, include_bias=include_bias
    ).fit_transform(FEATURES)
    reference = PolynomialFeatures(
        degree=degree, include_bias=include_bias
    ).fit_transform(FEATURES)
    np.testing.assert_array_equal(custom, reference)


def test_moons_generator_is_reproducible_typed_and_rng_isolated():
    state = np.random.get_state()
    before = (state[0], state[1].copy(), state[2], state[3], state[4])

    first_features, first_targets = generate_moons_dataset(
        number_of_samples=100, noise=0.1, random_state=31
    )
    second_features, second_targets = generate_moons_dataset(
        number_of_samples=100, noise=0.1, random_state=31
    )

    after = np.random.get_state()
    np.testing.assert_array_equal(first_features, second_features)
    np.testing.assert_array_equal(first_targets, second_targets)
    assert first_features.dtype.kind == "f"
    assert first_targets.dtype.kind in "iu"
    assert set(first_targets) == {0, 1}
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"number_of_samples": True},
        {"number_of_samples": 1},
        {"noise": -0.1},
        {"noise": np.inf},
        {"random_state": 1.5},
    ],
)
def test_moons_generator_rejects_invalid_parameters(kwargs):
    with pytest.raises((TypeError, ValueError)):
        generate_moons_dataset(**kwargs)

