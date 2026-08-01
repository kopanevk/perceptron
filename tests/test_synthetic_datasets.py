import numpy as np
import pytest

from linear_to_neural.datasets import add_label_noise


def test_add_label_noise_zero_and_one_have_exact_behavior_without_mutation():
    targets = np.array([0, 1, 1, 0, 1])
    original = targets.copy()

    unchanged = add_label_noise(targets, noise=0.0, random_state=11)
    inverted = add_label_noise(targets, noise=1.0, random_state=11)

    np.testing.assert_array_equal(unchanged, original)
    np.testing.assert_array_equal(inverted, 1 - original)
    np.testing.assert_array_equal(targets, original)
    assert unchanged is not targets


def test_add_label_noise_is_reproducible_for_a_fixed_seed():
    targets = np.tile(np.array([0, 1]), 50)

    first = add_label_noise(targets, noise=0.3, random_state=17)
    second = add_label_noise(targets, noise=0.3, random_state=17)

    np.testing.assert_array_equal(first, second)
    assert np.any(first != targets)
    assert np.any(first == targets)


@pytest.mark.parametrize("noise", (-0.1, 1.1, np.nan, np.inf, "0.5"))
def test_add_label_noise_rejects_invalid_probability(noise):
    with pytest.raises((TypeError, ValueError)):
        add_label_noise(np.array([0, 1]), noise=noise)
