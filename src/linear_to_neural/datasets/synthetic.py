import numpy as np
from sklearn.datasets import make_moons


def _validate_noise(noise):
    if not np.isscalar(noise) or not np.isfinite(noise) or not 0.0 <= noise <= 1.0:
        raise ValueError("noise must be a finite value between 0 and 1")
    return float(noise)


def _apply_label_noise(targets, noise, rng):
    noisy_targets = np.array(targets, copy=True)
    flip_mask = rng.random(len(noisy_targets)) < noise
    noisy_targets[flip_mask] = 1 - noisy_targets[flip_mask]
    return noisy_targets


def add_label_noise(targets, noise=0.0, random_state=42):
    """Flip each binary label independently with the requested probability."""
    noise = _validate_noise(noise)
    rng = np.random.default_rng(random_state)
    return _apply_label_noise(targets, noise, rng)


def generate_gaussian_data(
    n_samples=500,
    center_0=(-2, -2),
    center_1=(2, 2),
    covariance=None,
    noise=0.0,
    random_state=42,
):
    """Generate two Gaussian classes with optional independent label noise."""
    noise = _validate_noise(noise)
    rng = np.random.default_rng(random_state)
    if covariance is None:
        covariance = [[1, 0], [0, 1]]

    n_class_0 = n_samples // 2
    n_class_1 = n_samples - n_class_0
    class_0 = rng.multivariate_normal(center_0, covariance, size=n_class_0)
    class_1 = rng.multivariate_normal(center_1, covariance, size=n_class_1)
    features = np.vstack((class_0, class_1))
    targets = np.array([0] * n_class_0 + [1] * n_class_1)
    return features, _apply_label_noise(targets, noise, rng)


def generate_xor_data(n_samples=500, noise=0.0, random_state=42):
    """Generate a two-dimensional XOR dataset with optional label noise."""
    noise = _validate_noise(noise)
    rng = np.random.default_rng(random_state)
    features = rng.uniform(-1.0, 1.0, size=(n_samples, 2))
    targets = (features[:, 0] * features[:, 1] < 0.0).astype(int)
    return features, _apply_label_noise(targets, noise, rng)


def generate_circle_data(
    n_samples=500,
    radius=0.5,
    noise=0.0,
    random_state=42,
):
    """Generate a radial binary dataset with optional independent label noise."""
    noise = _validate_noise(noise)
    rng = np.random.default_rng(random_state)
    features = rng.uniform(-1.0, 1.0, size=(n_samples, 2))
    distances = np.sqrt(np.sum(features**2, axis=1))
    targets = (distances > radius).astype(int)
    return features, _apply_label_noise(targets, noise, rng)


def generate_moons_dataset(
    number_of_samples=500,
    noise=0.15,
    random_state=None,
):
    """Generate two interleaving moons without touching global NumPy RNG state."""
    if isinstance(number_of_samples, (bool, np.bool_)) or not isinstance(
        number_of_samples, (int, np.integer)
    ):
        raise TypeError("number_of_samples must be an integer")
    if number_of_samples < 2:
        raise ValueError("number_of_samples must be at least 2")
    if isinstance(noise, (bool, np.bool_)) or not np.isscalar(noise):
        raise TypeError("noise must be a real number")
    if not np.isfinite(noise) or noise < 0:
        raise ValueError("noise must be finite and non-negative")
    if random_state is not None and (
        isinstance(random_state, (bool, np.bool_))
        or not isinstance(random_state, (int, np.integer))
    ):
        raise TypeError("random_state must be None or an integer")

    if random_state is None:
        local_rng = np.random.default_rng()
        effective_seed = int(local_rng.integers(0, np.iinfo(np.int32).max))
    else:
        effective_seed = int(random_state)
    features, targets = make_moons(
        n_samples=int(number_of_samples),
        noise=float(noise),
        random_state=effective_seed,
    )
    return np.asarray(features, dtype=float), np.asarray(targets, dtype=int)
