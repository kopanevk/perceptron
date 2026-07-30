import numpy as np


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
    noise = _validate_noise(noise)
    rng = np.random.default_rng(random_state)
    features = rng.uniform(-1.0, 1.0, size=(n_samples, 2))
    distances = np.sqrt(np.sum(features**2, axis=1))
    targets = (distances > radius).astype(int)
    return features, _apply_label_noise(targets, noise, rng)
