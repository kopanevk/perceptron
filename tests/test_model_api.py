import numpy as np
import pytest

from linear_to_neural.models import (
    LinearHingeClassifierFromScratch,
    LogisticRegressionFromScratch,
)


MODEL_CLASSES = [LogisticRegressionFromScratch, LinearHingeClassifierFromScratch]


def _dataset():
    return np.array([[-1.0], [-0.5], [0.5], [1.0]]), np.array([0, 0, 1, 1])


@pytest.mark.parametrize("model_class", MODEL_CLASSES)
def test_prediction_before_fit_raises(model_class):
    model = model_class()

    with pytest.raises(RuntimeError, match="fit"):
        model.decision_function(np.ones((2, 1)))
    with pytest.raises(RuntimeError, match="fit"):
        model.predict(np.ones((2, 1)))


def test_logistic_predict_proba_before_fit_raises():
    with pytest.raises(RuntimeError, match="fit"):
        LogisticRegressionFromScratch().predict_proba(np.ones((2, 1)))


@pytest.mark.parametrize("model_class", MODEL_CLASSES)
@pytest.mark.parametrize(
    "features",
    [
        np.array([1.0, 2.0]),
        np.empty((0, 2)),
        np.empty((2, 0)),
        np.array([[0.0], [np.nan]]),
        np.array([[0.0], [np.inf]]),
        np.array([["a"], ["b"]]),
    ],
)
def test_fit_rejects_invalid_features(model_class, features):
    targets = np.array([0, 1])

    with pytest.raises(ValueError):
        model_class(epochs=1).fit(features, targets)


@pytest.mark.parametrize("model_class", MODEL_CLASSES)
@pytest.mark.parametrize(
    "targets",
    [
        np.array([[0], [1], [0], [1]]),
        np.array([0, 1, 0]),
        np.array([0, 0, 0, 0]),
        np.array([0, 1, 2, 1]),
        np.array([0.0, 1.0, 0.2, 1.0]),
        np.array([0.0, 1.0, np.nan, 1.0]),
        np.array([0.0, 1.0, np.inf, 1.0]),
    ],
)
def test_fit_rejects_invalid_targets(model_class, targets):
    features, _ = _dataset()

    with pytest.raises(ValueError):
        model_class(epochs=1).fit(features, targets)


@pytest.mark.parametrize("model_class", MODEL_CLASSES)
@pytest.mark.parametrize(
    "validation_data",
    [
        (),
        (np.ones((2, 1)),),
        (np.ones((2, 1)), np.array([0, 1]), "extra"),
        [np.ones((2, 1)), np.array([0, 1])],
        "invalid",
    ],
)
def test_fit_rejects_invalid_validation_data_format(model_class, validation_data):
    features, targets = _dataset()

    with pytest.raises(ValueError, match="validation_data"):
        model_class(epochs=1).fit(
            features, targets, validation_data=validation_data
        )


@pytest.mark.parametrize("model_class", MODEL_CLASSES)
def test_validation_features_must_match_training_feature_count(model_class):
    features, targets = _dataset()
    validation_data = (np.ones((2, 2)), np.array([0, 1]))

    with pytest.raises(ValueError, match="features"):
        model_class(epochs=1).fit(
            features, targets, validation_data=validation_data
        )


@pytest.mark.parametrize("model_class", MODEL_CLASSES)
def test_fit_does_not_modify_input_arrays(model_class):
    features, targets = _dataset()
    validation_features = features.copy()
    validation_targets = targets.copy()
    original_arrays = [
        features.copy(),
        targets.copy(),
        validation_features.copy(),
        validation_targets.copy(),
    ]

    model_class(epochs=2, random_state=5).fit(
        features,
        targets,
        validation_data=(validation_features, validation_targets),
    )

    for actual, expected in zip(
        (features, targets, validation_features, validation_targets), original_arrays
    ):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("model_class", MODEL_CLASSES)
def test_fit_sets_common_fitted_attributes(model_class):
    features, targets = _dataset()
    model = model_class(epochs=1, random_state=5).fit(features, targets)

    assert model.weights_.shape == (features.shape[1],)
    assert isinstance(model.bias_, float)
    np.testing.assert_array_equal(model.classes_, [0, 1])
    assert model.n_features_in_ == features.shape[1]
    assert model.is_fitted_
    assert set(model.history_) == {"train_loss", "validation_loss"}


@pytest.mark.parametrize("model_class", MODEL_CLASSES)
def test_predict_rejects_feature_count_mismatch(model_class):
    features, targets = _dataset()
    model = model_class(epochs=1).fit(features, targets)

    with pytest.raises(ValueError, match="features"):
        model.predict(np.ones((2, 2)))


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("learning_rate", 0.0),
        ("learning_rate", np.inf),
        ("epochs", 0),
        ("epochs", True),
        ("batch_size", 0),
        ("batch_size", True),
        ("l2_strength", -1.0),
        ("l2_strength", np.nan),
        ("momentum", -0.1),
        ("momentum", 1.0),
        ("random_state", 1.5),
        ("random_state", True),
        ("warm_start", 1),
    ],
)
def test_constructor_rejects_invalid_hyperparameters(parameter, value):
    with pytest.raises((TypeError, ValueError), match=parameter):
        LogisticRegressionFromScratch(**{parameter: value})
