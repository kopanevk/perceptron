import numpy as np
import pytest

from linear_to_neural.models import (
    ClassicalPerceptronFromScratch,
    LinearHingeClassifierFromScratch,
    LogisticRegressionFromScratch,
    MLPBinaryClassifierFromScratch,
)
from linear_to_neural.torch_models import TorchMLPBinaryClassifier


FEATURES = np.array([[-1.0], [-0.5], [0.5], [1.0]])


@pytest.fixture(
    params=(
        lambda: LogisticRegressionFromScratch(epochs=1, batch_size=4),
        lambda: LinearHingeClassifierFromScratch(epochs=1, batch_size=4),
        lambda: ClassicalPerceptronFromScratch(max_epochs=1),
        lambda: MLPBinaryClassifierFromScratch(max_epochs=1, batch_size=4),
        lambda: TorchMLPBinaryClassifier(max_epochs=1, batch_size=4),
    )
)
def binary_classifier(request):
    return request.param()


def test_all_classifiers_accept_exact_float_binary_labels(binary_classifier):
    targets = np.array([0.0, 0.0, 1.0, 1.0])

    fitted = binary_classifier.fit(FEATURES, targets)

    np.testing.assert_array_equal(fitted.classes_, np.array([0, 1]))
    assert np.issubdtype(fitted.classes_.dtype, np.integer)


@pytest.mark.parametrize(
    "targets",
    (
        np.array(["0", "0", "1", "1"]),
        np.array([False, False, True, True]),
        np.array([0.0, 0.0, 0.5, 1.0]),
        np.array([0.0, 0.0, 2.0, 1.0]),
        np.array([0.0, 0.0, np.nan, 1.0]),
        np.array([0.0, 0.0, np.inf, 1.0]),
    ),
)
def test_all_classifiers_reject_non_binary_or_non_numeric_labels(
    binary_classifier, targets
):
    with pytest.raises(ValueError):
        binary_classifier.fit(FEATURES, targets)
