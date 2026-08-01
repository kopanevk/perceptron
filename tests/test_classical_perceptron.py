import numpy as np
import pytest

from linear_to_neural.models import ClassicalPerceptronFromScratch


def _separable_data():
    features = np.array([[-2.0, -1.0], [-1.0, -2.0], [1.0, 2.0], [2.0, 1.0]])
    targets = np.array([0, 0, 1, 1])
    return features, targets


def test_perceptron_converges_and_predicts_separable_data():
    features, targets = _separable_data()
    model = ClassicalPerceptronFromScratch(
        learning_rate=1.0,
        max_epochs=20,
        shuffle=False,
        random_state=7,
    )

    returned = model.fit(features, targets)

    assert returned is model
    assert model.converged_
    np.testing.assert_array_equal(model.predict(features), targets)
    np.testing.assert_array_equal(model.classes_, [0, 1])


def test_one_epoch_matches_manual_classical_update():
    features = np.array([[2.0, -1.0], [-2.0, 1.0]])
    targets = np.array([1, 0])
    model = ClassicalPerceptronFromScratch(
        learning_rate=0.5,
        max_epochs=1,
        shuffle=False,
        early_stopping=False,
    )

    model.fit(features, targets)

    np.testing.assert_allclose(model.weights_, [1.0, -0.5])
    assert model.bias_ == pytest.approx(0.5)
    assert model.history_["errors"] == [1]


def test_zero_error_epoch_stops_training_early():
    features, targets = _separable_data()
    model = ClassicalPerceptronFromScratch(max_epochs=100, shuffle=False)

    model.fit(features, targets)

    assert model.history_["errors"][-1] == 0
    assert model.n_iter_ < 100
    assert model.converged_


def test_nonlinear_data_can_finish_without_convergence_or_exception():
    features = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    targets = np.array([0, 1, 1, 0])
    model = ClassicalPerceptronFromScratch(
        max_epochs=5,
        shuffle=False,
        early_stopping=True,
    )

    model.fit(features, targets)

    assert not model.converged_
    assert model.n_iter_ == 5
    assert all(errors > 0 for errors in model.history_["errors"])


@pytest.mark.parametrize("targets", [np.array([0, 2, 1, 0]), np.array([-1, 1, 1, -1])])
def test_fit_rejects_non_binary_public_labels(targets):
    features, _ = _separable_data()
    with pytest.raises(ValueError):
        ClassicalPerceptronFromScratch().fit(features, targets)


def test_predict_before_fit_and_feature_mismatch_are_rejected():
    model = ClassicalPerceptronFromScratch()
    with pytest.raises(RuntimeError):
        model.predict(np.ones((2, 2)))

    features, targets = _separable_data()
    model.fit(features, targets)
    with pytest.raises(ValueError):
        model.decision_function(np.ones((2, 3)))


def test_repeat_fit_resets_state_and_is_reproducible():
    features, targets = _separable_data()
    model = ClassicalPerceptronFromScratch(
        max_epochs=4,
        shuffle=True,
        random_state=19,
        early_stopping=False,
    )

    model.fit(features, targets)
    first = (model.weights_.copy(), model.bias_, tuple(model.history_["errors"]))
    model.fit(features, targets)
    second = (model.weights_.copy(), model.bias_, tuple(model.history_["errors"]))

    np.testing.assert_array_equal(first[0], second[0])
    assert first[1:] == second[1:]


def test_warm_start_continues_parameters_rng_and_history():
    features, targets = _separable_data()
    model = ClassicalPerceptronFromScratch(
        max_epochs=2,
        shuffle=True,
        random_state=23,
        warm_start=True,
        early_stopping=False,
    )

    model.fit(features, targets)
    first_history = tuple(model.history_["errors"])
    first_n_iter = model.n_iter_
    model.fit(features, targets)

    assert model.history_["errors"][:first_n_iter] == list(first_history)
    assert model.n_iter_ == first_n_iter + 2

    with pytest.raises(ValueError):
        model.fit(np.ones((4, 3)), targets)


def test_seeded_models_use_local_rng_and_do_not_change_global_rng():
    features, targets = _separable_data()
    state = np.random.get_state()
    before = (state[0], state[1].copy(), state[2], state[3], state[4])

    first = ClassicalPerceptronFromScratch(
        max_epochs=3,
        shuffle=True,
        random_state=29,
        early_stopping=False,
    ).fit(features, targets)
    second = ClassicalPerceptronFromScratch(
        max_epochs=3,
        shuffle=True,
        random_state=29,
        early_stopping=False,
    ).fit(features, targets)

    after = np.random.get_state()
    np.testing.assert_array_equal(first.weights_, second.weights_)
    assert first.bias_ == second.bias_
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def test_perceptron_has_no_probability_api():
    assert not hasattr(ClassicalPerceptronFromScratch(), "predict_proba")

