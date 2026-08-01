from dataclasses import replace

import numpy as np

import linear_to_neural.model_selection as model_selection
from linear_to_neural.model_selection import (
    ModelConfiguration,
    evaluate_fitted_configuration,
    fit_final_configuration,
    run_evaluation_protocol,
    select_best_configuration,
    stratified_train_test_split,
)
from linear_to_neural.models import LogisticRegressionFromScratch
from linear_to_neural.preprocessing import StandardScalerFromScratch


def _outer_split():
    targets = np.tile([0, 1], 20)
    features = np.column_stack(
        (np.linspace(-2.0, 2.0, len(targets)), targets.astype(float))
    )
    return stratified_train_test_split(
        features, targets, test_size=0.25, random_state=31
    )


def _configurations(model_class=LogisticRegressionFromScratch):
    return [
        ModelConfiguration(
            model_class=model_class, learning_rate=0.01, epochs=3, batch_size=8
        ),
        ModelConfiguration(
            model_class=model_class, learning_rate=0.1, epochs=3, batch_size=8
        ),
    ]


class ProtocolSpyScaler(StandardScalerFromScratch):
    fit_calls = []

    def fit(self, features):
        type(self).fit_calls.append(np.array(features, copy=True))
        return super().fit(features)


class ProtocolSpyModel:
    fit_calls = []
    predict_calls = []

    def __init__(self, **kwargs):
        self.majority_class = 0

    def fit(self, features, targets, *, validation_data=None):
        type(self).fit_calls.append(
            {
                "features": np.array(features, copy=True),
                "targets": np.array(targets, copy=True),
                "validation_data": validation_data,
            }
        )
        values, counts = np.unique(targets, return_counts=True)
        self.majority_class = values[np.argmax(counts)]
        return self

    def predict(self, features):
        type(self).predict_calls.append(np.array(features, copy=True))
        return np.full(len(features), self.majority_class)


def _install_protocol_spies(monkeypatch):
    ProtocolSpyScaler.fit_calls.clear()
    ProtocolSpyModel.fit_calls.clear()
    ProtocolSpyModel.predict_calls.clear()
    monkeypatch.setattr(
        model_selection, "StandardScalerFromScratch", ProtocolSpyScaler
    )


def test_hyperparameter_selection_never_fits_on_outer_test(monkeypatch):
    split = _outer_split()
    test_with_sentinel = split.test_features.copy()
    test_with_sentinel[:, 0] = 9_999_999.0
    split = replace(split, test_features=test_with_sentinel)
    _install_protocol_spies(monkeypatch)

    run_evaluation_protocol(
        split, _configurations(ProtocolSpyModel), folds=4, random_state=31
    )

    assert all(
        not np.any(fit_features == 9_999_999.0)
        for fit_features in ProtocolSpyScaler.fit_calls
    )


def test_final_scaler_is_fit_once_on_full_outer_train(monkeypatch):
    split = _outer_split()
    _install_protocol_spies(monkeypatch)

    run_evaluation_protocol(
        split, _configurations(ProtocolSpyModel), folds=4, random_state=31
    )

    full_train_calls = [
        call
        for call in ProtocolSpyScaler.fit_calls
        if call.shape == split.train_features.shape
    ]
    assert len(full_train_calls) == 1
    np.testing.assert_array_equal(full_train_calls[0], split.train_features)


def test_final_model_is_fit_once_on_full_outer_train(monkeypatch):
    split = _outer_split()
    _install_protocol_spies(monkeypatch)

    run_evaluation_protocol(
        split, _configurations(ProtocolSpyModel), folds=4, random_state=31
    )

    final_calls = [
        call
        for call in ProtocolSpyModel.fit_calls
        if len(call["features"]) == len(split.train_targets)
    ]
    assert len(final_calls) == 1
    np.testing.assert_array_equal(final_calls[0]["targets"], split.train_targets)


def test_outer_test_is_used_only_by_final_evaluation(monkeypatch):
    split = _outer_split()
    _install_protocol_spies(monkeypatch)

    run_evaluation_protocol(
        split, _configurations(ProtocolSpyModel), folds=4, random_state=31
    )

    test_sized_predictions = [
        call
        for call in ProtocolSpyModel.predict_calls
        if len(call) == len(split.test_targets)
    ]
    assert len(test_sized_predictions) == 1
    assert ProtocolSpyModel.predict_calls[-1].shape[0] == len(split.test_targets)


def test_changing_outer_test_labels_does_not_change_selected_configuration():
    split = _outer_split()
    changed = replace(split, test_targets=1 - split.test_targets)

    original = run_evaluation_protocol(
        split, _configurations(), folds=4, random_state=31
    )
    modified = run_evaluation_protocol(
        changed, _configurations(), folds=4, random_state=31
    )

    assert original.selection.best_configuration == modified.selection.best_configuration
    np.testing.assert_allclose(
        original.selection.best_result.fold_metrics,
        modified.selection.best_result.fold_metrics,
    )


def test_changing_outer_test_features_does_not_change_cv_scores():
    split = _outer_split()
    changed = replace(split, test_features=split.test_features + 1_000_000.0)

    original = run_evaluation_protocol(
        split, _configurations(), folds=4, random_state=31
    )
    modified = run_evaluation_protocol(
        changed, _configurations(), folds=4, random_state=31
    )

    for original_cv, modified_cv in zip(
        original.selection.results, modified.selection.results
    ):
        np.testing.assert_allclose(
            original_cv.fold_metrics, modified_cv.fold_metrics
        )


def test_final_model_does_not_receive_outer_test_as_validation(monkeypatch):
    split = _outer_split()
    _install_protocol_spies(monkeypatch)

    run_evaluation_protocol(
        split, _configurations(ProtocolSpyModel), folds=4, random_state=31
    )

    final_call = ProtocolSpyModel.fit_calls[-1]
    assert final_call["validation_data"] is None


def test_current_model_fit_works_without_validation():
    features = np.array([[-1.0], [1.0], [-2.0], [2.0]])
    targets = np.array([0, 1, 0, 1])
    model = LogisticRegressionFromScratch(
        epochs=2, learning_rate=0.1, batch_size=2, random_state=7
    )

    model.fit(features, targets)

    assert len(model.history_["train_loss"]) == 2
    assert model.history_["validation_loss"] == []
