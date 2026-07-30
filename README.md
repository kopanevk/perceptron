# Linear Classifiers from Scratch

Учебно-исследовательский проект с явными реализациями бинарной логистической
регрессии и линейного hinge-loss классификатора на NumPy. Готовые estimator-классы
из scikit-learn не используются; `sklearn.datasets.make_classification` нужен
только для части синтетических экспериментов.

> **Results are preliminary single-seed measurements.** Они иллюстрируют работу
> протокола, но не задают универсальный рейтинг моделей или гиперпараметров.

## Installation

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
```

Проект использует src-layout, а импортируемый package называется
`linear_to_neural`.

## Implemented models

### LogisticRegressionFromScratch

Линейный score и вероятность положительного класса:

```text
z = X @ weights + bias
p(y=1 | X) = sigmoid(z)
```

Objective:

```text
mean(logaddexp(0, z) - y * z)
+ l2_strength * ||weights||² / 2
```

- публичные labels: `{0, 1}`;
- `decision_function` возвращает непрерывный score `z`;
- `predict_proba` возвращает `[P(class 0), P(class 1)]`;
- `predict` использует порог `P(class 1) >= 0.5`.

### LinearHingeClassifierFromScratch

Публичные labels `{0, 1}` внутри `fit` преобразуются в `{-1, +1}`. Objective:

```text
mean(max(0, 1 - signed_y * score))
+ l2_strength * ||weights||² / 2
```

- `decision_function` имеет тот же смысл: `X @ weights + bias`;
- `predict` использует порог `score >= 0` и возвращает `{0, 1}`;
- `predict_proba` отсутствует, потому что hinge score не является вероятностью.

Bias не регуляризуется ни в одной модели.

## API

```python
from linear_to_neural.models import (
    LinearHingeClassifierFromScratch,
    LogisticRegressionFromScratch,
)

model = LogisticRegressionFromScratch(
    learning_rate=0.1,
    epochs=100,
    batch_size=32,
    l2_strength=0.01,
    momentum=0.9,
    random_state=42,
    warm_start=False,
)

model.fit(train_features, train_targets)
scores = model.decision_function(test_features)
probabilities = model.predict_proba(test_features)
predictions = model.predict(test_features)
```

Общий интерфейс моделей:

| Method | Logistic | Linear hinge | Результат |
|---|---:|---:|---|
| `fit(features, targets, *, validation_data=None)` | Да | Да | Обученная модель (`self`) |
| `decision_function(features)` | Да | Да | `(n_samples,)` linear scores |
| `predict(features)` | Да | Да | `(n_samples,)`, labels `{0,1}` |
| `predict_proba(features)` | Да | Нет | `(n_samples, 2)` probabilities |

`validation_data=(validation_features, validation_targets)` используется только
для `history_["validation_loss"]`; early stopping отсутствует. Outer test никогда
не передаётся как validation.

При `warm_start=False` каждый `fit` заново создаёт веса, momentum state, историю
и локальный generator из `random_state`. При `warm_start=True` повторный `fit`
продолжает веса, momentum, RNG и `history_`. Все случайные операции используют
`np.random.default_rng`; модели и генераторы датасетов не меняют global NumPy RNG.

После обучения доступны:

```text
weights_
bias_
classes_ == [0, 1]
n_features_in_
history_ = {"train_loss": [...], "validation_loss": [...]}
is_fitted_
```

## Why this is not a classical perceptron

Репозиторий первоначально назывался `perceptron`, но аудит objectives показал:

- sigmoid и binary cross-entropy соответствуют logistic regression;
- margin objective соответствует linear hinge-loss classifier;
- ни одна из этих objectives не является правилом обновления классического
  перцептрона Розенблатта.

Classical perceptron не реализован. Если он появится, это будет отдельная модель,
а не режим одной из существующих.

## Evaluation protocol

```text
full dataset
    -> outer train / outer test
    -> cross-validation only on outer train
    -> fresh scaler and model inside each fold
    -> select configuration by validation metric
    -> fresh scaler + fresh model on complete outer train
    -> one final evaluation on outer test
```

Масштабирование всего outer train до folds было бы leakage: statistics включали
бы fold-validation объекты. Поэтому `StandardScalerFromScratch.fit` вызывается
отдельно на train-части каждой fold. `ModelConfiguration` содержит конкретный
`model_class`, а не строковый переключатель objective.

## Project structure

```text
project-root/
├── pyproject.toml
├── README.md
├── src/
│   └── linear_to_neural/
│       ├── __init__.py
│       ├── metrics.py
│       ├── model_selection.py
│       ├── preprocessing.py
│       ├── datasets/
│       │   ├── __init__.py
│       │   └── synthetic.py
│       └── models/
│           ├── __init__.py
│           ├── _base.py
│           ├── logistic_regression.py
│           └── linear_hinge.py
├── experiments/
└── tests/
```

## Experiments

```bash
python -m experiments.compare_learning_rates
python -m experiments.compare_losses_and_regularization
python -m experiments.evaluate_roc_auc
python -m experiments.analyze_momentum
python -m experiments.tune_with_cross_validation
python -m experiments.evaluate_synthetic_datasets
```

Текущие single-seed результаты после перехода на независимые local generators:

| Experiment | Selected CV result | Final test |
|---|---:|---:|
| Logistic learning rate | lr=`1.0`, `0.8913 ± 0.0372` | `0.8667` |
| Logistic vs linear hinge | hinge, `0.9170 ± 0.0196` | `0.8800` |
| Logistic momentum | momentum=`0.99`, `0.8912 ± 0.0365` | `0.8600` |
| Logistic lr + batch | lr=`1.0`, batch=`32`, `0.8913 ± 0.0372` | `0.8667` |

Для заранее заданной logistic configuration: accuracy `0.8600`, ROC-AUC
`0.9113`. На собственных synthetic datasets:

| Dataset | Outer-train accuracy | Final test | Majority baseline |
|---|---:|---:|---:|
| Gaussian | `0.9914` | `0.9933` | `0.5000` |
| XOR | `0.4829` | `0.4133` | `0.5067` |
| Circle | `0.8143` | `0.8133` | `0.8133` |

Circle accuracy совпадает с majority baseline. Это демонстрирует ограничение
линейной границы, а не успешное обучение круговой границы.
