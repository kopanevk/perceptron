# Linear Classifiers from Scratch

Учебно-исследовательский проект с явными NumPy-реализациями classical
perceptron, бинарной логистической регрессии, линейного hinge-loss
классификатора и небольшой MLP. Repeated benchmarks сравнивают их со справочными
estimator-классами scikit-learn и показывают, как ручное polynomial feature
mapping и обучаемое hidden representation меняют геометрию модели. sklearn
baselines нужны для sanity check и не заменяют собственные реализации.

## Installation

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
```

PyTorch reference устанавливается отдельно и не нужен для NumPy-first API:

```bash
python -m pip install -e '.[dev,torch]'
```

Проект использует src-layout, основной package называется
`linear_to_neural`. Editable install также устанавливает package
`experiments`, поэтому experiment-команды не зависят от текущей директории.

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

- `decision_function` возвращает `X @ weights + bias`;
- `predict` использует порог `score >= 0`;
- `predict_proba` отсутствует: hinge score не является вероятностью.

### ClassicalPerceptronFromScratch

Публичные labels `{0,1}` отображаются в signed targets `{-1,+1}`. Для каждого
объекта с `signed_target * score <= 0` выполняется online update:

```text
weights += learning_rate * signed_target * features
bias    += learning_rate * signed_target
```

Score `0` классифицируется как `+1`; нулевой margin всё равно вызывает update.
Perceptron не минимизирует BCE или hinge objective, не использует L2, momentum
или mini-batches и не имеет probability interpretation. Early stop происходит
после эпохи без updates. Теорема сходимости применима только к линейно
разделимым данным; достижение `max_epochs` на XOR, Circle, noisy Moons или
перекрывающихся Gaussian samples не является ошибкой программы.

`warm_start=False` сбрасывает параметры, историю и локальный RNG;
`warm_start=True` продолжает weights, RNG и `history_["errors"]`.

### NumPy MLP from scratch

`MLPBinaryClassifierFromScratch` — конкретная binary MLP ровно с одним hidden
layer, без общего layer framework или autograd:

```text
X (m, d)
  -> Z1 = X @ W1 + b1                 (m, h)
  -> A1 = tanh(Z1) или ReLU(Z1)       (m, h)
  -> z2 = A1 @ W2 + b2                (m,)
  -> sigmoid(z2)                      (m,)
```

`W1` имеет shape `(d, h)`, `b1` — `(h,)`, `W2` — `(h, 1)`, `b2` —
`(1,)`. Для default `d=2`, `h=16` это `2*16 + 16 + 16 + 1 = 65`
обучаемых параметров. Tanh-слой получает Xavier uniform initialization,
ReLU-слой — He normal initialization, output weights — Xavier uniform, biases
нулевые. Все случайные операции используют локальный
`np.random.default_rng(random_state)` и не меняют global NumPy RNG.

Модель возвращает logits через `decision_function`, probability matrix
`[P(0), P(1)]` через `predict_proba` и labels по правилу `logit >= 0`. Метод
`hidden_representation` возвращает `A1`. После `fit` доступны параметры,
`classes_`, `n_features_in_`, `hidden_units_`, `activation_`, `history_`,
`n_iter_`, `is_fitted_` и `number_of_parameters_`.

Training objective вычисляется устойчиво непосредственно из logits:

```text
mean(logaddexp(0, z2) - y*z2)
+ 0.5*l2_strength*(sum(W1^2) + sum(W2^2))
```

Biases не регуляризуются. Sigmoid реализована раздельно для положительных и
отрицательных logits, поэтому BCE и probabilities конечны при logits
`-1000` и `+1000`. Обучение использует обычный SGD: full batch при
`batch_size=None` или mini-batches с сохранением последнего неполного batch.
Validation data только записывает loss после эпохи и не влияет на updates,
выбор параметров или число эпох.

### Backpropagation

Для batch размера `m` chain rule реализован вручную:

```text
dz2 = (sigmoid(z2) - y) / m
dW2 = A1.T @ dz2[:, None] + l2_strength*W2
db2 = sum(dz2)
dA1 = dz2[:, None] @ W2.T

dZ1 = dA1*(1 - A1^2)                 # tanh
dZ1 = dA1*indicator(Z1 > 0)          # ReLU

dW1 = X.T @ dZ1 + l2_strength*W1
db1 = sum(dZ1, axis=0)
```

Private forward cache хранит `X`, `Z1`, `A1`, logits и probabilities. Shapes
всех четырёх gradients проверяются явно. Update не содержит momentum или
адаптивной логики: `parameter -= learning_rate * gradient`.

### Gradient verification

Central finite differences с `epsilon=1e-6` проверяют каждый элемент `W1`,
`b1`, `W2`, `b2`. Relative error вычислен как
`|analytical-numerical| / max(1e-12, |analytical|+|numerical|)`.

| Activation / L2 | Parameter | Max absolute error | Max relative error |
|---|---|---:|---:|
| tanh / 0.0 | W1 | 4.66e-11 | 5.00e-10 |
| tanh / 0.0 | b1 | 8.68e-11 | 4.31e-09 |
| tanh / 0.0 | W2 | 3.14e-11 | 7.74e-11 |
| tanh / 0.0 | b2 | 1.16e-11 | 3.00e-11 |
| tanh / 0.2 | W1 | 6.00e-11 | 1.06e-09 |
| tanh / 0.2 | b1 | 5.97e-11 | 1.55e-09 |
| tanh / 0.2 | W2 | 6.01e-11 | 4.28e-10 |
| tanh / 0.2 | b2 | 6.71e-11 | 1.74e-10 |
| ReLU / 0.0 | W1 | 1.05e-10 | 1.62e-08 |
| ReLU / 0.0 | b1 | 6.63e-11 | 5.11e-10 |
| ReLU / 0.0 | W2 | 9.44e-11 | 1.36e-10 |
| ReLU / 0.0 | b2 | 9.36e-11 | 2.16e-10 |
| ReLU / 0.2 | W1 | 9.31e-11 | 7.03e-10 |
| ReLU / 0.2 | b1 | 1.03e-10 | 5.11e-10 |
| ReLU / 0.2 | W2 | 1.79e-10 | 1.76e-10 |
| ReLU / 0.2 | b2 | 1.49e-10 | 3.45e-10 |

Все absolute errors существенно ниже test tolerance `1e-6`. ReLU fixture
выбран вдали от kink `Z1=0`. Отдельный deterministic test проверяет точные
значения одного SGD update; максимальное расхождение равно `0`.

В logistic и hinge моделях bias не регуляризуется. При `warm_start=False` они
заново создают веса, momentum state, историю и локальный generator из
`random_state`; при `warm_start=True` продолжают существующее состояние. Все
три custom-модели изолированы от global NumPy RNG.

### API

```python
from linear_to_neural.models import LogisticRegressionFromScratch

model = LogisticRegressionFromScratch(
    learning_rate=0.1,
    epochs=100,
    batch_size=32,
    l2_strength=0.0,
    momentum=0.0,
    random_state=42,
)
model.fit(train_features, train_targets)
scores = model.decision_function(test_features)
probabilities = model.predict_proba(test_features)
predictions = model.predict(test_features)
```

| Method | Logistic | Linear hinge | Perceptron | Результат |
|---|---:|---:|---:|---|
| `fit(features, targets)` | Да | Да | Да | Обученная модель |
| `decision_function(features)` | Да | Да | Да | `(n_samples,)` continuous scores |
| `predict(features)` | Да | Да | Да | `(n_samples,)`, labels `{0,1}` |
| `predict_proba(features)` | Да | Нет | Нет | `(n_samples, 2)` probabilities |

`validation_data` используется только для записи validation loss; early
stopping отсутствует. Outer test не передаётся как validation.

## Classical perceptron versus the other models

Название исходного репозитория историческое. Sigmoid с binary cross-entropy —
это logistic regression, а margin objective — linear hinge-loss classifier.
Ни одна из них не реализует правило обновления классического перцептрона
Розенблатта. Поэтому `ClassicalPerceptronFromScratch` теперь является отдельным
классом, а не режимом logistic или hinge модели. `sklearn.linear_model.Perceptron`
остаётся reference с собственными stopping и implementation conventions.

## Feature mapping

`PolynomialFeatures2DFromScratch` намеренно поддерживает только вход
`(n_samples, 2)` и degrees 1, 2, 3. Без bias порядок columns фиксирован:

```text
degree 1: [x1, x2]
degree 2: [x1, x2, x1², x1*x2, x2²]
degree 3: [x1, x2, x1², x1*x2, x2²,
           x1³, x1²*x2, x1*x2², x2³]
```

Raw decision boundary

```text
w1*x1 + w2*x2 + b = 0
```

является прямой. После degree-2 mapping модель всё ещё линейна по своим
параметрам, но в исходном пространстве задаёт коническую границу:

```text
w1*x1 + w2*x2 + w3*x1² + w4*x1*x2 + w5*x2² + b = 0
```

Для XOR ключевой interaction — `x1*x2`; для Circle — `x1²` и `x2²`.
Это ручное изменение представления, а не representation learning, и degree 2
не гарантирует решение произвольных noisy datasets.

## Why XOR and Circle fail in raw space

Stage-4 repeated results показывали для raw custom logistic balanced accuracy
`0.5014 ± 0.0679` на XOR и ровно `0.5000` на Circle. Circle accuracy
`0.8053 ± 0.0186` совпадала с majority baseline и объяснялась prevalence
внешнего класса. Прямая не представляет XOR interaction или замкнутую
окружность; polynomial mapping явно добавляет необходимые координаты.

## Reference baselines

Основной benchmark использует шесть заранее объявленных конфигураций:

| Имя в отчёте | Estimator | Назначение и фиксированная конфигурация |
|---|---|---|
| `majority_dummy` | `DummyClassifier` | `strategy="most_frequent"`, обязательная majority baseline |
| `custom_logistic` | `LogisticRegressionFromScratch` | lr `0.1`, 100 epochs, batch 32, без L2/momentum |
| `sklearn_logistic` | `LogisticRegression` | `C=1`, L2, `lbfgs`, `max_iter=1000` |
| `custom_hinge` | `LinearHingeClassifierFromScratch` | lr `0.1`, 100 epochs, batch 32, без L2/momentum |
| `linear_svc` | `LinearSVC` | `C=1`, squared hinge, `max_iter=10000` |
| `sklearn_perceptron` | `Perceptron` | `max_iter=1000`, `tol=1e-3`, shuffle, без penalty |

Для stochastic estimators задан явный `random_state`. Все модели получают
одни и те же outer train/test, один scaler и исходные два признака.

Это сравнение итогового поведения, а не требование побитового совпадения.
Custom и sklearn estimators используют разные optimizer-алгоритмы,
regularization conventions и stopping rules. В частности, custom hinge и
`LinearSVC` не имеют тождественных objectives при данных настройках, поэтому
совпадение коэффициентов не ожидается.

## Repeated evaluation protocol

Основной протокол для каждого из 20 experiment seeds:

```text
experiment seed
    -> independent dataset / split / model seeds via SeedSequence
    -> one generated dataset
    -> one stratified outer train/test split (70% / 30%)
    -> fit one StandardScalerFromScratch on outer train only
    -> transform the shared outer train and outer test
    -> fit every fixed model on the same outer train
    -> evaluate every model once on the same outer test
    -> join model results by dataset and experiment seed
    -> bootstrap the paired metric differences
```

**Hyperparameters are fixed before repeated outer-test evaluation.** Outer test
не участвует ни в preprocessing fit, ни в выборе конфигурации, ни в model fit.
Существующие CV-модули остаются отдельными учебными демонстрациями и не
используются для подбора benchmark-конфигураций.

Для ключевых пар сохраняются candidate-minus-reference differences. 95% CI —
детерминированный percentile bootstrap среднего по 10 000 resamples с локальным
`np.random.default_rng` и seed `20240401`. Это оценка uncertainty повторного
offline benchmark, не причинный эксперимент и не p-value analysis.

## Dataset specification

| Dataset | Generator parameters | Полная class distribution по 20 runs | Split |
|---|---|---|---|
| Well-separated Gaussian blobs | `n=500`, centers `(-2,-2)` и `(2,2)`, identity covariance, noise `0` | всегда `250 / 250` | `350 / 150` |
| XOR | uniform square `[-1,1]²`, `n=500`, noise `0` | class 0: `234..265`; class 1: `235..266` | `350 / 150` |
| Circle | uniform square `[-1,1]²`, radius `0.5`, `n=500`, noise `0` | inner: `78..114`; outer: `386..422` | `350 / 150` |
| Moons | `make_moons`, `n=500`, noise `0.15` | всегда `250 / 250` | `350 / 150` |

Gaussian blobs хорошо разделены, но генератор не гарантирует абсолютной
линейной разделимости. XOR, Circle и Moons нелинейны. Dataset seed и реальные
class counts сохраняются для каждого run. Moons добавлен только в новый
feature-mapping benchmark; старый linear benchmark не изменён.

## Metrics

| Категория | Метрики | Convention и применимость |
|---|---|---|
| Threshold | accuracy, balanced accuracy, precision, recall, F1, confusion matrix | Для всех моделей; zero division возвращает `0`, labels matrix всегда `[0,1]` |
| Ranking | ROC-AUC, PR-AUC | По continuous score; PR-AUC означает average precision, совпадающий с sklearn convention |
| Probability | binary log loss | Только для настоящего `predict_proba`; probabilities стабильно clipped при вычислении loss |

ROC-AUC сохранён как собственная rank-based реализация с average ranks для
ties. Average precision суммирует precision на изменениях recall по группам
равных scores. Неприменимая метрика хранится как `None` внутри Python и как
пустое поле CSV: hinge, `LinearSVC` и `Perceptron` не получают искусственных
probabilities или log loss.

Accuracy может вводить в заблуждение при class imbalance. Balanced accuracy
усредняет recall обоих классов, а ROC-AUC менее зависим от конкретного
threshold. PR-AUC также следует читать относительно prevalence положительного
класса.

## Repeated benchmark results

Команда полного запуска:

```bash
MPLBACKEND=Agg python -m experiments.run_linear_benchmark \
  --seeds 20 \
  --output-dir reports \
  --bootstrap-resamples 10000
```

Ниже фактические outer-test `mean ± population std` для seeds `0..19`.

### Well-separated Gaussian blobs

| Model | Accuracy | Balanced accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Majority dummy | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0.5000 |
| Custom logistic | 0.9977 ± 0.0038 | 0.9977 ± 0.0038 | 0.9977 ± 0.0038 | 1.0000 |
| sklearn logistic | 0.9980 ± 0.0031 | 0.9980 ± 0.0031 | 0.9980 ± 0.0031 | 1.0000 |
| Custom hinge | 0.9977 ± 0.0038 | 0.9977 ± 0.0038 | 0.9977 ± 0.0038 | 1.0000 |
| LinearSVC | 0.9980 ± 0.0031 | 0.9980 ± 0.0031 | 0.9980 ± 0.0031 | 1.0000 |
| sklearn Perceptron | 0.9967 ± 0.0049 | 0.9967 ± 0.0049 | 0.9967 ± 0.0049 | 1.0000 |

### XOR

| Model | Accuracy | Balanced accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Majority dummy | 0.5157 ± 0.0108 | 0.5000 ± 0.0000 | 0.2725 ± 0.3338 | 0.5000 |
| Custom logistic | 0.5103 ± 0.0675 | 0.5014 ± 0.0679 | 0.4083 ± 0.2382 | 0.4969 |
| sklearn logistic | 0.5143 ± 0.0696 | 0.5055 ± 0.0702 | 0.4153 ± 0.2385 | 0.4967 |
| Custom hinge | 0.5883 ± 0.0595 | 0.5772 ± 0.0664 | 0.4731 ± 0.2848 | 0.5022 |
| LinearSVC | 0.5143 ± 0.0702 | 0.5056 ± 0.0708 | 0.4153 ± 0.2389 | 0.4966 |
| sklearn Perceptron | 0.5253 ± 0.0755 | 0.5261 ± 0.0768 | 0.4779 ± 0.1130 | 0.5052 |

Custom hinge имеет более высокую threshold accuracy в этих runs, но его
ROC-AUC `0.5022` остаётся около случайного ranking, результаты заметно меняются
между seeds, а линейная граница не представляет XOR-геометрию. Это не
доказательство решения XOR.

### Circle

| Model | Accuracy | Balanced accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Majority dummy | 0.8053 ± 0.0186 | 0.5000 ± 0.0000 | 0.8921 ± 0.0114 | 0.5000 |
| Custom logistic | 0.8053 ± 0.0186 | 0.5000 ± 0.0000 | 0.8921 ± 0.0114 | 0.5094 |
| sklearn logistic | 0.8053 ± 0.0186 | 0.5000 ± 0.0000 | 0.8921 ± 0.0114 | 0.5090 |
| Custom hinge | 0.8053 ± 0.0186 | 0.5000 ± 0.0000 | 0.8921 ± 0.0114 | 0.4996 |
| LinearSVC | 0.8053 ± 0.0186 | 0.5000 ± 0.0000 | 0.8921 ± 0.0114 | 0.5090 |
| sklearn Perceptron | 0.6793 ± 0.1304 | 0.4419 ± 0.0640 | 0.7962 ± 0.1039 | 0.4907 |

Majority, custom logistic, sklearn logistic, custom hinge и LinearSVC имеют
одинаковую accuracy, но balanced accuracy ровно `0.5`. Высокие accuracy и F1
объясняются преобладанием внешнего класса, а не восстановлением окружности.
Raw linear models не дают свидетельства решения Circle geometry.

### Selected paired differences

Difference всегда вычисляется как `candidate - reference` на одинаковом seed.

| Dataset | Candidate − reference | Metric | Mean difference | 95% bootstrap CI |
|---|---|---|---:|---:|
| Gaussian | custom logistic − sklearn logistic | accuracy | -0.0003 | [-0.0010, 0.0000] |
| Gaussian | custom hinge − LinearSVC | accuracy | -0.0003 | [-0.0013, 0.0007] |
| Gaussian | custom logistic − majority | accuracy | 0.4977 | [0.4960, 0.4993] |
| XOR | custom logistic − sklearn logistic | balanced accuracy | -0.0041 | [-0.0073, -0.0014] |
| XOR | custom hinge − LinearSVC | balanced accuracy | 0.0716 | [0.0400, 0.1032] |
| XOR | custom logistic − majority | balanced accuracy | 0.0014 | [-0.0292, 0.0296] |
| Circle | custom logistic − majority | balanced accuracy | 0.0000 | [0.0000, 0.0000] |
| Circle | custom hinge − majority | balanced accuracy | 0.0000 | [0.0000, 0.0000] |

Интервалы описывают неопределённость именно этого протокола и набора seeds;
таблица не используется для утверждений о причинности или универсальном
превосходстве.

## Repeated feature-mapping experiment

Новый experiment использует Gaussian blobs, XOR, Circle и Moons, заранее
объявленные degrees 1/2/3 и шесть моделей: majority, custom perceptron,
custom logistic, custom hinge, sklearn logistic и sklearn Perceptron.

```bash
MPLBACKEND=Agg python -m experiments.compare_feature_mappings \
  --seeds 20 \
  --degrees 1 2 3 \
  --output-dir reports/feature_mapping \
  --bootstrap-resamples 10000
```

На каждом dataset/seed один outer split используется всеми degrees и models.
Для каждого degree mapper fit вызывается только на outer train, затем scaler
fit вызывается только на transformed outer train. Degree не выбирается по
test. Paired comparisons соединяются по dataset, experiment seed и model;
bootstrap seed равен `20240501`.

### Custom logistic results

Outer-test `mean ± population std`:

| Dataset | Degree | Balanced accuracy | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|
| Gaussian | raw | 0.9977 ± 0.0038 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| Gaussian | 2 | 0.9970 ± 0.0045 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| Gaussian | 3 | 0.9973 ± 0.0039 | 1.0000 ± 0.0001 | 1.0000 ± 0.0001 |
| XOR | raw | 0.5014 ± 0.0679 | 0.4969 ± 0.0455 | 0.4961 ± 0.0591 |
| XOR | 2 | 0.9742 ± 0.0165 | 0.9989 ± 0.0015 | 0.9989 ± 0.0015 |
| XOR | 3 | 0.9744 ± 0.0160 | 0.9988 ± 0.0016 | 0.9988 ± 0.0016 |
| Circle | raw | 0.5000 ± 0.0000 | 0.5094 ± 0.0311 | 0.8679 ± 0.0160 |
| Circle | 2 | 0.9846 ± 0.0114 | 0.9994 ± 0.0008 | 0.9999 ± 0.0002 |
| Circle | 3 | 0.9836 ± 0.0119 | 0.9993 ± 0.0008 | 0.9998 ± 0.0002 |
| Moons | raw | 0.8787 ± 0.0185 | 0.9574 ± 0.0133 | 0.9594 ± 0.0135 |
| Moons | 2 | 0.8757 ± 0.0227 | 0.9571 ± 0.0137 | 0.9583 ± 0.0140 |
| Moons | 3 | 0.9240 ± 0.0262 | 0.9804 ± 0.0117 | 0.9810 ± 0.0119 |

Degree 2 даёт крупное улучшение на XOR и Circle, но практически не меняет уже
сильный Gaussian result и не улучшает Moons. Для Moons улучшение появляется на
degree 3. Polynomial features не являются универсально лучшим representation.

### Classical perceptron results

| Dataset | Degree | Balanced accuracy | ROC-AUC | PR-AUC | Zero-update convergence |
|---|---:|---:|---:|---:|---:|
| Gaussian | raw | 0.9973 ± 0.0044 | 1.0000 ± 0.0001 | 1.0000 ± 0.0001 | 17/20 |
| Gaussian | 2 | 0.9967 ± 0.0045 | 1.0000 ± 0.0001 | 1.0000 ± 0.0001 | 18/20 |
| Gaussian | 3 | 0.9967 ± 0.0039 | 1.0000 ± 0.0001 | 1.0000 ± 0.0001 | 18/20 |
| XOR | raw | 0.5216 ± 0.0724 | 0.4952 ± 0.0454 | 0.5399 ± 0.0917 | 0/20 |
| XOR | 2 | 0.9821 ± 0.0159 | 0.9995 ± 0.0007 | 0.9996 ± 0.0007 | 10/20 |
| XOR | 3 | 0.9793 ± 0.0126 | 0.9991 ± 0.0011 | 0.9991 ± 0.0010 | 10/20 |
| Circle | raw | 0.4621 ± 0.0602 | 0.5044 ± 0.0298 | 0.8663 ± 0.0175 | 0/20 |
| Circle | 2 | 0.9881 ± 0.0141 | 0.9996 ± 0.0007 | 0.9999 ± 0.0002 | 18/20 |
| Circle | 3 | 0.9875 ± 0.0133 | 0.9996 ± 0.0008 | 0.9999 ± 0.0002 | 17/20 |
| Moons | raw | 0.8180 ± 0.0808 | 0.9210 ± 0.0755 | 0.9240 ± 0.0790 | 0/20 |
| Moons | 2 | 0.8187 ± 0.0475 | 0.9153 ± 0.0489 | 0.9211 ± 0.0425 | 0/20 |
| Moons | 3 | 0.9733 ± 0.0210 | 0.9983 ± 0.0027 | 0.9983 ± 0.0029 | 3/20 |

`converged_` здесь означает эпоху без perceptron updates до `max_epochs=100`.
sklearn `n_iter_` использует другую tolerance-based stopping convention и не
выдаётся за тот же convergence criterion.

### Selected paired mapping improvements

Все differences — `candidate degree − reference degree` на одинаковых split.

| Dataset/model | Comparison | Balanced-accuracy mean difference | 95% bootstrap CI |
|---|---|---:|---:|
| Gaussian/custom logistic | degree 2 − raw | -0.0007 | [-0.0017, 0.0000] |
| XOR/custom logistic | degree 2 − raw | 0.4727 | [0.4416, 0.5060] |
| XOR/custom perceptron | degree 2 − raw | 0.4605 | [0.4281, 0.4919] |
| Circle/custom logistic | degree 2 − raw | 0.4846 | [0.4795, 0.4894] |
| Circle/custom perceptron | degree 2 − raw | 0.5260 | [0.5014, 0.5539] |
| Moons/custom logistic | degree 2 − raw | -0.0030 | [-0.0067, 0.0017] |
| Moons/custom logistic | degree 3 − raw | 0.0453 | [0.0377, 0.0533] |
| Moons/custom perceptron | degree 3 − degree 2 | 0.1547 | [0.1337, 0.1767] |

Эти offline synthetic comparisons не являются A/B-тестом и не доказывают
универсального превосходства конкретного degree или estimator.

## Manual features vs learned representations

Manual feature engineering кодирует prior knowledge явно: `x1*x2` помогает
XOR, `x1²` и `x2²` задают подходящие координаты для Circle, а cubic terms дают
более гибкую границу для Moons. После mapping обычная logistic regression
остаётся линейной по параметрам и её признаки легко перечислить.

MLP в основном сравнении получает только одинаково scaled raw `[x1, x2]` и
учит nonlinear hidden representation вместе с output layer. Это снимает
необходимость заранее указывать полезный polynomial term, но добавляет
non-convex optimization, зависимость от initialization и больше параметров.
Поэтому более сложная MLP не обязана быть точнее, стабильнее или дешевле
geometry-informed baseline.

## Repeated representation-learning experiment

Фиксированная до просмотра outer test MLP configuration одинакова для всех
datasets: 16 tanh units, learning rate `0.05`, 2000 epochs, batch size `32`,
L2 `1e-4`, shuffle включён. Development seeds не использовались. На каждом из
20 seeds все шесть моделей получают один dataset и один stratified 70/30
outer split. Raw logistic и raw MLP получают одни и те же массивы после одного
train-fitted raw scaler. Degree-2/3 pipelines имеют отдельные train-fitted
mapper и scaler. Geometry-informed degrees зафиксированы заранее как
Gaussian `1`, XOR `2`, Circle `2`, Moons `3`; outer test не передаётся в fit и
не используется для выбора configuration.

```bash
MPLBACKEND=Agg python -m experiments.compare_manual_and_learned_representations \
  --seeds 20 \
  --output-dir reports/representation_learning \
  --bootstrap-resamples 10000 \
  --hidden-units 16 \
  --max-epochs 2000 \
  --batch-size 32 \
  --activation tanh
```

Фактические outer-test результаты seeds `0..19`, `mean ± population std`:

| Dataset | Model | Balanced accuracy | ROC-AUC | PR-AUC | Log loss |
|---|---|---:|---:|---:|---:|
| Gaussian | Majority | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 18.0218 ± 0.0000 |
| Gaussian | Raw logistic | 0.9977 ± 0.0038 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0213 ± 0.0058 |
| Gaussian | Degree-2 logistic | 0.9970 ± 0.0045 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0216 ± 0.0060 |
| Gaussian | Degree-3 logistic | 0.9973 ± 0.0039 | 1.0000 ± 0.0001 | 1.0000 ± 0.0001 | 0.0228 ± 0.0061 |
| Gaussian | Geometry-informed logistic | 0.9977 ± 0.0038 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0213 ± 0.0058 |
| Gaussian | Raw NumPy MLP | 0.9977 ± 0.0044 | 1.0000 ± 0.0001 | 1.0000 ± 0.0001 | 0.0065 ± 0.0094 |
| XOR | Majority | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.4977 ± 0.0189 | 17.4571 ± 0.3895 |
| XOR | Raw logistic | 0.5014 ± 0.0679 | 0.4969 ± 0.0455 | 0.4961 ± 0.0591 | 0.6962 ± 0.0067 |
| XOR | Degree-2 logistic | 0.9742 ± 0.0165 | 0.9989 ± 0.0015 | 0.9989 ± 0.0015 | 0.1651 ± 0.0155 |
| XOR | Degree-3 logistic | 0.9744 ± 0.0160 | 0.9988 ± 0.0016 | 0.9988 ± 0.0016 | 0.1659 ± 0.0162 |
| XOR | Geometry-informed logistic | 0.9742 ± 0.0165 | 0.9989 ± 0.0015 | 0.9989 ± 0.0015 | 0.1651 ± 0.0155 |
| XOR | Raw NumPy MLP | 0.9760 ± 0.0146 | 0.9980 ± 0.0021 | 0.9980 ± 0.0021 | 0.0657 ± 0.0201 |
| Circle | Majority | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.8053 ± 0.0186 | 7.0165 ± 0.6694 |
| Circle | Raw logistic | 0.5000 ± 0.0000 | 0.5094 ± 0.0311 | 0.8679 ± 0.0160 | 0.4924 ± 0.0265 |
| Circle | Degree-2 logistic | 0.9846 ± 0.0114 | 0.9994 ± 0.0008 | 0.9999 ± 0.0002 | 0.1309 ± 0.0114 |
| Circle | Degree-3 logistic | 0.9836 ± 0.0119 | 0.9993 ± 0.0008 | 0.9998 ± 0.0002 | 0.1310 ± 0.0113 |
| Circle | Geometry-informed logistic | 0.9846 ± 0.0114 | 0.9994 ± 0.0008 | 0.9999 ± 0.0002 | 0.1309 ± 0.0114 |
| Circle | Raw NumPy MLP | 0.9695 ± 0.0292 | 0.9973 ± 0.0034 | 0.9994 ± 0.0007 | 0.0583 ± 0.0234 |
| Moons | Majority | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 18.0218 ± 0.0000 |
| Moons | Raw logistic | 0.8787 ± 0.0185 | 0.9574 ± 0.0133 | 0.9594 ± 0.0135 | 0.2696 ± 0.0400 |
| Moons | Degree-2 logistic | 0.8757 ± 0.0227 | 0.9571 ± 0.0137 | 0.9583 ± 0.0140 | 0.2718 ± 0.0419 |
| Moons | Degree-3 logistic | 0.9240 ± 0.0262 | 0.9804 ± 0.0117 | 0.9810 ± 0.0119 | 0.1925 ± 0.0387 |
| Moons | Geometry-informed logistic | 0.9240 ± 0.0262 | 0.9804 ± 0.0117 | 0.9810 ± 0.0119 | 0.1925 ± 0.0387 |
| Moons | Raw NumPy MLP | 0.9880 ± 0.0083 | 0.9977 ± 0.0045 | 0.9970 ± 0.0076 | 0.0494 ± 0.0318 |

Paired balanced-accuracy differences ниже означают `MLP - reference`; CI —
percentile bootstrap среднего по 10 000 paired resamples с seed `20240601`:

| Dataset | Reference | Mean difference | 95% bootstrap CI |
|---|---|---:|---:|
| Gaussian | Raw logistic | -0.0000 | [-0.0013, 0.0013] |
| Gaussian | Degree 2 | 0.0007 | [-0.0010, 0.0027] |
| Gaussian | Degree 3 | 0.0003 | [-0.0010, 0.0017] |
| Gaussian | Geometry-informed | -0.0000 | [-0.0013, 0.0013] |
| XOR | Raw logistic | 0.4745 | [0.4443, 0.5067] |
| XOR | Degree 2 | 0.0018 | [-0.0048, 0.0084] |
| XOR | Degree 3 | 0.0015 | [-0.0055, 0.0087] |
| XOR | Geometry-informed | 0.0018 | [-0.0050, 0.0086] |
| Circle | Raw logistic | 0.4695 | [0.4562, 0.4814] |
| Circle | Degree 2 | -0.0152 | [-0.0276, -0.0038] |
| Circle | Degree 3 | -0.0142 | [-0.0271, -0.0030] |
| Circle | Geometry-informed | -0.0152 | [-0.0280, -0.0038] |
| Moons | Raw logistic | 0.1093 | [0.1010, 0.1173] |
| Moons | Degree 2 | 0.1123 | [0.1027, 0.1217] |
| Moons | Degree 3 | 0.0640 | [0.0547, 0.0737] |
| Moons | Geometry-informed | 0.0640 | [0.0547, 0.0737] |

Gaussian уже решается raw logistic, и MLP не улучшает balanced accuracy. На
XOR hidden representation даёт почти то же threshold quality, что ручной
degree 2, без передачи polynomial features. На Circle MLP учит замкнутую
нелинейную boundary и резко превосходит raw logistic, но degree 2 в среднем
лучше на `0.0152` balanced accuracy. На noisy Moons MLP превосходит fixed
degree 3 на `0.0640`; это результат данного synthetic protocol, не общее
доказательство превосходства neural representation.

Для illustrative seed `0` сохранены отдельные training curves. Final full-train
loss MLP в среднем равен `0.004949` (Gaussian), `0.057323` (XOR), `0.047586`
(Circle), `0.039004` (Moons). Balanced accuracy по MLP runs лежит соответственно
в диапазонах `0.9867..1.0000`, `0.9463..1.0000`, `0.8984..1.0000` и
`0.9733..1.0000`: failed/chance runs нет, но Circle заметно менее стабилен.
Четыре XOR activation maps показывают обученные нелинейные разбиения raw
пространства, которые комбинирует output layer; они не доказывают, что
конкретный hidden unit буквально равен `x1*x2`.

## PyTorch reference implementation

PyTorch reference добавлен после ручной NumPy MLP как независимая проверка
математики, а не как замена. NumPy версия явно показывает forward, stable BCE,
backpropagation и SGD update. `TorchMLPNetwork` показывает ту же архитектуру
через `nn.Module` и autograd, а `TorchMLPBinaryClassifier` добавляет небольшой
sklearn-like wrapper с теми же input/output, history, reset и warm-start
conventions.

PyTorch доступен через optional extra `torch`; верхний
`import linear_to_neural` не импортирует `torch` и продолжает работать для
NumPy-only users. Reference использует только CPU и `torch.float64`, не меняя
global default dtype:

```text
Z1     = input_hidden(X)
A1     = tanh(Z1) или relu(Z1)
logits = hidden_output(A1).squeeze(-1)
```

Sigmoid отсутствует внутри `forward`. Objective использует
`binary_cross_entropy_with_logits(..., reduction="mean")` плюс явный
weights-only penalty:

```text
0.5*l2_strength*(sum(input_hidden.weight²)
                 + sum(hidden_output.weight²))
```

Biases не регуляризуются; `optimizer.weight_decay=0`. Обновления выполняет
обычный `torch.optim.SGD` без momentum, dampening или Nesterov.

### Parameter mapping

`nn.Linear` хранит weight в транспонированной относительно NumPy convention
ориентации:

| NumPy parameter | NumPy shape | PyTorch parameter | Torch shape | Mapping |
|---|---|---|---|---|
| `W1` | `(n_features, hidden_units)` | `input_hidden.weight` | `(hidden_units, n_features)` | `W1.T` |
| `b1` | `(hidden_units,)` | `input_hidden.bias` | `(hidden_units,)` | direct |
| `W2` | `(hidden_units, 1)` | `hidden_output.weight` | `(1, hidden_units)` | `W2.T` |
| `b2` | `(1,)` | `hidden_output.bias` | `(1,)` | direct |

Transfer выполняется под `torch.no_grad()`, проверяет shapes и finite values,
сохраняет float64 и создаёт независимые copies. Round trip
NumPy → PyTorch → NumPy сохраняет все четыре arrays.

### What parity means

Exact parity означает совпадение при одинаковых parameters, CPU float64 data,
targets, BCE/L2 convention и learning rate. Она не означает одинаковый runtime,
GPU/MPS behaviour или stochastic trajectory при разных batch permutations и
не устанавливает превосходство framework.

В fixed-batch tests фактические worst maximum absolute differences:

| Проверка | Cases/components | Worst max absolute difference | Tolerance |
|---|---:|---:|---:|
| Forward/hidden/probabilities/predictions | 10 | 0.00 | 1e-12 |
| Objective, включая extreme logits | 5 | 2.22e-16 | 1e-12 |
| Gradients W1/b1/W2/b2 | 16 | 6.94e-18 | 1e-10 |
| One-step и ten-step update | 22 | 1.11e-16 | 1e-14 / 1e-13 |

Gradient comparison покрывает tanh/ReLU, L2 `0`/`0.2` и каждый элемент всех
четырёх parameters. После десяти deterministic full-batch steps также
сравниваются parameters, logits и objective.

## Repeated NumPy vs PyTorch experiment

На каждом из 20 seeds используются один dataset, один stratified 70/30 split и
один train-fitted raw scaler. NumPy и Torch MLP получают одинаковые scaled raw
arrays и одну исходную NumPy parameter state, скопированную в Torch до fit.
Geometry-informed degrees фиксированы как Gaussian `1`, XOR `2`, Circle `2`,
Moons `3`; mapper и его отдельный scaler fit только на outer train.

Repeated fits используют framework-local deterministic batch RNG. Поэтому их
stochastic trajectories могут немного отличаться; exact trajectory parity
доказывается отдельно на fixed full batch. Outer test не участвует в fit,
initialization или configuration selection.

Фактические outer-test `mean ± population std`:

| Dataset | Model | Balanced accuracy | ROC-AUC | PR-AUC | Log loss |
|---|---|---:|---:|---:|---:|
| Gaussian | Majority | .5000±.0000 | .5000±.0000 | .5000±.0000 | 18.0218±.0000 |
| Gaussian | Raw logistic | .9977±.0038 | 1.0000±.0000 | 1.0000±.0000 | .0213±.0058 |
| Gaussian | Geometry-informed | .9977±.0038 | 1.0000±.0000 | 1.0000±.0000 | .0213±.0058 |
| Gaussian | NumPy MLP | .9977±.0044 | 1.0000±.0001 | 1.0000±.0001 | .0065±.0094 |
| Gaussian | PyTorch MLP | .9977±.0044 | 1.0000±.0001 | 1.0000±.0001 | .0065±.0094 |
| XOR | Majority | .5000±.0000 | .5000±.0000 | .4977±.0189 | 17.4571±.3895 |
| XOR | Raw logistic | .5014±.0679 | .4969±.0455 | .4961±.0591 | .6962±.0067 |
| XOR | Geometry-informed | .9742±.0165 | .9989±.0015 | .9989±.0015 | .1651±.0155 |
| XOR | NumPy MLP | .9760±.0146 | .9980±.0021 | .9980±.0021 | .0657±.0201 |
| XOR | PyTorch MLP | .9760±.0151 | .9980±.0021 | .9981±.0021 | .0657±.0201 |
| Circle | Majority | .5000±.0000 | .5000±.0000 | .8053±.0186 | 7.0165±.6694 |
| Circle | Raw logistic | .5000±.0000 | .5094±.0311 | .8679±.0160 | .4924±.0265 |
| Circle | Geometry-informed | .9846±.0114 | .9994±.0008 | .9999±.0002 | .1309±.0114 |
| Circle | NumPy MLP | .9695±.0292 | .9973±.0034 | .9994±.0007 | .0583±.0234 |
| Circle | PyTorch MLP | .9684±.0286 | .9973±.0035 | .9994±.0007 | .0584±.0236 |
| Moons | Majority | .5000±.0000 | .5000±.0000 | .5000±.0000 | 18.0218±.0000 |
| Moons | Raw logistic | .8787±.0185 | .9574±.0133 | .9594±.0135 | .2696±.0400 |
| Moons | Geometry-informed | .9240±.0262 | .9804±.0117 | .9810±.0119 | .1925±.0387 |
| Moons | NumPy MLP | .9880±.0083 | .9977±.0045 | .9970±.0076 | .0494±.0318 |
| Moons | PyTorch MLP | .9880±.0083 | .9977±.0045 | .9970±.0077 | .0495±.0317 |

Paired differences ниже равны `PyTorch MLP - NumPy MLP`. Для balanced
accuracy, ROC-AUC и PR-AUC больше лучше; для log loss меньше лучше.

| Dataset | Metric | Mean difference | 95% bootstrap CI |
|---|---|---:|---:|
| Gaussian | Balanced accuracy | 0.000000 | [0.000000,0.000000] |
| Gaussian | ROC-AUC | 0.000000 | [0.000000,0.000000] |
| Gaussian | PR-AUC | 0.000000 | [0.000000,0.000000] |
| Gaussian | Log loss | +.000002 | [-.000001,+.000006] |
| XOR | Balanced accuracy | +.000009 | [-.001014,+.001042] |
| XOR | ROC-AUC | +.000027 | [-.000027,+.000089] |
| XOR | PR-AUC | +.000027 | [-.000026,+.000089] |
| XOR | Log loss | +.000027 | [-.000030,+.000084] |
| Circle | Balanced accuracy | -.001107 | [-.003106,0.000000] |
| Circle | ROC-AUC | -.000033 | [-.000082,0.000000] |
| Circle | PR-AUC | -.000006 | [-.000016,0.000000] |
| Circle | Log loss | +.000073 | [-.000021,+.000203] |
| Moons | Balanced accuracy | 0.000000 | [0.000000,0.000000] |
| Moons | ROC-AUC | -.000018 | [-.000044,0.000000] |
| Moons | PR-AUC | -.000021 | [-.000057,0.000000] |
| Moons | Log loss | +.000091 | [-.000029,+.000210] |

Эти небольшие differences согласуются с разными mini-batch orders и не
доказывают преимущество одного framework. Runtime также не является предметом
сравнения: datasets малы, а Python/NumPy/PyTorch имеют разные overhead.

## Saved artifacts

```text
reports/
├── tables/
│   ├── per_run_metrics.csv
│   ├── metric_summary.csv
│   ├── paired_comparisons.csv
│   └── benchmark_metadata.json
├── figures/
    ├── accuracy_by_model.png
    ├── balanced_accuracy_by_model.png
    ├── roc_auc_by_model.png
    └── pr_auc_by_model.png
└── feature_mapping/
    ├── tables/
    │   ├── per_run_metrics.csv
    │   ├── metric_summary.csv
    │   ├── paired_comparisons.csv
    │   └── experiment_metadata.json
    └── figures/
        ├── decision_boundaries_raw.png
        ├── decision_boundaries_degree_2.png
        ├── decision_boundaries_degree_3.png
        ├── balanced_accuracy_by_degree.png
        └── paired_improvement_degree_2_vs_raw.png
└── representation_learning/
    ├── tables/
    │   ├── per_run_metrics.csv
    │   ├── metric_summary.csv
    │   ├── paired_comparisons.csv
    │   └── experiment_metadata.json
    └── figures/
        ├── balanced_accuracy_by_model.png
        ├── roc_auc_by_model.png
        ├── pr_auc_by_model.png
        ├── paired_mlp_vs_raw_logistic.png
        ├── training_loss_{gaussian,xor,circle,moons}.png
        ├── decision_boundary_{raw_logistic,manual_logistic,numpy_mlp}_{xor,circle,moons}.png
        └── hidden_unit_{00,01,02,03}_xor.png
└── pytorch_parity/
    ├── tables/
    │   ├── exact_forward_parity.csv
    │   ├── exact_loss_parity.csv
    │   ├── exact_gradient_parity.csv
    │   ├── exact_update_parity.csv
    │   ├── per_run_metrics.csv
    │   ├── metric_summary.csv
    │   ├── paired_comparisons.csv
    │   └── experiment_metadata.json
    └── figures/
        ├── {balanced_accuracy,roc_auc,pr_auc,log_loss}_numpy_vs_torch.png
        ├── paired_balanced_accuracy_torch_minus_numpy.png
        ├── training_loss_{numpy,torch}_xor.png
        └── decision_boundary_{numpy,torch}_{xor,circle,moons}.png
```

`per_run_metrics.csv` хранит identifiers, component seeds, JSON-параметры,
outer indices, class counts, все метрики, fixed-order confusion matrix,
durations и learned parameter count. `metric_summary.csv` содержит count, mean,
population std, median, min и max. `paired_comparisons.csv` содержит полные
paired differences и bootstrap CI. Metadata фиксирует commit, UTC timestamp,
версии, seeds, dataset/model configurations и bootstrap settings.

Fit/predict durations измеряются через `time.perf_counter` и предназначены
только для ориентировочной диагностики: датасеты малы, а сравниваемые Python,
NumPy и sklearn реализации имеют разные overhead и алгоритмы.

Feature-mapping per-run schema дополнительно содержит degree, mapping name,
feature names, `n_iter` и optional classical convergence. Metadata фиксирует
точный feature ordering для каждого degree.

Representation-learning artifacts содержат 480 per-run rows, 192 metric
summaries, 96 paired comparisons и 21 отдельную figure; общий размер полного
набора равен 2 995 793 bytes. Проверка подтвердила уникальность ключей
`dataset/seed/model`, общий paired split для шести models, отсутствие `NaN`,
непустой log loss, raw degree 1 для MLP и фиксированные geometry degrees.

PyTorch-parity artifacts содержат 400 per-run rows, 160 summaries, 64 paired
comparisons, 53 component-level exact checks и 13 figures. Все exact checks
имеют `passed=true`; общий размер 21 файла равен 2 588 932 bytes. Metadata
фиксирует Torch version, CPU/float64 device contract, shared initialization,
parameter mapping, objective, optimizer и framework-local batch protocol.

## Real dataset: Breast Cancer Wisconsin

Этап 8 использует встроенный `sklearn.datasets.load_breast_cancer`: 569
объектов и 30 числовых признаков. Датасет поставляется вместе со
scikit-learn, поэтому эксперимент не выполняет сетевую загрузку и не хранит
копию исходных данных в repository. После проверки формы, типов и finite
values сохранены все строки, признаки, выбросы и коррелированные признаки;
пропусков, бесконечных значений и точных дубликатов строк не найдено.

This project is educational and is not intended for clinical diagnosis,
treatment decisions, or medical deployment.

### Why target orientation matters

Исходный sklearn target кодирует `0 = malignant`, `1 = benign`. В проекте он
явно преобразуется в `0 = benign`, `1 = malignant`; после преобразования
получается 357 negative и 212 positive объектов. Поэтому positive-class
probability — это `P(malignant)`, а precision, recall, F1 и F2 относятся к
malignant. Это учебное сравнение алгоритмов на публичном диагностическом
датасете, а не оценка пациента или clinical decision support.

### Nested threshold selection

Финальная оценка использует 5-fold `RepeatedStratifiedKFold` с тремя repeats
(15 outer folds). Внутри каждого outer train общий 3-fold `StratifiedKFold`
создаёт OOF probabilities: scaler и model fit выполняются только на inner
train. По этим OOF predictions отдельно для каждой модели выбираются пороги,
максимизирующие F1 и F2. Затем scaler и model заново обучаются на полном outer
train, а закрытый outer test используется один раз для оценки. Он никогда не
участвует в выборе порога, гиперпараметров, architecture или seed.

Candidates состоят из midpoints соседних уникальных probabilities и двух
boundary values для all-positive/all-negative predictions. Tie-breaking:
максимум objective, затем больший recall, ближайший к 0.5 порог и, наконец,
меньший порог. Все model hyperparameters фиксированы до просмотра outer
results.

### Default threshold vs selected threshold

Средние outer-fold результаты полного запуска:

| Model | F1 @ 0.5 | F1 @ inner-F1 | Recall @ 0.5 | Recall @ inner-F2 | F2 @ 0.5 | F2 @ inner-F2 |
|---|---:|---:|---:|---:|---:|---:|
| prior dummy | .0000 | .5429 | .0000 | 1.0000 | .0000 | .7480 |
| custom logistic | .9702 | .9683 | .9670 | .9685 | .9682 | .9644 |
| sklearn logistic | .9747 | .9717 | .9685 | .9733 | .9710 | .9697 |
| NumPy MLP | .9639 | .9665 | .9607 | .9686 | .9619 | .9619 |
| PyTorch MLP | .9655 | .9656 | .9639 | .9701 | .9644 | .9632 |

Средние inner-F1 thresholds равны .5310, .4922, .6621 и .6748 для custom
logistic, sklearn logistic, NumPy MLP и PyTorch MLP; inner-F2 thresholds —
.3640, .3577, .2227 и .2064. F2 сильнее взвешивает recall, поэтому его пороги
в этом запуске ниже, но итоговый trade-off также меняет precision,
specificity, confusion matrix и predicted-positive share. Inner-selected
порог может ухудшить отдельный outer fold или среднее. Без реальной информации
о стоимости ошибок ни F1-, ни F2-оптимизирующий OOF threshold нельзя считать
медицински оптимальным.

### Probability quality

Средние и population standard deviations по 15 outer folds:

| Model | ROC-AUC | PR-AUC | Log loss | Brier score |
|---|---:|---:|---:|---:|
| prior dummy | .5000±.0000 | .3726±.0039 | .6603±.0021 | .2338±.0010 |
| custom logistic | .9945±.0048 | .9931±.0055 | .0794±.0342 | .0205±.0091 |
| sklearn logistic | .9949±.0047 | .9937±.0052 | .0740±.0276 | .0192±.0079 |
| NumPy MLP | .9950±.0046 | .9938±.0054 | .1039±.0725 | .0214±.0123 |
| PyTorch MLP | .9952±.0045 | .9939±.0053 | .1037±.0730 | .0215±.0123 |

ROC-AUC и PR-AUC оценивают ranking и не изменяются от простого выбора
classification threshold. Log loss и Brier оценивают probability quality, но
не являются чистыми calibration-only метриками. Reliability diagram строится
без fitting calibrator, с 10 quantile bins. Pooled curves и distributions —
описательные: один объект встречается один раз в outer test каждого repeat,
поэтому pooled points не независимы; основные summaries считаются по folds.

### Linear vs neural models on real features

Сравниваются ровно prior dummy, custom logistic, sklearn logistic, NumPy MLP и
PyTorch MLP. У MLP средний ROC-AUC немного выше custom logistic (`+.00056` для
NumPy и `+.00072` для Torch), но percentile 95% paired bootstrap CI включает
ноль (`[-.00057, .00194]` и `[-.00043, .00208]`). При этом MLP хуже по log
loss: разность `MLP - custom logistic` равна `+.02453 [.00176, .04720]` для
NumPy и `+.02435 [.00117, .04780]` для Torch; для loss меньше означает лучше.
На threshold 0.5 NumPy MLP имеет F1 difference `-.00630 [-.01291, -.00002]`,
а Torch `-.00463 [-.01132, .00131]` относительно custom logistic. Поэтому этот
единственный небольшой benchmark не подтверждает общее преимущество neural
model над logistic regression.

NumPy и Torch MLP начинают каждый inner/outer fit с одинаковых `W1`, `b1`,
`W2`, `b2` и получают одинаковые scaled arrays. Они используют локальные
детерминированные batch RNG, но framework-local permutations могут различаться.
Этап 7 доказывает exact forward/loss/gradient/SGD parity для контролируемых
шагов; этап 8 показывает близкое сравнительное поведение, а не exact trajectory
parity или runtime benchmark.

### Coefficient stability

Для двух logistic models сохраняются standardized coefficients каждого outer
fold. Среди наибольших mean absolute coefficients custom logistic находятся
`radius error`, `worst texture`, `area error`, `worst radius` и `worst area`;
их знаки были положительными во всех 15 folds. Это только устойчивость linear
association в данном pipeline. Признаки сильно коррелированы, поэтому знак и
magnitude могут меняться между folds и спецификациями; коэффициент не
доказывает причинное или медицинское влияние.

Полные результаты находятся в `reports/real_breast_cancer`: 12 tables (в том
числе 8,535 outer predictions, 75 probability rows, 225 threshold rows, 132
paired comparisons и 900 fold coefficients) и 23 отдельные figures. Для
воспроизведения:

```bash
MPLBACKEND=Agg python -m experiments.evaluate_real_breast_cancer \
  --outer-splits 5 --outer-repeats 3 --inner-splits 3 \
  --output-dir reports/real_breast_cancer \
  --bootstrap-resamples 10000 --hidden-units 16 \
  --max-epochs 1000 --batch-size 32 --activation tanh
```

## CLI

```text
python -m experiments.run_linear_benchmark
    --seeds 20
    --output-dir reports
    --bootstrap-resamples 10000
    [--no-plots]
    [--show]
```

Feature-mapping CLI:

```text
python -m experiments.compare_feature_mappings
    --seeds 20
    --degrees 1 2 3
    --output-dir reports/feature_mapping
    --bootstrap-resamples 10000
    [--no-plots]
    [--show]
```

Representation-learning CLI:

```text
python -m experiments.compare_manual_and_learned_representations
    --seeds 20
    --output-dir reports/representation_learning
    --bootstrap-resamples 10000
    --hidden-units 16
    --max-epochs 2000
    --batch-size 32                 # также none/full
    --activation tanh              # также relu
    [--no-plots]
    [--show]
```

NumPy/PyTorch parity CLI:

```text
python -m experiments.compare_numpy_and_pytorch_mlp
    --seeds 20
    --output-dir reports/pytorch_parity
    --bootstrap-resamples 10000
    --hidden-units 16
    --max-epochs 2000
    --batch-size 32                 # также none/full
    --activation tanh              # также relu
    [--no-plots]
    [--show]
```

Real-data nested evaluation CLI:

```text
python -m experiments.evaluate_real_breast_cancer
    --outer-splits 5
    --outer-repeats 3
    --inner-splits 3
    --output-dir reports/real_breast_cancer
    --bootstrap-resamples 10000
    --hidden-units 16
    --max-epochs 1000
    --batch-size 32
    --activation tanh
    [--no-plots]
    [--show]
```

`--seeds N` использует воспроизводимый диапазон `0..N-1`. Графики сохраняются
по умолчанию, `--show` выключен. Для быстрого smoke-run:

```bash
python -m experiments.run_linear_benchmark \
  --seeds 2 --bootstrap-resamples 100 --no-plots
```

## Other educational experiments

```bash
python -m experiments.compare_learning_rates
python -m experiments.compare_losses_and_regularization
python -m experiments.evaluate_roc_auc
python -m experiments.analyze_momentum
python -m experiments.tune_with_cross_validation
python -m experiments.evaluate_synthetic_datasets
python -m experiments.compare_feature_mappings
python -m experiments.compare_manual_and_learned_representations
python -m experiments.compare_numpy_and_pytorch_mlp
python -m experiments.evaluate_real_breast_cancer
```

Эти модули демонстрируют по одной контролируемой конфигурации. Их single-seed
вывод не задаёт основной рейтинг; для repeated evaluation используется
`run_linear_benchmark`.

## Current scope

Проект охватывает synthetic binary datasets и один небольшой public real-data
benchmark; external, temporal, subgroup/fairness и clinical validation нет.
Polynomial features ограничены двумя входными координатами, а MLP — одним
hidden layer. PyTorch reference проверяет NumPy implementation только на CPU
float64. Обе версии поддерживают tanh/ReLU и обычный SGD: нет Adam, momentum,
dropout, BatchNorm, early stopping или нескольких hidden layers. GPU/MPS parity
и performance engineering не входят в этот этап; stochastic trajectories могут
различаться при разных batch orders. Fixed hyperparameters не означают
universal optimum, MLP не гарантированно лучше logistic regression или ручного
feature engineering. Нет missing-data pipeline, calibration fitting, feature
selection, deployment, multiclass support или CI workflow.
