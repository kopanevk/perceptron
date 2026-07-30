# Linear Classifiers from Scratch

Учебно-исследовательский проект с явными NumPy-реализациями classical
perceptron, бинарной логистической регрессии и линейного hinge-loss
классификатора. Repeated benchmarks сравнивают их со справочными
estimator-классами scikit-learn и показывают, как ручное polynomial feature
mapping меняет геометрию линейной модели. sklearn baselines нужны для sanity
check и не заменяют собственные реализации.

## Installation

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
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
```

Эти модули демонстрируют по одной контролируемой конфигурации. Их single-seed
вывод не задаёт основной рейтинг; для repeated evaluation используется
`run_linear_benchmark`.

## Current scope

Проект пока ограничен синтетическими binary datasets и ручными polynomial
features для ровно двух входных координат. Degree оценивается как заранее
объявленная конфигурация и не выбирается автоматически. Здесь ещё нет NumPy
MLP, PyTorch, representation learning, real dataset, multiclass support или CI
workflow.
