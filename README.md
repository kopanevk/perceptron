# Linear Classifiers from Scratch

Учебно-исследовательский проект с явными NumPy-реализациями бинарной
логистической регрессии и линейного hinge-loss классификатора. Основной
benchmark сравнивает их со справочными estimator-классами scikit-learn на
общих repeated outer splits. sklearn baselines нужны для sanity check и не
заменяют собственные реализации.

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

Bias не регуляризуется ни в одной custom-модели. При `warm_start=False`
каждый `fit` заново создаёт веса, momentum state, историю и локальный generator
из `random_state`. При `warm_start=True` обучение продолжает существующее
состояние. Global NumPy RNG не используется.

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

| Method | Logistic | Linear hinge | Результат |
|---|---:|---:|---|
| `fit(features, targets, *, validation_data=None)` | Да | Да | Обученная модель |
| `decision_function(features)` | Да | Да | `(n_samples,)` continuous scores |
| `predict(features)` | Да | Да | `(n_samples,)`, labels `{0,1}` |
| `predict_proba(features)` | Да | Нет | `(n_samples, 2)` probabilities |

`validation_data` используется только для записи validation loss; early
stopping отсутствует. Outer test не передаётся как validation.

## Why this is not a classical perceptron

Название исходного репозитория историческое. Sigmoid с binary cross-entropy —
это logistic regression, а margin objective — linear hinge-loss classifier.
Ни одна из них не реализует правило обновления классического перцептрона
Розенблатта. `sklearn.linear_model.Perceptron` присутствует только как
исторический reference; собственного `ClassicalPerceptronFromScratch` пока нет.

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

Gaussian blobs хорошо разделены, но генератор не гарантирует абсолютной
линейной разделимости. XOR и Circle намеренно нелинейны; feature mapping на
этом этапе отсутствует. Dataset seed и реальные class counts сохраняются для
каждого run.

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

## Saved artifacts

```text
reports/
├── tables/
│   ├── per_run_metrics.csv
│   ├── metric_summary.csv
│   ├── paired_comparisons.csv
│   └── benchmark_metadata.json
└── figures/
    ├── accuracy_by_model.png
    ├── balanced_accuracy_by_model.png
    ├── roc_auc_by_model.png
    └── pr_auc_by_model.png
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

## CLI

```text
python -m experiments.run_linear_benchmark
    --seeds 20
    --output-dir reports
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
```

Эти модули демонстрируют по одной контролируемой конфигурации. Их single-seed
вывод не задаёт основной рейтинг; для repeated evaluation используется
`run_linear_benchmark`.

## Current scope

Проект пока ограничен синтетическими binary datasets и raw linear features.
Здесь ещё нет classical perceptron from scratch, polynomial features, moons,
NumPy MLP, PyTorch, real dataset, multiclass support или CI workflow.
