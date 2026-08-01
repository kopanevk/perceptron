# Происхождение сохранённых рисунков

В репозитории сохранено 66 PNG. Эта ведомость связывает каждый рисунок с
таблицей-источником и программой построения. В текущем исправлении рисунки и
научные модели не пересчитывались.

Обозначение «из CSV» означает, что геометрию рисунка можно восстановить без
подгонки модели. Обозначение «требует подгонки» означает, что CSV не содержит
необходимого состояния модели или истории обучения; для точного повторения
нужно заново выполнить соответствующий полный опыт.

| Рисунки | Количество | Данные для построения | Программа построения | Повторная подгонка |
|---|---:|---|---|---|
| `figures/{accuracy,balanced_accuracy,pr_auc,roc_auc}_by_model.png` | 4 | `tables/per_run_metrics.csv` | `python -m experiments.run_linear_benchmark` | нет |
| `feature_mapping/figures/{balanced_accuracy_by_degree,paired_improvement_degree_2_vs_raw}.png` | 2 | `feature_mapping/tables/{metric_summary,paired_comparisons}.csv` | `python -m experiments.compare_feature_mappings` | нет |
| `feature_mapping/figures/decision_boundaries_*.png` | 3 | состояние моделей в CSV не сохраняется | `python -m experiments.compare_feature_mappings` | да |
| `representation_learning/figures/{balanced_accuracy_by_model,pr_auc_by_model,roc_auc_by_model,paired_mlp_vs_raw_logistic}.png` | 4 | `representation_learning/tables/{metric_summary,paired_comparisons}.csv` | `python -m experiments.compare_manual_and_learned_representations` | нет |
| `representation_learning/figures/decision_boundary_*.png` | 9 | состояние моделей в CSV не сохраняется | `python -m experiments.compare_manual_and_learned_representations` | да |
| `representation_learning/figures/hidden_unit_*.png` | 4 | параметры скрытого слоя в CSV не сохраняются | `python -m experiments.compare_manual_and_learned_representations` | да |
| `representation_learning/figures/training_loss_*.png` | 4 | история эпох в CSV не сохраняется | `python -m experiments.compare_manual_and_learned_representations` | да |
| `pytorch_parity/figures/{balanced_accuracy_numpy_vs_torch,log_loss_numpy_vs_torch,pr_auc_numpy_vs_torch,roc_auc_numpy_vs_torch,paired_balanced_accuracy_torch_minus_numpy}.png` | 5 | `pytorch_parity/tables/{metric_summary,paired_comparisons}.csv` | `python -m experiments.compare_numpy_and_pytorch_mlp` | нет |
| `pytorch_parity/figures/decision_boundary_*.png` | 6 | состояние моделей в CSV не сохраняется | `python -m experiments.compare_numpy_and_pytorch_mlp` | да |
| `pytorch_parity/figures/training_loss_*.png` | 2 | история эпох в CSV не сохраняется | `python -m experiments.compare_numpy_and_pytorch_mlp` | да |
| `real_breast_cancer/figures/class_distribution.png` | 1 | `real_breast_cancer/tables/dataset_summary.csv` | `python -m experiments.evaluate_real_breast_cancer` | нет |
| `real_breast_cancer/figures/{roc_curve_outer_predictions,pr_curve_outer_predictions,calibration_curve_outer_predictions,probability_distribution_by_model}.png` | 4 | `real_breast_cancer/tables/outer_predictions.csv` | `python -m experiments.evaluate_real_breast_cancer` | нет |
| `real_breast_cancer/figures/{roc_auc,pr_auc,log_loss,brier_score}_by_model.png` | 4 | `real_breast_cancer/tables/per_fold_probability_metrics.csv` | `python -m experiments.evaluate_real_breast_cancer` | нет |
| `real_breast_cancer/figures/{f1_default_vs_inner_threshold,recall_default_vs_f1_vs_f2}.png` | 2 | `real_breast_cancer/tables/per_fold_threshold_metrics.csv` | `python -m experiments.evaluate_real_breast_cancer` | нет |
| `real_breast_cancer/figures/selected_{f1,f2}_threshold_distribution.png` | 2 | `real_breast_cancer/tables/selected_thresholds.csv` | `python -m experiments.evaluate_real_breast_cancer` | нет |
| `real_breast_cancer/figures/logistic_coefficient_stability.png` | 1 | `real_breast_cancer/tables/logistic_coefficient_stability.csv` | `python -m experiments.evaluate_real_breast_cancer` | нет |
| `real_breast_cancer/figures/confusion_matrix_*.png` | 9 | `real_breast_cancer/tables/outer_predictions.csv` | `python -m experiments.evaluate_real_breast_cancer` | нет |

Итого: 38 рисунков восстанавливаются из сохранённых CSV, 28 требуют
повторной подгонки. Эти две группы вместе покрывают все 66 PNG.

Парные интервалы в `real_breast_cancer/tables/paired_comparisons.csv` описывают
разности на одинаковых внешних частях. Повторные внешние части пересекаются,
поэтому 15 разностей в строке не являются независимыми наблюдениями. Поля
`zero_difference_count` и `zero_difference_share` явно показывают частые
нулевые разности. Метод интервалов не менялся; выводы о статистической
значимости по ним не формулируются.
