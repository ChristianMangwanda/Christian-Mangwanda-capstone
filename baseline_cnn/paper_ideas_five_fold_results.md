# Five-fold performance: tuned CNN, DKA, mHC, and DKA + mHC

All four models use 3×3 CNN kernels, filters (32, 64, 128, 256, 256), strong training augmentation, and seed 42.
The DKA variant adds the dual-kernel adapter alone. The mHC variant adds the mHC neck alone. The combined variant includes both.
Each fold trains on 1,044 images. Validation selects the best epoch, and the held-out test fold supplies the reported test score.

The job completed all 16 new runs for folds 2–5 and reused four completed fold 1 runs.
The 16 new runs took **182.2 minutes** of training. Each model has five test results and 1,489 unique held-out predictions.

Architecture diagrams and the original-purpose versus CNN-adaptation explanation are in [the architecture guide](paper_ideas_architecture.md).

## Summary

| Model | Mean test AUC | Fold SD | Pooled test AUC | Mean validation AUC |
|---|---:|---:|---:|---:|
| Tuned CNN | 0.8992 | 0.0147 | 0.8964 | 0.8792 |
| Tuned CNN + DKA | 0.8843 | 0.0239 | 0.8829 | 0.8587 |
| Tuned CNN + mHC neck | 0.8939 | 0.0140 | 0.8929 | 0.8713 |
| Tuned CNN + DKA + mHC neck | 0.8848 | 0.0252 | 0.8828 | 0.8516 |

Mean test AUC averages the five fold-level macro AUCs. Fold SD is their sample standard deviation, not a confidence interval.
Pooled test AUC uses all 1,489 held-out predictions together. Macro AUC gives each target label equal weight.

DKA alone achieved mean test AUC **0.8843**, fold SD **0.0239**, and pooled test AUC **0.8829**.
The tuned CNN alone had the highest mean test AUC, **0.8992**.
The additions did not exceed that mean in this experiment. This run does not establish a statistically reliable difference between architectures.

## Test macro AUC by fold

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---:|---:|---:|---:|---:|
| Tuned CNN | 0.8919 | 0.8784 | 0.9121 | 0.8995 | 0.9139 |
| Tuned CNN + DKA | 0.9023 | 0.8912 | 0.8710 | 0.8496 | 0.9072 |
| Tuned CNN + mHC neck | 0.8993 | 0.8911 | 0.9128 | 0.8742 | 0.8918 |
| Tuned CNN + DKA + mHC neck | 0.8940 | 0.8908 | 0.8925 | 0.8410 | 0.9058 |

## Per-class test AUC: mean across five folds

| Model | DR | NORMAL | ODC | MH | DN |
|---|---:|---:|---:|---:|---:|
| Tuned CNN | 0.9402 | 0.9217 | 0.8817 | 0.9547 | 0.7975 |
| Tuned CNN + DKA | 0.9294 | 0.9054 | 0.8609 | 0.9466 | 0.7791 |
| Tuned CNN + mHC neck | 0.9370 | 0.9157 | 0.8813 | 0.9501 | 0.7852 |
| Tuned CNN + DKA + mHC neck | 0.9282 | 0.8983 | 0.8704 | 0.9391 | 0.7881 |

DN had the lowest mean AUC for all four models. DKA's mean DN AUC was **0.7791**.
These results use one training seed. The fold variation does not measure variation across training seeds.
The evaluation uses the existing folds after the earlier fold 1 experiments, so it remains exploratory.

## Verification

All 20 selected model/fold results passed architecture, seed, augmentation, split-hash, best-epoch, and test-label checks.
Recomputed per-class and macro test AUCs matched the saved metrics. Each model's five test folds covered all 1,489 images once.
The server notebook and HTML export completed. The local notebook keeps both GPU training switches disabled.

Detailed files are in `outputs/paper_ideas_fresh/cross_validation/`:
`verified_summary.csv`, `verified_fold_results.csv`, `verified_per_class_mean.csv`, `pooled_per_class_auc.csv`, and `verification.json`.
The unmodified server notebook, HTML, logs, and split files are in that directory's `remote_execution/` folder.
