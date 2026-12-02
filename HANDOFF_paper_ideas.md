# Handoff: combine best CNN settings + DKA/mHC paper ideas

## Task
Build one new experiment notebook, `baseline_cnn/paper_ideas.ipynb`. It combines the best settings found so far:
- the best architecture (uniform 3x3 kernels, increasing filters)
- the best augmentation
- the best ablation elements

It then adds ideas from the two papers in the main study: DKA (dual-kernel adapter) and mHC (manifold-constrained hyper-connections). Run it on fold 1 first. Then send the best 1–2 variants to 5-fold cross-validation.

**Workflow rule (from the user):** propose the plan and wait for "go" before running anything on the GPU. Explain ML terms in plain language. Give a short summary the user can read out to their advisor.

## Where things are
- Code: `baseline_cnn/cnn_lib.py` has the model (`BaselineCNN`, `ConvBlock`), `RunConfig`, `make_transform`, `load_data` and `train_run`. Plot helpers are in `baseline_cnn/plots.py`.
- Notebooks to copy the style from: `baseline_cnn/architecture_sweep.ipynb` (closest template) and `baseline_cnn/cross_validation.ipynb`.
- Paper specs: `retinal_adaptation_study_v1.md` §4.2 (DKA), §4.4 (residual neck), §4.5 (mHC). Papers: DKA https://arxiv.org/abs/2602.18888, mHC https://arxiv.org/abs/2512.24880.
- **Ready-made implementations to port:** `phase1/notebooks/phase1_modules_and_infrastructure.ipynb` contains `StandardAdapter`, `DualKernelAdapter`, `ResidualBlock`/`ResidualNeck`, `RMSNormNoAffine`, `sinkhorn_knopp`, `MHCBlock`, `MHCNeck`, and identity checks (`run_component_checks`). They are hard-coded for ResNet50 sizes (1024 channels, 256-d neck). Make the channel count and width parameters.
- Git branch: `baseline-cnn`. `baseline_cnn/architecture_sweep.ipynb` has an uncommitted change. Do not overwrite it.

## Results so far (fold 1, seed 42, 150 epochs, patience 30, unless noted)
| Run | Val AUC | Test AUC |
|---|---|---|
| uniform/increasing, standard aug (`kernel_sweep/k3_seed42`) | 0.889 | 0.915 |
| uniform/increasing, strong aug (`kernel_sweep/k3_aug_strong_seed42`) | 0.887 | 0.915 |
| "stronger" aug | 0.712 | 0.710 (underfits) |
| no aug | 0.867 | 0.877 (memorizes) |

- 5-fold CV test macro AUC: uniform/increasing 0.882 ± 0.022, uniform/constant 0.871 ± 0.021, small_to_large/increasing 0.857 ± 0.028. DN is the weakest class (~0.745).
- 3-seed ablation (100 epochs): strong aug was the best single change (mean val 0.866 vs baseline 0.850). Removing class weighting also scored well alone. Combining both did worse (0.850). Lowering dropout, lr, width, depth or removing BatchNorm either tied the baseline or hurt it.
- Seed alone moves test AUC by about 0.04, so treat fold-1 differences under about 0.02 as noise.

## Proposed design (not yet approved by the user)
**Base model:** uniform 3x3, widths (32, 64, 128, 256, 256), **strong** augmentation. All other settings stay at the defaults: BatchNorm, dropout 0.3, class weighting, lr 1e-3, AdamW wd 1e-4, cosine schedule, batch 32, 150 epochs, patience 30, `track_train_auc=True`, seed 42. The fold-1 base run already exists. Reuse `outputs/kernel_sweep/k3_aug_strong_seed42` and copy it in, the same way `REUSED` works in architecture_sweep. Its config matches exactly.
- Open question for the user: strong or standard aug? Standard makes the results directly comparable to the 0.882 CV number.

**Variants on fold 1** (this mirrors the study's 2x2 design):
1. base (reused)
2. base + DKA adapter
3. base + standard adapter (parameter-matched control, so DKA isn't just "more parameters")
4. base + residual neck
5. base + mHC neck
6. base + DKA + mHC neck (full combination). Optional: add DKA + residual neck to complete the 2x2.

**Where to insert the parts:**
- Adapter (DKA or standard): after conv block 4 and before block 5. The feature map there is 14x14x256, which matches the study's ResNet layer3→layer4 spot.
  - DKA: 1x1 conv 256→16, then depthwise 51x51 + depthwise 5x5 (summed), GELU, then 1x1 conv 16→256. The output projection is zero-initialized and added back to the input as a residual, so the adapter starts as an identity.
  - Standard adapter: 1x1 conv 256→w, GELU, 1x1 conv w→256, zero-initialized residual. Choose w so the parameter count matches DKA (about 98).
- Neck: on the 256-d pooled features, between the pool and dropout/head.
  - Residual neck: 4 pre-norm blocks, 256→64→256, zero-init.
  - mHC neck: 4 streams, Sinkhorn with 20 iterations computed in float32, initialized as in §4.5.
- New `RunConfig` fields: `adapter: str | None` (`"dka"`/`"standard"`), `adapter_width`, `large_kernel=51`, `small_kernel=5`, `neck: str | None` (`"residual"`/`"mhc"`), `neck_width=64`. Add a `build_model(config)` helper and use it in both `train_run` and the notebooks.

**Gotcha:** `BaselineCNN.reset_parameters()` re-initializes every Conv2d (kaiming) and every Linear (normal, std 0.01). That would wipe out the zero-init and Xavier init of the adapter and neck. Initialize the adapter and neck after `reset_parameters()`, or limit `reset_parameters()` to `features` and `head`.

**Model checks (put these in the notebook before training):**
- The adapter and neck return their input exactly at init (within 1e-6).
- Sinkhorn row and column sums equal 1 (within 1e-5).
- Print parameter counts and GMACs (use `model_size` from architecture_sweep).

**Notebook sections:** same as architecture_sweep (plan table, setup, configs and sizes, checks, run with resume/skip of finished runs, results table, dot plot of test AUC, train-vs-validation chart, per-class AUC with a note on DN, training and loss curves, CV candidates). Export an HTML copy next to the notebook. Add a row to the progress log in `PROGRESS.md`.

## Chart rules (the advisor is strict about these)
- One measure per chart.
- Dot plots only, no bar charts.
- Colors: train blue, validation orange, test green.
- Reuse `plot_metric_dots`, `plot_overfitting`, `plot_auc_curves`, `plot_loss_curves` and `plot_cv_folds` from `plots.py`.

## GPU server
- Connect with `ssh -F ssh/config mangwazc-gpu` (RTX Pro 6000). Work in `~/capstone_baseline/` and use its own `.venv`. Data (all 5 fold splits + crops) is in `~/capstone_baseline/data/`. Outputs go to `~/capstone_baseline/outputs/`.
- Quirks:
  - /dev/shm is only 64 MB, so DataLoader `num_workers` must stay 0 (it already is).
  - There is no tmux or rsync. Run with `nohup jupyter nbconvert --execute ...` and move files with `tar` over ssh.
- Each run takes about 7–11 minutes, so fold 1 with 5 new runs is about 1 hour.
- Local crops: `~/capstone_data/baseline_cnn_fold1/`.
- VS Code can overwrite notebooks that are edited on disk while open. Ask the user to close a notebook before re-rendering it.
