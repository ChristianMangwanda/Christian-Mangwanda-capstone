# Christian Mangwanda capstone: progress

## Status on September 17, 2026

The local project contains the experiment plan, Phase 0 source code and tests, and notebooks for all five phases.
The five notebooks contain no saved execution counts or cell outputs.
The saved Phase 0 acceptance report provides earlier evidence of successful data checks.
This repository setup did not rerun those checks or execute a GPU experiment.

| Milestone | Observed status | Evidence |
| --- | --- | --- |
| Study design | Present | `retinal_adaptation_study_v1.md`, `phases.md` |
| Phase 0: data preparation | Earlier acceptance report available | `phase0/reports/provenance_report.md`, dated August 17, 2026 |
| Phase 1: model infrastructure | Notebook present. Completed runs unverified. | `phase1/notebooks/phase1_modules_and_infrastructure.ipynb` |
| Phase 2: full-data comparisons | Notebook present. Completed runs unverified. | `phase2/notebooks/phase2_full_data_study.ipynb` |
| Phase 3: sample-size study | Notebook present. Completed runs unverified. | `phase3/notebooks/phase3_sample_size_study.ipynb` |
| Phase 4: final report | Notebook present. Completed report unverified. | `phase4/notebooks/phase4_final_report.ipynb` |
| GPU access | SSH connection successful | `ssh/config`, connection inspected September 17, 2026 |
| GPU project deployment | Pending | No capstone code found in the GPU home directory |
| GitHub publication | Blocked by organization access | GitHub reports `viewerCanCreateRepositories: false` for the connected account |

## Next steps

1. Ask a Clarkson organization owner to create `Christian-Mangwanda-capstone` and grant `ChristianMangwanda` write access.
2. Push the prepared `main` branch to that repository.
3. Make sure that the current data and Phase 0 checks satisfy the criteria in `phases.md`.
4. Deploy the project and required datasets to the GPU.
5. Complete the Phase 1 checks before the full-data experiments.

## Progress log

| Date | Work | Evidence or result | Next step |
| --- | --- | --- | --- |
| 2026-09-17 | Prepared the project for Git tracking with the requested title | Source code, notebooks, documentation, SSH configuration, and file exclusions | Create the organization repository and push `main` |
| 2026-10-02 | Set up the Clarkson GPU and trained a from-scratch baseline CNN (5 blocks, 10 conv layers, 2.36M parameters) on the fold 1 split | `baseline_cnn/baseline_cnn.ipynb`: test macro AUC 0.878, 5.4 min on the RTX Pro 6000 | Ablation study |
| 2026-10-04 | Ran a one-change-at-a-time ablation (13 configurations x 3 seeds, early stopping) and a combined follow-up | `baseline_cnn/ablation.ipynb`: strong augmentation best (test 0.892); larger width, no BatchNorm, lr 3e-3, 4 blocks hurt; seed alone moves test AUC by about 0.04 | Kernel and augmentation study |
| 2026-10-15 | Kernel sweep (3, 5, 7, 7-first-layer) and augmentation levels (none, standard, strong, stronger), seed 42, 150 epochs, patience 30 | `baseline_cnn/kernels_and_augmentation.ipynb`: 3x3 best; 3x3 with standard or strong augmentation reaches validation 0.89, test 0.915; no augmentation memorizes the training set; "stronger" augmentation underfits | Choose: confirm 3x3 standard vs. strong on all 5 folds, retest a milder "stronger" level, or present current results |
| 2026-10-22 | Advisor follow-up: architecture sweep (3 kernel schedules x 3 filter schedules) and 5-fold cross-validation of the top three; simplified all comparison charts to one measure each | `baseline_cnn/architecture_sweep.ipynb`: uniform 3x3 kernels with increasing filters best on fold 1 (validation 0.889). `baseline_cnn/cross_validation.ipynb`: test macro AUC 0.882 +/- 0.022 (uniform/increasing), 0.871 +/- 0.021 (uniform/constant, 0.3M parameters), 0.857 +/- 0.028 (small-to-large/increasing) | Adapt ideas from the DKA and mHC papers into the CNN |

## Entry template

- Date:
- Completed work:
- Evidence or commit:
- Blocker:
- Next step:
