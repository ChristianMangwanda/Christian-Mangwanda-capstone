# Multi-Label Retinal Disease Classification

Capstone project by Christian Mangwanda, Clarkson University, Applied Data Science.

The project builds models that read a retinal fundus photograph and flag five conditions at once: diabetic retinopathy (DR), normal (NORMAL), optic disc cupping (ODC), media haze (MH) and drusen (DN). It also tests two recently published architecture ideas, the [Dual-Kernel Adapter](https://arxiv.org/abs/2602.18888) (DKA) and [Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880) (mHC).

The work ran in two stages. A small CNN was built from scratch and tuned one change at a time. A pretrained ResNet50 was then tuned the same way, and DKA and mHC were tested on both networks. Every model is scored by test macro AUC on the same five folds.

The full write-up is in [report/Capstone_Project_Report.pdf](report/Capstone_Project_Report.pdf).

## Results

| Model | Test macro AUC (mean ± SD, 5 folds) |
| --- | --- |
| Tuned CNN | 0.899 ± 0.015 |
| Tuned CNN + DKA + mHC (fine-tuned) | 0.910 ± 0.014 |
| ResNet50, untuned | 0.919 ± 0.014 |
| **Tuned ResNet50 (final model)** | **0.924 ± 0.010** |
| Tuned ResNet50 + DKA + mHC (fine-tuned) | 0.919 ± 0.011 |

The pretrained ResNet50 beat every CNN, even untuned. DKA and mHC gave the CNN a small gain (+0.006) and gave the ResNet50 no reliable gain.

## Data

The images come from MuReD, the Multi-Label Retinal Diseases dataset ([paper](https://arxiv.org/abs/2207.02335); Mendeley Data, DOI [10.17632/pc4mb3h8hz.1](https://doi.org/10.17632/pc4mb3h8hz.1)). The study uses the 1,489 images that carry at least one of the five target labels. The images are not in this repository. Download MuReD, put the images in `images/` and the label tables in `phase0/source/`, then run the Phase 0 steps in [RUNBOOK.md](RUNBOOK.md) to rebuild the cohort and the five folds. `baseline_cnn/make_fold_splits.py` then writes the train, validation and test split files, and `baseline_cnn/prepare_images.py` makes the 224 × 224 crops.

## Repository guide

| Path | Contents |
| --- | --- |
| [report/](report/) | Project report (PDF and Word) and the scripts that draw its figures and build the document |
| [EDA.ipynb](EDA.ipynb), [eda/](eda/) | Exploratory data analysis of the MuReD images and labels |
| [phase0/](phase0/) | Data preparation: cohort, five fixed folds, data checks and the provenance report |
| [baseline_cnn/](baseline_cnn/) | From-scratch CNN: shared code (`cnn_lib.py`, `plots.py`), run scripts, one notebook per experiment with an HTML copy, figures, and saved results in `outputs/` |
| [resnet50/](resnet50/) | Pretrained ResNet50: shared code (`resnet_lib.py`), notebooks for each tuning round and the DKA + mHC runs, `resnet50_story.ipynb` (the whole track in order), notebook builders, and saved results in `outputs/` |
| [weight_space/](weight_space/) | Follow-up experiment: editing the trained CNN + DKA + mHC weights directly, without retraining |
| [PROGRESS.md](PROGRESS.md) | Dated log of every milestone and result |
| `retinal_adaptation_study_v1.md`, `phases.md`, `RUNBOOK.md`, `TRADEOFFS.md`, `phase1/` to `phase4/` | The original study plan, written before the experiments. The experiments that were run are in `baseline_cnn/` and `resnet50/`. |

### Notebooks in order

CNN track (`baseline_cnn/`):

1. `baseline_cnn.ipynb`: first from-scratch CNN, fold 1
2. `ablation.ipynb`: one-change-at-a-time ablation, three seeds
3. `kernels_and_augmentation.ipynb`: filter sizes and augmentation strength
4. `architecture_sweep.ipynb`: filter-size and channel schedules
5. `cross_validation.ipynb`: the top three architectures on all five folds
6. `dka_mhc.ipynb`: DKA and mHC trained together with the CNN
7. `finetune_dka_mhc.ipynb`: DKA and mHC fine-tuned onto the saved tuned CNN (best CNN)
8. `finetune_results.ipynb`, `finetune_rerun_saved.ipynb`, `mhc_matrices.ipynb`: follow-up checks on the fine-tuned models

ResNet50 track (`resnet50/`):

1. `resnet50_baseline.ipynb`: ResNet50 as it is
2. `resnet50_tuning_round1.ipynb`, `resnet50_tuning_round2.ipynb`: tuning rounds
3. `resnet50_dka_mhc.ipynb`: DKA and mHC fine-tuned onto the tuned ResNet50
4. `resnet50_dka_mhc_tuning_round1.ipynb`, `resnet50_dka_mhc_tuning_round2.ipynb`: add-on tuning rounds
5. `resnet50_story.ipynb`: summary of the whole track

Each notebook has an `.html` copy that opens in a browser with all outputs.

## Running the code

```bash
python -m pip install -r requirements.txt
```

The training runs used one NVIDIA RTX Pro 6000 GPU. A CNN run takes about 5 to 12 minutes and a ResNet50 fold about 2 to 3 minutes. The saved results in `baseline_cnn/outputs/` and `resnet50/outputs/` (metrics, training histories and test predictions for every run) let the notebooks' charts and the report figures be rebuilt without a GPU:

```bash
python report/make_figures.py
```

Model weights are not included.
