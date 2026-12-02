# Handoff: ResNet50 track (state on 2026-11-23)

## Where we are
The ResNet50 track is finished. There is no run in progress.

| Model | Test macro AUC (5-fold mean) | DN |
|---|---|---|
| Tuned CNN | 0.904 | 0.808 |
| Tuned CNN + DKA + mHC (best CNN) | 0.910 | 0.823 |
| ResNet50 as it is | 0.919 | 0.843 |
| **Tuned ResNet50 (frozen stem+layer1, strong aug)** (final model) | **0.924** | **0.889** |
| Tuned ResNet50 + DKA + mHC | 0.919 | — |

- **Conclusion:** DKA + mHC helped the CNN (+0.006) but not the ResNet50. We tried 8 add-on versions and none beat the tuned ResNet50 on test (0.909–0.926).
- **Pattern:** the add-ons raise validation but not test. The epoch is chosen on 147 validation images.
- **How to explain the scores:** validation is the "practice exam", used for choosing. Test is the "final exam", the score we report. Show test first.

## Notebooks (all in `resnet50/`, each with an .html export)
1. `resnet50_baseline.ipynb`: ResNet50 as it is.
2. `resnet50_tuning_round1.ipynb` and `resnet50_tuning_round2.ipynb`: the tuning rounds.
3. `resnet50_dka_mhc.ipynb`: control / DKA / mHC / DKA+mHC, fine-tuned from the tuned ResNet.
4. `resnet50_dka_mhc_tuning_round1.ipynb` and `resnet50_dka_mhc_tuning_round2.ipynb`: tuning the add-ons.
5. `resnet50_story.ipynb`: the whole story in time order, to present to the advisor.
   - **The user hand-edited this notebook.** Keep their cells verbatim and only insert new cells (with nbformat).
   - Do **not** rebuild it from `builders/build_story_nb.py`.
   - It includes a "What is ResNet50?" section: a stage/layer/weights table, one bottleneck block, and a comparison with the CNN.
   - `builders/resnet50_story_user_backup.ipynb` is the user's version from before that section was added.

## Code
- `resnet50/resnet_lib.py`:
  - `ResNetConfig`, `build_model`, `train_resnet`.
  - Add-on support: `AddonResNet`, `init_weights`, `adapter="dka"`, `neck="mhc"`, `freeze_resnet`.
  - It imports data and scoring from `baseline_cnn/cnn_lib.py`.
- `resnet50/resnet_plots.py`: `plot_progress` (milestone line) and `plot_scoreboard` (every version, filled = chosen).
- `resnet50/builders/`: the scripts that generated each notebook. Each makes a RUN=True copy for the server and a RUN=False copy for local use.
- `resnet50/make_crops.py`: makes the 384 px crops.

## Server
- Connect: `ssh -F ssh/config mangwazc-gpu`. Work dir: `~/capstone_baseline/resnet50_run/`.
- The weights (`best_model.pt`) for each fold are kept on the server only. The tuned model is in `outputs/round2/freeze_2_strong_aug_fold{k}_seed42/`.
- Launch runs with `nohup ../.venv/bin/jupyter nbconvert --execute --inplace`.
- Write the process ID to a pid file at an absolute path.
- Copy files with tar over ssh, using `--exclude="*.pt"`.
- DataLoader must use `num_workers=0`.

## Rules from the user
- Do not commit. Nothing on `baseline-cnn` since 11fb014 is committed.
- Propose a plan and wait for "go" before any GPU run.
- Use plain language and end with a summary line the user can read to the advisor.
- One simple notebook per experiment, and agree the outline first.
- Charts: dot plots only, no bar charts. Colors: train blue, validation orange, test green.
- Ask the user to close a notebook in VS Code **before** editing it.

## Possible next steps (none chosen yet)
- Write up the results: tuned ResNet50 (0.924) vs. best CNN (0.910).
- Make the epoch choice less noisy, for example by averaging the last few epochs or using a larger validation split.
- Commit the work once the user says so.
