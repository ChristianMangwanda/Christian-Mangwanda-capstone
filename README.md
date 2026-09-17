# Christian Mangwanda capstone

Christian Mangwanda's capstone project for Clarkson Applied Data Science.

The project studies retinal image classification with a frozen ResNet50 backbone, a Dual-Kernel Adapter, and a manifold Hyper-Connection neck.
The five target labels are DR, NORMAL, ODC, MH, and DN. The primary metric is macro AUC.

## Progress

[PROGRESS.md](PROGRESS.md) records the current evidence, remaining work, and project milestones.
The repository contains the experiment plan, source code, notebooks, and an existing Phase 0 acceptance report.
The saved report records successful data checks. It does not establish completion of the GPU experiments.

## Project files

| Path | Purpose |
| --- | --- |
| `retinal_adaptation_study_v1.md` | Study design |
| `phases.md` | Phase sequence and completion criteria |
| `RUNBOOK.md` | Experiment commands and recovery procedures |
| `TRADEOFFS.md` | Implementation decisions |
| `requirements.txt` | Python dependencies |
| `phase0/` | Data preparation, tests, notebook, and acceptance report |
| `phase1/notebooks/` | Model infrastructure and kernel experiments |
| `phase2/notebooks/` | Full-data comparisons |
| `phase3/notebooks/` | Sample-size experiments |
| `phase4/notebooks/` | Final analysis and report |
| `ssh/config` | GPU connection configuration |

## Prepare an experiment

1. Read `phases.md` and `RUNBOOK.md`.
2. Install the dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Put the study images in `images/`.
4. Put the label tables in `phase0/source/`.
5. Run the Phase 0 procedures in `RUNBOOK.md`.

The repository excludes source datasets, image files, generated data artifacts, model checkpoints, and local environment files.
The existing computer retains these files. A fresh clone needs its own dataset copy before an experiment can run.

## Connect to the GPU

The configuration expects the private key at `~/.ssh/mangwazc.pem` on your computer.
The repository contains only the key path, not the key.

From the repository root, run:

```bash
ssh -F ssh/config mangwazc-gpu
```

The GPU home directory contained no capstone code when inspected on September 17, 2026.
The project still needs deployment to the GPU before remote experiments can run.

## Record progress

1. Update `PROGRESS.md` after each milestone.
2. Record the date, completed work, evidence, blockers, and next step.
3. Stage the progress record and each changed source file.
4. Review the staged changes:

   ```bash
   git diff --cached
   ```

5. Commit the changes with a descriptive message.
6. After the GitHub repository exists, push the commit:

   ```bash
   git push -u origin main
   ```

Git stores committed snapshots. It does not upload future changes automatically.
