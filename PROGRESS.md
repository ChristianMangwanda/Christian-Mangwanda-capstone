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

## Entry template

- Date:
- Completed work:
- Evidence or commit:
- Blocker:
- Next step:
