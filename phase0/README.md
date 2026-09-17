# Phase 0: Prepare the data

Phase 0 starts the retinal adapter experiment. It uses the label tables in `phase0/source/` and the images in `images/`.

The pipeline creates the 1,489-image cohort. It checks image preprocessing, duplicate candidates, groups, folds, inner-validation sets, and training subsets.

The notebook is `phase0/notebooks/phase0_data_contract.ipynb`.

Run the audit:

```bash
python3 phase0/src/run_phase0.py --stage audit --clean
```

If the audit creates `phase0/source/duplicate_decisions.csv`, review each row. Set `decision` to `duplicate` or `not_duplicate`.

Then finish Phase 0:

```bash
python3 phase0/src/run_phase0.py --stage finalize
```

Run the tests:

```bash
python3 -m unittest discover -s phase0/tests -v
```

The pipeline writes experiment inputs to `phase0/artifacts/`. It writes audit results and acceptance checks to `phase0/reports/`.
