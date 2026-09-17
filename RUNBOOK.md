# Experiment run guide

Run Phase 0 through Phase 4 in order. Finish the checks for one phase before you start the next phase.

## Prepare the environment

1. Install the packages:

   ```bash
   python -m pip install -r requirements.txt
   ```

2. Make sure that the installed package versions match `requirements.txt`.
3. Read `TRADEOFFS.md`.
4. Choose the shard count before each Phase 2 or Phase 3 run block.
5. Keep the shard count fixed until that block finishes.
6. Point all GPU processes to the same project directory.

## Prepare Phase 0

1. Run the Phase 0 audit:

   ```bash
   python3 phase0/src/run_phase0.py --stage audit --clean
   ```

2. Review `phase0/source/duplicate_decisions.csv` if the audit creates it.
3. Run the Phase 0 final step:

   ```bash
   python3 phase0/src/run_phase0.py --stage finalize
   ```

4. Run the Phase 0 tests:

   ```bash
   python3 -m unittest discover -s phase0/tests -v
   ```

5. Start Phase 1 after all Phase 0 checks pass.

## Build the image cache

1. Build the cache before the GPU session.
2. Use the Pillow version in `requirements.txt`.
3. Keep the cache manifest with the cached images.
4. Run the cache-manifest hash check before training.
5. Rebuild the cache if Pillow or the image-processing code changes.

## Cache the ResNet50 weights

1. Download `ResNet50_Weights.IMAGENET1K_V2` before the GPU session.
2. Put the checkpoint in the Torch Hub cache for each run environment.
3. Make sure that the notebook preflight finds the cached checkpoint.

The notebooks block network downloads during model runs.

## Start Jupyter

Set `PYTHONHASHSEED=2026` before Python starts.

For one visible GPU, run:

```bash
CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_INDEX=0 PYTHONHASHSEED=2026 jupyter lab
```

Python cannot apply `PYTHONHASHSEED` after the interpreter starts.

## Choose the GPU process count

Use one process and `RUN_SHARD_COUNT=1` for a single GPU.

For four GPUs:

1. Start one process for each GPU.
2. Give each process one GPU with `CUDA_VISIBLE_DEVICES`.
3. Set `CUDA_DEVICE_INDEX=0` in each process.
4. Set `RUN_SHARD_COUNT=4` in each process.
5. Give each process a different `RUN_SHARD_INDEX` from `0` through `3`.
6. Use the same project directory for all processes.

Example for physical GPU 2:

```bash
CUDA_VISIBLE_DEVICES=2 \
CUDA_DEVICE_INDEX=0 \
PYTHONHASHSEED=2026 \
RUN_SHARD_COUNT=4 \
RUN_SHARD_INDEX=2 \
jupyter lab --port=8890
```

Use one process for Phase 1. Phase 1 has no concurrent run-claim lock.

## Recover an abandoned run claim

Use this procedure after a process crash or interruption.

1. Make sure that the original process has stopped.
2. Keep the same `RUN_SHARD_COUNT` and `RUN_SHARD_INDEX` values.
3. Run `recover_abandoned_run_claim(phase, run_id, note=...)` in the notebook.
4. Run the controller cell again.

The recovery function records `failed_abandoned` before it permits a retry.

## Run the GPU check

Run `run_mixed_precision_determinism_smoke_test()` on the target GPU before training.

The check uses the DKA-51 and mHC path under fp16 autocast. A failure stops the run before the main training block.

## Run the phase sequence

1. Run Phase 1 with one process.
2. Finish the Phase 1 checks.
3. Run all Phase 2 training shards.
4. Wait for all Phase 2 training shards.
5. Stop or reduce the GPU pod.
6. Run the Phase 2 analysis and bootstrap on a CPU machine.
7. Make sure that Phase 2 writes `phase2/outputs/run_manifest.csv`.
8. Start the 60 Phase 3 gate runs.
9. Wait for all gate shards.
10. Run the gate cell.
11. If the gate passes, start the 80 continuation runs.
12. Stop the GPU pod after all required Phase 3 runs finish.
13. Run the Phase 3 analysis and bootstrap on a CPU machine.
14. Run Phase 4 on a CPU machine.

The Phase 3 gate cell stops if a gate shard is incomplete. Run the missing shard before you run the gate cell again.

## Record failures and changes

The run metadata records model-run failures. Add failures without attempt records to the Phase 4 manual list.

Record a design or execution change in the Phase 4 `EXPERIMENT_CHANGES` list. Keep the original result beside the change record.
