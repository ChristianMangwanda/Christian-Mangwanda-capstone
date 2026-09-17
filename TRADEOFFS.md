# Experiment limits

Read these limits before a GPU session and before Phase 4. Each limit includes the action that controls its risk.

## Summary

| # | Limit | Required action |
| --- | --- | --- |
| 1 | The fp16 GPU check covers one model path. | Let an uncovered kernel failure stop its Phase 1 run. |
| 2 | Bit reproduction needs matching hardware and software. | Record the GPU and package versions for each run. |
| 3 | Deterministic operations reduce training speed. | Use the measured Phase 1 rate for resource estimates. |
| 4 | CPU analysis can leave a GPU pod idle. | Stop or reduce the pod before bootstrap work. |
| 5 | The Phase 3 bootstrap uses one CPU process. | Run it after GPU work finishes. |
| 6 | Phase 1 has no concurrent run lock. | Use one Phase 1 process. |
| 7 | Later notebooks load code cells by text marker. | Keep upstream notebook code fixed during model runs. |
| 8 | Each run block has one shard assignment. | Restart a lost shard with its first shard index. |
| 9 | Cached image pixels depend on Pillow. | Use one pinned Pillow version for the experiment. |
| 10 | The data-loader worker count is fixed. | Record a change before the first model run. |
| 11 | The inference covers one cohort and fold assignment. | State this scope beside each contrast result. |

## 1. The fp16 GPU check covers one model path

The check runs one fp16 training step through the DKA-51 adapter and the mHC neck. It does not cover the other kernels or necks.

PyTorch stops if the target GPU lacks a deterministic operation. An uncovered path can fail during a Phase 1 kernel run.

Accept this small cost because Phase 1 runs use less compute than Phase 2 or Phase 3 runs.

## 2. Bit reproduction needs matching hardware and software

Fixed seeds and deterministic operations can reproduce bits on the same GPU model, driver, and package set.

A different GPU or library build can produce small numeric changes. Record the environment with each run.

If a retry uses different hardware, add the hardware change to the Phase 4 change record.

## 3. Deterministic operations reduce training speed

The code disables cuDNN benchmarking and requires deterministic algorithms. These choices reduce convolution throughput.

Keep these choices fixed to support repeat runs. Replace resource estimates with the Phase 1 measurement before Phase 2.

## 4. CPU analysis can leave a GPU pod idle

Phase 3 starts after Phase 2 writes its final run manifest. Phase 2 writes that manifest after the 10,000-sample bootstrap.

Stop or reduce the GPU pod before the Phase 2 bootstrap. Run the analysis on a CPU machine.

## 5. The Phase 3 bootstrap uses one CPU process

The C1-through-C4 bootstrap resamples groups and recalculates fold metrics 10,000 times in one process.

Finish all Phase 3 GPU runs before this step. Then run the bootstrap and Phase 4 on a CPU machine.

## 6. Phase 1 has no concurrent run lock

Phase 2 and Phase 3 use exclusive claim directories. Phase 1 uses attempt directories without a claim lock.

Run Phase 1 with one process. Two processes can create duplicate successful attempts and stop the consolidation step.

## 7. Later notebooks load code cells by text marker

Phase 2 loads Phase 1 definitions by unique markers. Phase 3 loads shared definitions through Phase 2.

The loader stops if a marker is absent or repeated. Keep upstream notebook code fixed during model runs.

Each run records the SHA-256 value of its notebook.

## 8. Each run block has one shard assignment

The first process writes a run-to-shard assignment file. Each later process must use that file without changes.

A changed shard count can duplicate or skip runs. Choose the count before the block starts.

If a GPU fails, start a new process with the lost `RUN_SHARD_INDEX`.

## 9. Cached image pixels depend on Pillow

The cache stores each field-of-view crop as a 224-by-224 PNG. Pillow controls image decoding and resizing.

Build the cache with the pinned Pillow version. Keep that version for all phases.

If Pillow or the image-processing code changes, build a new cache and add a Phase 4 change record.

## 10. The data-loader worker count is fixed

Phase 1 sets `NUM_WORKERS=4`. This value can differ from the CPU count of the GPU machine.

Batch order and image augmentation use fixed seeds. A worker-count change affects throughput but does not select samples.

If the value must change, record it before the first model run.

## 11. The inference covers one cohort and fold assignment

The paired bootstrap represents uncertainty from held-out analysis groups. It does not represent new training seeds, folds, sites, or imaging systems.

The outer training pools overlap. Treat fold effects as descriptions of variation, not as five independent replications.

State this scope beside C1, C2, C3, and C4. A non-significant result does not prove equivalence.

## Add a new limit

Add one summary row and one numbered section. State the limit, reason, and required action.

If a decision changes the experiment, add it to the Phase 4 `EXPERIMENT_CHANGES` list. Keep the original result beside it.
