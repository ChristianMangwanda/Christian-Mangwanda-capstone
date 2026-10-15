"""Run the baseline CNN ablation study, or one shard of it.

Example with four parallel shards on one GPU:
    for i in 0 1 2 3; do nohup python run_ablation.py --shard $i --shards 4 > outputs/ablation/shard_$i.log 2>&1 & done

A run is complete when its metrics.json exists. A restart skips completed runs.
"""
from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import torch

from cnn_lib import ABLATION_CONFIGS, ABLATION_SEEDS, FOLLOWUP_CONFIGS, load_data, train_run

BASELINE_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--data", type=Path, default=BASELINE_DIR / "data")
    parser.add_argument("--out", type=Path, default=BASELINE_DIR / "outputs" / "ablation")
    parser.add_argument("--max-epochs", type=int, default=None, help="Override for a quick smoke test")
    parser.add_argument("--configs", default=None,
                        help="Comma-separated configuration names. Default: the 13 ablation configurations")
    args = parser.parse_args()

    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    available = {config.name: config for config in ABLATION_CONFIGS + FOLLOWUP_CONFIGS}
    names = args.configs.split(",") if args.configs else [config.name for config in ABLATION_CONFIGS]
    runs = [(available[name], seed) for name in names for seed in ABLATION_SEEDS]
    runs = runs[args.shard::args.shards]
    data = load_data(args.data)

    for config, seed in runs:
        if args.max_epochs is not None:
            config = dataclasses.replace(config, max_epochs=args.max_epochs)
        run_dir = args.out / f"{config.name}_seed{seed}"
        if (run_dir / "metrics.json").exists():
            print(f"skip {run_dir.name} (complete)", flush=True)
            continue
        metrics = train_run(config, seed, data, device, run_dir, log=lambda line: print(line, flush=True))
        print(f"DONE {run_dir.name}: test macro AUC {metrics['test_macro_auc']:.4f}, "
              f"best epoch {metrics['best_epoch']}, {metrics['epochs_trained']} epochs, "
              f"{metrics['runtime_seconds'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
