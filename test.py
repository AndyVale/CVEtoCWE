"""Evaluate one saved experiment on test data with its validation threshold."""
from __future__ import annotations

import argparse
import math
import sys

from evaluation_utils import (
    add_common_arguments, evaluate_split, find_checkpoint, load_experiment,
    load_split, print_test_metrics, read_results, select_device, sha256_file,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="Immediate experiment folder name inside results/")
    add_common_arguments(parser)
    args = parser.parse_args(argv)
    try:
        if args.name in {".", ".."} or "/" in args.name or "\\" in args.name:
            raise ValueError("Specify a single experiment folder name, not a path")
        results = read_results(args.results_dir / "validation.json")
        if args.name not in results:
            raise ValueError(f"No validation result for {args.name}; run evaluation.py first")
        result = results[args.name]
        checkpoint_path = find_checkpoint(args.results_dir / args.name)
        if result["checkpoint"]["sha256"] != sha256_file(checkpoint_path):
            raise ValueError(f"Checkpoint changed for {args.name}; rerun evaluation.py before testing")
        threshold = float(result["threshold"])
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Saved validation threshold must be finite and in [0, 1]")
        experiment = load_experiment(checkpoint_path, select_device(args.device))
        test_data = load_split(args.data_dir / "test_dataset.csv", experiment.checkpoint["label_ids"])
        metrics = evaluate_split(experiment, test_data, args.batch_size, threshold, f"{args.name}: test")
        print_test_metrics(args.name, threshold, metrics)
        return 0
    except Exception as error:
        print(f"Test evaluation failed ({args.name}): {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
