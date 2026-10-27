"""Select validation thresholds and compare every saved experiment."""
from __future__ import annotations

import argparse
import gc
import sys

from evaluation_utils import (
    CONFIG_KEYS, add_common_arguments, atomic_write_json, best_threshold,
    discover_experiments, evaluate_scores, evaluate_split, format_threshold, load_experiment,
    load_split, predict_split, print_comparison, read_results, select_device, sha256_file,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--report-only", action="store_true", help="Show validation.json without loading models or changing results")
    parser.add_argument("--skip-train", action="store_true", help="Evaluate validation only; do not load or evaluate training data")
    parser.add_argument("--threshold-mode", choices=("global", "per-label"), default="global", help="One shared threshold (default) or a threshold for each label")
    args = parser.parse_args(argv)
    context = "setup"
    try:
        output_path = args.results_dir / "validation.json"
        if args.report_only:
            print_comparison(read_results(output_path))
            return 0
        experiments = discover_experiments(args.results_dir)
        device = select_device(args.device)
        filenames = ["val_dataset.csv"] if args.skip_train else ["train_dataset.csv", "val_dataset.csv"]
        for filename in filenames:
            if not (args.data_dir / filename).is_file():
                raise ValueError(f"Missing data file: {args.data_dir / filename}")
        results = {}
        atomic_write_json(output_path, results)
        for name, checkpoint_path in experiments:
            context = name
            print(f"Evaluating {name} on {device} (float32)", file=sys.stderr)
            checkpoint_hash = sha256_file(checkpoint_path)
            experiment = load_experiment(checkpoint_path, device)
            try:
                labels = experiment.checkpoint["label_ids"]
                validation = load_split(args.data_dir / "val_dataset.csv", labels)
                scores, targets = predict_split(experiment, validation, args.batch_size, f"{name}: validation")
                threshold = best_threshold(targets, scores, mode=args.threshold_mode)
                validation_metrics = evaluate_scores(targets, scores, threshold)
                del scores, targets
                train_fingerprint = train_metrics = None
                if not args.skip_train:
                    train = load_split(args.data_dir / "train_dataset.csv", labels)
                    train_metrics = evaluate_split(experiment, train, args.batch_size, threshold, f"{name}: train")
                    train_fingerprint = train.fingerprint
                if sha256_file(checkpoint_path) != checkpoint_hash:
                    raise ValueError("Checkpoint changed during evaluation; rerun with a stable checkpoint")
                results[name] = {
                    "threshold": threshold.tolist() if args.threshold_mode == "per-label" else threshold,
                    "threshold_search": {"mode": args.threshold_mode, "objective": "validation_weighted_f1", "start": 0.0, "stop": 1.0, "step": 0.01, "tie_break": "higher"},
                    "checkpoint": {
                        "path": str(checkpoint_path.relative_to(args.results_dir)), "sha256": checkpoint_hash,
                        "config": {key: experiment.checkpoint.get(key) for key in CONFIG_KEYS},
                        "max_length": experiment.checkpoint["max_length"],
                        "resolved_model_revision": getattr(experiment.model.encoder.config, "_commit_hash", None),
                    },
                    "device": str(device), "precision": "float32",
                    "data": {"train": train_fingerprint, "validation": validation.fingerprint},
                    "train": train_metrics, "validation": validation_metrics,
                }
                atomic_write_json(output_path, results)
                print(f"{name}: threshold {format_threshold(threshold)}, validation weighted F1 {validation_metrics['weighted']['f1']:.4f}", file=sys.stderr)
            finally:
                del experiment
                gc.collect()
        print_comparison(results)
        print(f"\nSaved comparison: {output_path}")
        return 0
    except Exception as error:
        print(f"Evaluation failed ({context}): {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
