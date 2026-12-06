from __future__ import annotations

import argparse
import json

from .core import build_manifest, build_pairs, create_mapping, evaluate, full_pairs, split_pairs, tune_threshold


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="claimmatch", description="Auditable Chinese historical-claim matching pipeline")
    sub = root.add_subparsers(dest="command", required=True)

    command = sub.add_parser("build-pairs")
    command.add_argument("--run1", required=True); command.add_argument("--run2", required=True); command.add_argument("--output-dir", required=True)
    command.add_argument("--negatives-per-positive", type=int, default=2); command.add_argument("--force", action="store_true")

    command = sub.add_parser("split")
    command.add_argument("--pairs", required=True); command.add_argument("--output-dir", required=True); command.add_argument("--seed", type=int, default=20261026)
    command.add_argument("--train-papers", type=int); command.add_argument("--val-papers", type=int); command.add_argument("--test-papers", type=int); command.add_argument("--force", action="store_true")

    command = sub.add_parser("predict")
    command.add_argument("--model", required=True); command.add_argument("--revision"); command.add_argument("--input", required=True); command.add_argument("--output", required=True)
    command.add_argument("--batch-size", type=int, default=128); command.add_argument("--max-length", type=int, default=512); command.add_argument("--symmetric", action="store_true")

    command = sub.add_parser("train")
    command.add_argument("--model", required=True); command.add_argument("--revision"); command.add_argument("--train", required=True); command.add_argument("--validation", required=True); command.add_argument("--output-dir", required=True)
    command.add_argument("--epochs", type=int, default=3); command.add_argument("--batch-size", type=int, default=8); command.add_argument("--grad-accum", type=int, default=16); command.add_argument("--learning-rate", type=float, default=2e-5); command.add_argument("--max-length", type=int, default=512); command.add_argument("--seed", type=int, default=20261026)

    command = sub.add_parser("tune-threshold")
    command.add_argument("--predictions", required=True); command.add_argument("--output", required=True); command.add_argument("--metric", default="f1", choices=["f1", "mcc", "balanced_accuracy"])

    command = sub.add_parser("evaluate")
    command.add_argument("--predictions", required=True); command.add_argument("--threshold", required=True); command.add_argument("--output", required=True); command.add_argument("--freeze", action="store_true")

    command = sub.add_parser("full-pairs")
    command.add_argument("--human", required=True); command.add_argument("--generated", required=True); command.add_argument("--output", required=True)

    command = sub.add_parser("map")
    command.add_argument("--predictions", required=True); command.add_argument("--threshold", required=True); command.add_argument("--output-dir", required=True)

    command = sub.add_parser("manifest")
    command.add_argument("--root", required=True); command.add_argument("--output", required=True)

    command = sub.add_parser("import-fdu-dir")
    command.add_argument("--root", required=True); command.add_argument("--output", required=True)
    command.add_argument("--group", default="all", choices=["A", "B", "C", "all"]); command.add_argument("--force", action="store_true")

    command = sub.add_parser("import-fdu-git")
    command.add_argument("--repo", required=True); command.add_argument("--revision", required=True); command.add_argument("--output", required=True)
    command.add_argument("--group", default="A", choices=["A", "B", "C", "all"]); command.add_argument("--force", action="store_true")

    command = sub.add_parser("audit-runs")
    command.add_argument("--run1", required=True); command.add_argument("--run2", required=True); command.add_argument("--output", required=True)
    return root


def main() -> None:
    args = parser().parse_args()
    if args.command == "build-pairs":
        result = build_pairs(args.run1, args.run2, args.output_dir, args.negatives_per_positive, args.force)
    elif args.command == "split":
        result = split_pairs(args.pairs, args.output_dir, args.seed, args.train_papers, args.val_papers, args.test_papers, args.force)
    elif args.command == "predict":
        from .modeling import predict
        result = predict(args.model, args.revision, args.input, args.output, args.batch_size, args.max_length, args.symmetric)
    elif args.command == "train":
        from .modeling import train
        result = train(args.model, args.revision, args.train, args.validation, args.output_dir, args.epochs, args.batch_size, args.grad_accum, args.learning_rate, args.max_length, args.seed)
    elif args.command == "tune-threshold":
        result = tune_threshold(args.predictions, args.output, args.metric)
    elif args.command == "evaluate":
        result = evaluate(args.predictions, args.threshold, args.output, args.freeze)
    elif args.command == "full-pairs":
        result = full_pairs(args.human, args.generated, args.output)
    elif args.command == "map":
        result = create_mapping(args.predictions, args.threshold, args.output_dir)
    elif args.command == "manifest":
        result = build_manifest(args.root, args.output)
    elif args.command == "import-fdu-dir":
        from .fdu_adapter import import_fdu_directory
        result = import_fdu_directory(args.root, args.output, args.group, args.force)
    elif args.command == "import-fdu-git":
        from .fdu_adapter import import_fdu_git
        result = import_fdu_git(args.repo, args.revision, args.output, args.group, args.force)
    elif args.command == "audit-runs":
        from .fdu_adapter import audit_runs
        result = audit_runs(args.run1, args.run2, args.output)
    else:
        raise AssertionError(args.command)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))

