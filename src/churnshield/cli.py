"""Command line interface: generate-data, train, predict and batch."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from .config import DEFAULT_CONFIG
from .data import generate_synthetic, load_csv
from .logging_setup import get_logger
from .predict import load_bundle, predict_batch, predict_one
from .train import train_and_save

logger = get_logger(__name__)


def _config_from_args(args):
    config = DEFAULT_CONFIG
    if getattr(args, "artifacts_dir", None):
        config = replace(config, artifacts_dir=Path(args.artifacts_dir))
    if getattr(args, "seed", None) is not None:
        config = replace(config, random_state=args.seed)
    if getattr(args, "samples", None) is not None:
        config = replace(config, n_samples=args.samples)
    if getattr(args, "threshold", None) is not None:
        config = replace(config, threshold=args.threshold)
    return config.validate()


def cmd_generate_data(args) -> int:
    frame = generate_synthetic(args.samples, args.seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(f"Wrote {len(frame)} synthetic rows to {output} "
          f"(churn rate {frame['churn'].mean():.3f})")
    return 0


def cmd_train(args) -> int:
    config = _config_from_args(args)
    frame = load_csv(args.data) if args.data else None
    source = f"CSV file {args.data}" if args.data else None
    result = train_and_save(config, frame=frame, data_source=source)
    report = result["report"]
    print(f"Selected model: {report['best_model']}")
    for name, metrics in report["models"].items():
        print(f"  {name}: accuracy={metrics['accuracy']:.4f} "
              f"precision={metrics['precision']:.4f} recall={metrics['recall']:.4f} "
              f"f1={metrics['f1']:.4f} roc_auc={metrics['roc_auc']:.4f}")
    print(f"Model saved to {result['paths']['model']}")
    print(f"Report written to {result['paths']['report_md']}")
    return 0



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="churnshield",
        description="Customer churn prediction with honest held-out evaluation.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate-data", help="write synthetic customer data to CSV")
    gen.add_argument("--output", default="artifacts/customers.csv")
    gen.add_argument("--samples", type=int, default=6000)
    gen.add_argument("--seed", type=int, default=42)
    gen.set_defaults(func=cmd_generate_data)

    train = sub.add_parser("train", help="train, compare and save the best model")
    train.add_argument("--data", help="CSV with the customer schema (default: synthetic)")
    train.add_argument("--samples", type=int, help="synthetic rows to generate")
    train.add_argument("--seed", type=int)
    train.add_argument("--threshold", type=float)
    train.add_argument("--artifacts-dir", default="artifacts")
    train.set_defaults(func=cmd_train)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
