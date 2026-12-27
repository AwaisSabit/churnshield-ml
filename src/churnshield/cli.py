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


def cmd_predict(args) -> int:
    bundle = load_bundle(args.model)
    if args.json:
        record = json.loads(args.json)
    elif args.json_file:
        record = json.loads(Path(args.json_file).read_text(encoding="utf-8"))
    else:
        record = {
            "tenure_months": args.tenure_months,
            "monthly_charges": args.monthly_charges,
            "total_charges": args.total_charges,
            "support_tickets": args.support_tickets,
            "late_payments": args.late_payments,
            "usage_gb": args.usage_gb,
            "download_speed_mbps": args.download_speed_mbps,
            "senior_citizen": args.senior_citizen,
            "has_partner": args.has_partner,
            "has_dependents": args.has_dependents,
            "paperless_billing": args.paperless_billing,
            "contract_type": args.contract_type,
            "payment_method": args.payment_method,
            "internet_service": args.internet_service,
            "region": args.region,
        }
    print(json.dumps(predict_one(bundle, record, threshold=args.threshold), indent=2))
    return 0


def cmd_batch(args) -> int:
    bundle = load_bundle(args.model)
    frame = pd.read_csv(args.input)
    scored = predict_batch(bundle, frame, threshold=args.threshold)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(output, index=False)
    flagged = int(scored["will_churn"].sum())
    print(f"Scored {len(scored)} customers, {flagged} flagged at risk. "
          f"Wrote {output}")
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

    predict = sub.add_parser("predict", help="score one customer")
    predict.add_argument("--model", default="artifacts/churnshield_model.joblib")
    predict.add_argument("--json", help="customer record as a JSON string")
    predict.add_argument("--json-file", help="path to a JSON customer record")
    predict.add_argument("--threshold", type=float)
    predict.add_argument("--tenure-months", type=float, default=6)
    predict.add_argument("--monthly-charges", type=float, default=4500)
    predict.add_argument("--total-charges", type=float, default=27000)
    predict.add_argument("--support-tickets", type=float, default=3)
    predict.add_argument("--late-payments", type=float, default=2)
    predict.add_argument("--usage-gb", type=float, default=60)
    predict.add_argument("--download-speed-mbps", type=float, default=220)
    predict.add_argument("--senior-citizen", type=int, default=0)
    predict.add_argument("--has-partner", type=int, default=0)
    predict.add_argument("--has-dependents", type=int, default=0)
    predict.add_argument("--paperless-billing", type=int, default=1)
    predict.add_argument("--contract-type", default="month-to-month")
    predict.add_argument("--payment-method", default="cash")
    predict.add_argument("--internet-service", default="fiber")
    predict.add_argument("--region", default="central")
    predict.set_defaults(func=cmd_predict)

    batch = sub.add_parser("batch", help="score a CSV of customers")
    batch.add_argument("--model", default="artifacts/churnshield_model.joblib")
    batch.add_argument("--input", required=True)
    batch.add_argument("--output", default="artifacts/scored_customers.csv")
    batch.add_argument("--threshold", type=float)
    batch.set_defaults(func=cmd_batch)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
