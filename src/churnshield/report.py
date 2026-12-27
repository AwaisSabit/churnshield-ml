"""Evaluation report generation as JSON and Markdown."""

import json
from pathlib import Path


def _fmt(value) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def report_to_markdown(report: dict) -> str:
    lines = [
        "# ChurnShield evaluation report",
        "",
        f"- Data: {report['data_source']}",
        f"- Rows: {report['n_rows']} (train {report['n_train']}, held-out test {report['n_test']})",
        f"- Held-out churn rate: {report['test_positive_rate']:.4f}",
        f"- Decision threshold: {report['threshold']}",
        f"- Selected model: **{report['best_model']}** (highest held-out ROC-AUC)",
        "",
        "## Held-out metrics",
        "",
        "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |",
        "|---|---|---|---|---|---|",
    ]
    for name, metrics in report["models"].items():
        lines.append(
            f"| {name} | {_fmt(metrics['accuracy'])} | {_fmt(metrics['precision'])} "
            f"| {_fmt(metrics['recall'])} | {_fmt(metrics['f1'])} | {_fmt(metrics['roc_auc'])} |"
        )
    lines += ["", "## Confusion matrices (held-out)", ""]
    for name, metrics in report["models"].items():
        cm = metrics["confusion_matrix"]
        lines.append(
            f"- {name}: TN={cm['true_negative']} FP={cm['false_positive']} "
            f"FN={cm['false_negative']} TP={cm['true_positive']}"
        )
    lines += [
        "",
        f"## Threshold analysis ({report['best_model']})",
        "",
        "| Threshold | Accuracy | Precision | Recall | F1 | Flagged |",
        "|---|---|---|---|---|---|",
    ]
    for row in report["threshold_analysis"]:
        lines.append(
            f"| {row['threshold']:.2f} | {_fmt(row['accuracy'])} | {_fmt(row['precision'])} "
            f"| {_fmt(row['recall'])} | {_fmt(row['f1'])} | {row['flagged']} |"
        )
    lines += ["", "## Strongest features (selected model)", ""]
    for item in report["feature_importance"]:
        key = "importance" if "importance" in item else "coefficient"
        lines.append(f"- {item['feature']}: {item[key]:.4f}")
    lines.append("")
    return "\n".join(lines)


def write_report(report: dict, json_path, md_path) -> tuple:
    json_path, md_path = Path(json_path), Path(md_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(report_to_markdown(report), encoding="utf-8")
    return json_path, md_path
