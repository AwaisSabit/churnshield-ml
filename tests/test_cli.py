import json

import pandas as pd

from churnshield.cli import main
from churnshield.schema import FEATURE_COLUMNS


def test_generate_data_command(tmp_path, capsys):
    output = tmp_path / "customers.csv"
    assert main(["generate-data", "--output", str(output), "--samples", "300"]) == 0
    assert len(pd.read_csv(output)) == 300
    assert "synthetic" in capsys.readouterr().out


def test_train_command(tmp_path, capsys):
    assert main(["train", "--samples", "1200", "--artifacts-dir", str(tmp_path)]) == 0
    assert (tmp_path / "churnshield_model.joblib").exists()
    out = capsys.readouterr().out
    assert "Selected model" in out
    assert "roc_auc" in out


def test_predict_command_with_json(tmp_path, customer, capsys):
    main(["train", "--samples", "1200", "--artifacts-dir", str(tmp_path)])
    capsys.readouterr()
    model = str(tmp_path / "churnshield_model.joblib")
    assert main(["predict", "--model", model, "--json", json.dumps(customer)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert 0.0 <= result["churn_probability"] <= 1.0


def test_predict_command_with_flags(tmp_path, capsys):
    main(["train", "--samples", "1200", "--artifacts-dir", str(tmp_path)])
    capsys.readouterr()
    model = str(tmp_path / "churnshield_model.joblib")
    assert main(["predict", "--model", model, "--tenure-months", "3",
                 "--contract-type", "month-to-month"]) == 0
    assert "risk_band" in capsys.readouterr().out


def test_predict_command_invalid_json_record(tmp_path, customer, capsys):
    main(["train", "--samples", "1200", "--artifacts-dir", str(tmp_path)])
    capsys.readouterr()
    customer["region"] = "moon"
    model = str(tmp_path / "churnshield_model.joblib")
    assert main(["predict", "--model", model, "--json", json.dumps(customer)]) == 2
    assert "error" in capsys.readouterr().err


def test_predict_missing_model_returns_error(tmp_path, capsys):
    assert main(["predict", "--model", str(tmp_path / "none.joblib")]) == 2
    assert "error" in capsys.readouterr().err


def test_batch_command(tmp_path, frame, capsys):
    main(["train", "--samples", "1200", "--artifacts-dir", str(tmp_path)])
    capsys.readouterr()
    source = tmp_path / "input.csv"
    frame[FEATURE_COLUMNS].head(15).to_csv(source, index=False)
    output = tmp_path / "scored.csv"
    model = str(tmp_path / "churnshield_model.joblib")
    assert main(["batch", "--model", model, "--input", str(source),
                 "--output", str(output)]) == 0
    scored = pd.read_csv(output)
    assert len(scored) == 15
    assert "churn_probability" in scored.columns
