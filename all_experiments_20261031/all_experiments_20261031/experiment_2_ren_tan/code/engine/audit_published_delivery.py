"""Audit every expected run and optionally replay each saved model."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from infer_published_baselines import load_model, test_paths, predict
from run_published_baselines import _source_hash


def audit(root: Path, replay: bool = True, allow_partial: bool = False):
    manifest = json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    if manifest["source_sha256"] != _source_hash():
        raise ValueError("Current training source differs from manifest")
    checked, missing, failures = [], [], []
    for config in manifest["jobs"]:
        directory = root/config["case"]/config["method"]/config["objective"]/config["budget"]/f"seed_{config['seed']}"
        result_path = directory/"result.json"
        if not result_path.exists():
            missing.append(str(directory.relative_to(root))); continue
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
            assert result["config"] == config, "config mismatch"
            assert result["source_sha256"] == manifest["source_sha256"], "source mismatch"
            assert not result["interior_reference_labels_used"], "reference leakage"
            if config["budget"] == "updates":
                assert result["metrics"]["updates"] == config["updates"], "incomplete update budget"
            with np.load(directory/"predictions.npz") as data:
                predictions, references, residuals = (data[key] for key in
                    ("predictions", "references", "residuals"))
                assert predictions.shape == (config["test_size"], config["steps"]+1)
                assert all(np.isfinite(a).all() for a in (predictions, references, residuals))
                error = float(np.sqrt(np.mean((predictions-references)**2)))
                assert abs(error-result["metrics"]["all_prefix_rmse"]) < 1e-12
                residual_error = float(np.sqrt(np.mean(residuals**2)))
                assert abs(residual_error-result["metrics"]["residual_rmse"]) < 1e-12
                record = dict(directory=str(directory.relative_to(root)), rmse=error)
                if replay:
                    ev, saved_config = load_model(directory/"checkpoint.pt")
                    paths = test_paths(saved_config)
                    assert hashlib.sha256(paths.tobytes()).hexdigest() == result["test_data_sha256"]
                    values = predict(ev, paths, saved_config.batch)
                    difference = float(np.max(np.abs(values-predictions)))
                    assert difference < 1e-10, f"checkpoint replay difference {difference}"
                    record["replay_max_abs_difference"] = difference
                    record["replayed_paths"] = len(paths)
                    record["replayed_time_nodes"] = paths.shape[1]
                checked.append(record)
        except Exception as exc:
            failures.append(dict(directory=str(directory.relative_to(root)), error=repr(exc)))
    report = dict(expected=len(manifest["jobs"]), completed=len(checked), missing=missing,
                  failures=failures, checkpoint_replay=replay, checked=checked)
    (root/"audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k != "checked"}, indent=2))
    if failures or (missing and not allow_partial):
        raise RuntimeError("Delivery audit did not pass")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--no-replay", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    audit(args.root, not args.no_replay, args.allow_partial)
