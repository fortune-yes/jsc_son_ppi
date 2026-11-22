"""Verify artifact completeness, paired budgets/data and numerical traceability."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from solver import write_json


def audit(root):
    root=Path(root);manifest=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    errors=[];missing=[];records=[];groups=defaultdict(list)
    for job in manifest["jobs"]:
        folder=root/job["directory"]
        if not (folder/"result.json").exists():missing.append(job["directory"]);continue
        r=json.loads((folder/"result.json").read_text(encoding="utf-8"));c=r["config"]
        for file in ("checkpoint.pt","predictions.npz","history.json"):
            if not (folder/file).exists():errors.append(f"{folder}: missing {file}")
        if r["source_sha256"]!=manifest["source_sha256"] or r["config_sha256"]!=job["config_sha256"]:
            errors.append(f"{folder}: provenance mismatch")
        if c["objective"]=="residual" and r["interior_labels_used"]:
            errors.append(f"{folder}: unexpected interior labels")
        a=np.load(folder/"predictions.npz")
        for key in ("predictions","references","residuals"):
            if not np.isfinite(a[key]).all():errors.append(f"{folder}: nonfinite {key}")
        rmse=float(np.sqrt(np.mean((a["predictions"]-a["references"])**2)))
        if abs(rmse-r["metrics"]["all_prefix_rmse"])>1e-12:
            errors.append(f"{folder}: metric does not match saved predictions")
        history=json.loads((folder/"history.json").read_text(encoding="utf-8"))
        selected=min(history,key=lambda x:x["validation_objective"])
        if selected["update"]!=r["metrics"]["best_update"]:
            errors.append(f"{folder}: checkpoint selector inconsistent")
        if c["budget"]=="updates" and r["metrics"]["updates"]!=c["updates"]:
            errors.append(f"{folder}: incomplete fixed update budget")
        groups[(c["case"],c["budget"])].append(r)
        records.append(dict(directory=job["directory"],rmse_recomputed=rmse,
                            best_checkpoint_at_final_update=selected["update"]==r["metrics"]["updates"]))
    for key,items in groups.items():
        if len({r["test_data_sha256"] for r in items})!=1:
            errors.append(f"{key}: methods/seeds use different test data")
        counts={r["config"]["variant"]:r["metrics"]["parameters"] for r in items}
        if "full" in counts and "matched_deterministic_branch" in counts and counts["full"]!=counts["matched_deterministic_branch"]:
            errors.append(f"{key}: parameter mismatch")
    output=dict(expected=len(manifest["jobs"]),completed=len(records),missing=missing,
        errors=errors,passed=not missing and not errors,checks=records)
    write_json(root/"audit.json",output)
    print(json.dumps({k:v for k,v in output.items() if k!="checks"},indent=2))
    if errors:raise RuntimeError("Artifact audit failed")
    return output

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);audit(p.parse_args().root)
