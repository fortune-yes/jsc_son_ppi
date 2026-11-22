"""Group independent paper-baseline runs without mixing native/adapted objectives."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


METRICS = ("all_prefix_rmse", "residual_rmse", "initial_abs_error",
           "training_seconds", "updates", "parameters")


def summarize(root: Path) -> list[dict]:
    root = Path(root)
    records = []
    for path in root.rglob("result.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("status") != "complete":
            continue
        config = record["config"]
        records.append({**{name: config[name] for name in
                           ("profile", "case", "method", "objective", "budget",
                            "optimizer", "sampling", "seed")}, **record["metrics"]})
    if not records:
        raise ValueError(f"No completed result.json files below {root}")
    groups = defaultdict(list)
    for record in records:
        key = tuple(record[name] for name in
                    ("profile", "case", "method", "objective", "budget", "optimizer", "sampling"))
        groups[key].append(record)
    summary = []
    for key, members in sorted(groups.items()):
        row = dict(zip(("profile", "case", "method", "objective", "budget", "optimizer", "sampling"), key))
        row["n_seeds"] = len(members)
        row["seeds"] = ",".join(str(m["seed"]) for m in sorted(members, key=lambda m: m["seed"]))
        for metric in METRICS:
            values = np.array([float(m[metric]) for m in members], dtype=np.float64)
            row[metric+"_mean"] = float(values.mean())
            row[metric+"_sd"] = float(values.std(ddof=1)) if len(values)>1 else None
        summary.append(row)
    path = root/"grouped_summary.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (root/"grouped_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    rows = summarize(args.root)
    print(f"Summarized {sum(row['n_seeds'] for row in rows)} runs into {len(rows)} cells")
