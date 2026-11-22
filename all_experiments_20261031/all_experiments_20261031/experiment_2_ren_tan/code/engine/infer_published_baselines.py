"""Reload trained paper baselines for raw paths or the reproducible test split."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
from common import Standardization
from problems import make_splits
from published_baselines import build_paper_model
from run_published_baselines import Experiment, PaperEvaluator


def load_model(checkpoint: Path):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = Experiment(**state["config"])
    torch.set_num_threads(config.threads)
    model = build_paper_model(config.method, hidden=config.hidden, width=config.width,
        depth=config.signature_depth or None, segment_length=config.segment_length,
        ode_steps=config.ode_steps).to(dtype=getattr(torch, config.dtype))
    model.load_state_dict(state["model"])
    model.eval()
    raw = state["standardization"]
    stats = Standardization(np.array(raw["feature_mean"]).reshape(1,1,3),
        np.array(raw["feature_std"]).reshape(1,1,3), raw["target_mean"], raw["target_std"])
    solver_config = config.solver_config()
    solver_config.device = "cpu"
    return PaperEvaluator(model, solver_config, stats), config


def test_paths(config):
    return make_splits(config.case, (config.train_size, config.validation_size,
        config.test_size), config.steps, config.data_seed)["test"]


@torch.no_grad()
def predict(ev, paths: np.ndarray, batch: int):
    if paths.ndim != 3 or paths.shape[-1] != 3 or paths.shape[1] < 1:
        raise ValueError("Expected raw physical (batch, time_nodes, 3) path array")
    if not np.isfinite(paths).all():
        raise ValueError("Nonfinite input paths")
    values = [ev.all_values(ev.tensor(paths[start:start+batch]), 1, None).cpu().numpy()
              for start in range(0, len(paths), batch)]
    return np.concatenate(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--paths", type=Path)
    group.add_argument("--test-split", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ev, config = load_model(args.checkpoint)
    paths = np.load(args.paths) if args.paths else test_paths(config)
    values = predict(ev, paths, config.batch)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, values)
    print(f"Saved predictions with shape {values.shape} to {args.output}")


if __name__ == "__main__":
    main()
