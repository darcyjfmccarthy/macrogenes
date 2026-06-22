#!/usr/bin/env python3
"""Evaluate all saved epochs for one SATURN benchmark run."""

import argparse
import json
from pathlib import Path
import re
import sys

import anndata as ad
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fabio-saturn"))

from benchmark_metrics import (  # noqa: E402
    embedding_benchmark_metrics,
    fixed_triplet_margin_loss,
)


def dense(values):
    return values.toarray() if hasattr(values, "toarray") else np.asarray(values)


def epoch_files(results_dir, final_epoch):
    files = {0: results_dir / "adata_pretrain.h5ad"}
    for path in results_dir.glob("adata_ep_*.h5ad"):
        match = re.search(r"adata_ep_(\d+)\.h5ad$", path.name)
        if match:
            files[int(match.group(1))] = path
    files[final_epoch] = results_dir / "final_adata.h5ad"
    return [(epoch, path) for epoch, path in sorted(files.items()) if path.exists()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--teacher-artifacts", required=True)
    parser.add_argument("--eval-triplets", required=True)
    parser.add_argument("--neighbor-k", type=int, default=15)
    parser.add_argument("--final-epoch", type=int, default=20)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    results_dir = run_dir / "saturn_results"
    teacher = np.load(args.teacher_artifacts)
    triplet_data = np.load(args.eval_triplets)
    triplets = tuple(triplet_data[key] for key in ("anchor", "positive", "negative"))
    expected_names = teacher["obs_names"].astype(str)

    config_path = results_dir / "config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    objective = config.get("finetune_objective", "labeled")
    rows = []
    for epoch, path in epoch_files(results_dir, args.final_epoch):
        adata = ad.read_h5ad(path)
        if not np.array_equal(adata.obs_names.to_numpy().astype(str), expected_names):
            raise ValueError(f"Cell order differs from teacher artifacts in {path}")
        embeddings = dense(adata.X)
        row = {
            "run": run_dir.name,
            "objective": objective,
            "epoch": epoch,
            "eval_triplet_margin_loss": fixed_triplet_margin_loss(
                embeddings, triplets
            ),
        }
        row.update(
            embedding_benchmark_metrics(
                embeddings,
                adata.obs["species"].astype(str).to_numpy(),
                adata.obs["labels2"].astype(str).to_numpy(),
                k=args.neighbor_k,
                frozen_neighbors=teacher["topology_neighbors"],
            )
        )
        rows.append(row)

    output = results_dir / "evaluation_history.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Evaluation history: {output}")


if __name__ == "__main__":
    main()
