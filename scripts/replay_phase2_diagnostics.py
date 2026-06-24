#!/usr/bin/env python3
"""Replay old and new preservation diagnostics across phase 1 and phase 2."""

import argparse
from pathlib import Path
import re
import sys

import anndata as ad
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fabio-saturn"))

from phase2_train import EXPERIMENTS  # noqa: E402
from phase2_utils import (  # noqa: E402
    embedding_shape_metrics,
    graph_preservation_metrics,
    multiscale_preservation_loss,
)


def dense(values):
    return values.toarray() if hasattr(values, "toarray") else np.asarray(values)


def saved_epochs(results_dir):
    output = {0: results_dir / "adata_pretrain.h5ad"}
    for path in results_dir.glob("adata_ep_*.h5ad"):
        match = re.search(r"adata_ep_(\d+)\.h5ad$", path.name)
        if match:
            output[int(match.group(1))] = path
    output[20] = results_dir / "final_adata.h5ad"
    return sorted((epoch, path) for epoch, path in output.items() if path.exists())


def old_topology_kl(embeddings, neighbors, targets, temperature=0.1):
    values = F.normalize(torch.as_tensor(embeddings, dtype=torch.float32), dim=1)
    neighbor_values = values[torch.as_tensor(neighbors)]
    logits = torch.einsum("bd,bkd->bk", values, neighbor_values) / temperature
    return float(
        F.kl_div(
            F.log_softmax(logits, dim=1),
            torch.as_tensor(targets, dtype=torch.float32),
            reduction="batchmean",
        )
    )


def new_preservation_loss(embeddings, teacher, phase2, batch_size=1024):
    values = torch.as_tensor(embeddings, dtype=torch.float32)
    bank = F.normalize(values, dim=1)
    teacher_values = torch.as_tensor(teacher, dtype=torch.float32)
    pairs = torch.from_numpy(phase2["preservation_pairs"]).long()
    similarities = torch.from_numpy(phase2["teacher_pair_similarities"]).float()
    losses = []
    for start in range(0, len(values), batch_size):
        indices = torch.arange(start, min(start + batch_size, len(values)))
        total, info_nce, distortion = multiscale_preservation_loss(
            F.normalize(values[indices], dim=1),
            indices,
            bank,
            teacher_values,
            pairs,
            similarities,
        )
        losses.append((len(indices), float(total), float(info_nce), float(distortion)))
    denominator = sum(count for count, *_ in losses)
    return {
        "replay_preservation_loss": sum(count * total for count, total, _, _ in losses) / denominator,
        "replay_preservation_info_nce": sum(count * value for count, _, value, _ in losses) / denominator,
        "replay_preservation_distortion": sum(count * value for count, _, _, value in losses) / denominator,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase1-root", required=True)
    parser.add_argument("--phase2-root", required=True)
    parser.add_argument("--phase1-artifacts", required=True)
    parser.add_argument("--phase2-artifacts", required=True)
    args = parser.parse_args()

    phase1_root, phase2_root = Path(args.phase1_root), Path(args.phase2_root)
    teacher = np.load(args.phase1_artifacts, allow_pickle=True)
    phase2 = np.load(args.phase2_artifacts)
    expected_names = teacher["obs_names"].astype(str)
    species = teacher["species"].astype(str)
    teacher_neighbors = {k: phase2[f"neighbors_{k}"] for k in (5, 15, 50)}
    rows = []
    for phase, root in (("phase1", phase1_root), ("phase2", phase2_root)):
        for run_dir in sorted(path for path in root.iterdir() if path.is_dir() and path.name != "shared"):
            results = run_dir / "saturn_results"
            if not results.exists():
                continue
            for epoch, path in saved_epochs(results):
                adata = ad.read_h5ad(path)
                if not np.array_equal(adata.obs_names.to_numpy().astype(str), expected_names):
                    raise ValueError(f"Cell order mismatch in {path}")
                embeddings = dense(adata.X).astype(np.float32)
                row = {"phase": phase, "run": run_dir.name, "epoch": epoch}
                row.update(graph_preservation_metrics(embeddings, species, teacher_neighbors))
                row.update(embedding_shape_metrics(embeddings))
                row.update(new_preservation_loss(embeddings, teacher["embeddings"], phase2))
                row["replay_old_top15_kl"] = old_topology_kl(
                    embeddings,
                    teacher["topology_neighbors"],
                    teacher["topology_probabilities"],
                )
                rows.append(row)
    pd.DataFrame(rows).to_csv(phase2_root / "cross_phase_diagnostics.csv", index=False)

    matrix_rows = []
    for run, values in EXPERIMENTS.items():
        matrix_rows.append({
            "run": run,
            "phase1_parent": values["parent"],
            "causal_contrast": values["causal_contrast"],
            "unchanged_factors": (
                "alignment implementation, optimizer, learning rate, batches, checkpoint, seed"
                if values["causal_contrast"]
                else "checkpoint, seed, evaluation protocol"
            ),
            "changed_factors": "; ".join(values["changed_factors"]),
        })
    pd.DataFrame(matrix_rows).to_csv(phase2_root / "experiment_matrix.csv", index=False)
    print(f"Cross-phase diagnostics: {phase2_root / 'cross_phase_diagnostics.csv'}")


if __name__ == "__main__":
    main()
