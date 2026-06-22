#!/usr/bin/env python3
"""Prepare frozen label-free training data and label-aware evaluation triplets."""

import argparse
from pathlib import Path
import sys

import anndata as ad
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fabio-saturn"))

from benchmark_metrics import build_fixed_triplet_manifest  # noqa: E402
from label_free_utils import (  # noqa: E402
    build_frozen_cross_species_neighbors,
    build_within_species_knn,
    estimate_mmd_bandwidth,
    teacher_neighbor_probabilities,
)


def dense(values):
    return values.toarray() if hasattr(values, "toarray") else np.asarray(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain-adata", required=True)
    parser.add_argument("--teacher-artifacts", required=True)
    parser.add_argument("--eval-triplets", required=True)
    parser.add_argument("--neighbor-k", type=int, default=15)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    adata = ad.read_h5ad(args.pretrain_adata)
    embeddings = dense(adata.X).astype(np.float32)
    macrogenes = dense(adata.obsm["macrogenes"]).astype(np.float32)
    species = adata.obs["species"].astype(str).to_numpy()

    topology_neighbors = build_within_species_knn(
        embeddings, species, k=args.neighbor_k
    )
    topology_probabilities = teacher_neighbor_probabilities(
        embeddings, topology_neighbors, temperature=args.temperature
    )
    frozen_positives, frozen_positive_weights = build_frozen_cross_species_neighbors(
        embeddings, macrogenes, species, candidate_k=10, positives_per_anchor=3
    )
    bandwidth = estimate_mmd_bandwidth(embeddings, seed=args.seed)

    teacher_path = Path(args.teacher_artifacts)
    teacher_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        teacher_path,
        embeddings=embeddings,
        macrogenes=macrogenes,
        species=species,
        obs_names=adata.obs_names.to_numpy().astype(str),
        topology_neighbors=topology_neighbors,
        topology_probabilities=topology_probabilities,
        frozen_positives=frozen_positives,
        frozen_positive_weights=frozen_positive_weights,
        mmd_bandwidth=np.asarray(bandwidth, dtype=np.float32),
    )

    triplets = build_fixed_triplet_manifest(
        embeddings,
        adata.obs["labels"].astype(str).to_numpy(),
        species,
        seed=args.seed,
    )
    eval_path = Path(args.eval_triplets)
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        eval_path,
        anchor=triplets[0],
        positive=triplets[1],
        negative=triplets[2],
    )
    print(f"Teacher artifacts: {teacher_path}")
    print(f"Evaluation triplets: {eval_path} ({len(triplets[0])} triplets)")


if __name__ == "__main__":
    main()
