#!/usr/bin/env python3
"""Prepare label-free multi-scale and cycle-consistent phase-2 artifacts."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fabio-saturn"))

from phase2_utils import (  # noqa: E402
    build_cycle_consistent_anchors,
    build_multiscale_preservation_artifacts,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase1-artifacts", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--diagnostics", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--diagnostic-batch-size", type=int, default=512)
    args = parser.parse_args()

    phase1 = np.load(args.phase1_artifacts, allow_pickle=True)
    embeddings = phase1["embeddings"].astype(np.float32)
    macrogenes = phase1["macrogenes"].astype(np.float32)
    species = phase1["species"].astype(str)
    preservation = build_multiscale_preservation_artifacts(
        embeddings, species, seed=args.seed
    )
    anchors, confidence, support, quantiles, anchor_diagnostics = (
        build_cycle_consistent_anchors(embeddings, macrogenes, species)
    )
    rng = np.random.default_rng(args.seed)
    diagnostic_indices = rng.permutation(len(embeddings))[: args.diagnostic_batch_size]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        **preservation,
        cycle_positive_indices=anchors,
        cycle_confidence=confidence,
        cycle_support=support,
        curriculum_thresholds=quantiles,
        diagnostic_indices=diagnostic_indices,
    )
    diagnostics_path = Path(args.diagnostics)
    diagnostics_path.write_text(json.dumps(anchor_diagnostics, indent=2, sort_keys=True))
    print(json.dumps(anchor_diagnostics, sort_keys=True))
    print(f"Phase-2 artifacts: {output}")


if __name__ == "__main__":
    main()
