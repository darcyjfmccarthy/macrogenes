#!/usr/bin/env python3
"""Strict completeness and comparability audit for the phase-2 benchmark."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import anndata as ad
import nbformat
import numpy as np
import pandas as pd


EXPECTED = {
    "bridge_frozen": "frozen_neighbors",
    "bridge_mmd": "mmd",
    "low_mass_ot": "partial_ot",
    "fused_gw": None,
    "anchor_curriculum": "frozen_neighbors",
}
REQUIRED_RESULTS = {
    "config.json", "run_manifest.json", "batch_history.csv.gz", "epoch_history.csv",
    "metric_history.csv", "gradient_history.csv", "transport_history.csv",
    "anchor_history.csv", "events.jsonl", "evaluation_history.csv", "final_model.pt",
    "final_adata.h5ad", "adata_pretrain.h5ad", "adata_ep_5.h5ad", "adata_ep_10.h5ad",
    "adata_ep_15.h5ad", "adata_ep_20.h5ad",
}
BRIDGE_KEYS = ("seed", "batch_size", "metric_lr", "epochs", "model_dim", "hidden_dim")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_finite(frame, name):
    numeric = frame.select_dtypes(include=[np.number])
    for column in numeric:
        values = numeric[column].dropna().to_numpy()
        assert np.isfinite(values).all(), f"{name}.{column} contains non-finite values"


def dense(values):
    return values.toarray() if hasattr(values, "toarray") else np.asarray(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase1-root", required=True)
    parser.add_argument("--phase2-root", required=True)
    parser.add_argument("--skip-notebook", action="store_true")
    args = parser.parse_args()
    phase1_root, phase2_root = Path(args.phase1_root), Path(args.phase2_root)
    actual = {path.name for path in phase2_root.iterdir() if path.is_dir() and path.name != "shared"}
    assert actual == set(EXPECTED), f"Expected exactly five trials, found {sorted(actual)}"

    reference = ad.read_h5ad(phase1_root / "baseline/saturn_results/adata_pretrain.h5ad")
    reference_x = dense(reference.X)
    checkpoint_hashes, teacher_hashes, phase2_hashes = set(), set(), set()
    report = {"runs": {}, "passed": True}
    for run, parent in EXPECTED.items():
        run_dir = phase2_root / run
        results = run_dir / "saturn_results"
        assert (run_dir / "run.log").stat().st_size > 0
        missing = sorted(name for name in REQUIRED_RESULTS if not (results / name).exists())
        assert not missing, f"{run} missing {missing}"

        manifest = json.loads((results / "run_manifest.json").read_text())
        config = json.loads((results / "config.json").read_text())
        assert manifest["phase1_parent"] == parent
        assert manifest["objective"] == run == config["finetune_objective"]
        assert manifest.get("completed_at") and manifest.get("final_model_sha256")
        assert manifest["final_model_sha256"] == sha256(results / "final_model.pt")
        checkpoint_hashes.add(manifest["pretrain_checkpoint_sha256"])
        teacher_hashes.add(manifest["phase1_teacher_artifacts_sha256"])
        phase2_hashes.add(manifest["phase2_artifacts_sha256"])

        epoch = pd.read_csv(results / "epoch_history.csv")
        batches = pd.read_csv(results / "batch_history.csv.gz")
        gradients = pd.read_csv(results / "gradient_history.csv")
        evaluation = pd.read_csv(results / "evaluation_history.csv")
        events = [json.loads(line) for line in (results / "events.jsonl").read_text().splitlines()]
        assert epoch.epoch.tolist() == list(range(1, 21))
        assert gradients.epoch.tolist() == list(range(1, 21))
        assert set(evaluation.epoch) == {0, 5, 10, 15, 20} and len(evaluation) == 5
        expected_batches = math.ceil(manifest["total_cell_count"] / int(config["batch_size"])) * 20
        assert len(batches) == expected_batches, (run, len(batches), expected_batches)
        assert set(batches.objective) == {run}
        assert (epoch.constraint_target == 0.70).all()
        assert np.allclose(
            epoch.constraint_violation,
            np.maximum(0, 0.70 - epoch.teacher_top15_recall_at_50),
        )
        assert sum(event["event"] == "constraint_violation" for event in events) == int(
            (epoch.constraint_violation > 0).sum()
        )
        for name, frame in (("epoch", epoch), ("batch", batches), ("gradient", gradients), ("evaluation", evaluation)):
            assert_finite(frame, f"{run}.{name}")

        phase2_pretrain = ad.read_h5ad(results / "adata_pretrain.h5ad")
        assert np.array_equal(reference.obs_names, phase2_pretrain.obs_names)
        assert np.array_equal(reference_x, dense(phase2_pretrain.X)), f"{run} epoch 0 is not bit-identical"

        if run in {"bridge_frozen", "bridge_mmd"}:
            parent_config = json.loads(
                (phase1_root / parent / "saturn_results/config.json").read_text()
            )
            for key in BRIDGE_KEYS:
                assert config[key] == parent_config[key], f"{run} changed bridge factor {key}"
            assert config["pretrain_checkpoint_sha256"] == parent_config["pretrain_checkpoint_sha256"]
            assert config["teacher_artifacts_sha256"] == parent_config["teacher_artifacts_sha256"]

        transport = pd.read_csv(results / "transport_history.csv")
        anchors = pd.read_csv(results / "anchor_history.csv")
        if run in {"low_mass_ot", "fused_gw"}:
            assert len(transport) > 0 and np.allclose(transport.requested_mass, 0.3)
            assert np.allclose(transport.realized_mass, 0.3, atol=1e-4)
            assert_finite(transport, f"{run}.transport")
        else:
            assert len(transport) == 0
        if run in {"bridge_frozen", "anchor_curriculum"}:
            assert len(anchors) > 0
        else:
            assert len(anchors) == 0
        report["runs"][run] = {
            "batches": len(batches), "events": len(events),
            "final_recall_at_50": float(epoch.iloc[-1].teacher_top15_recall_at_50),
        }

    assert len(checkpoint_hashes) == len(teacher_hashes) == len(phase2_hashes) == 1
    replay = pd.read_csv(phase2_root / "cross_phase_diagnostics.csv")
    assert len(replay) == 55
    assert set(replay.epoch) == {0, 5, 10, 15, 20}
    assert replay.groupby(["phase", "run"]).size().eq(5).all()
    assert_finite(replay, "cross_phase_diagnostics")
    matrix = pd.read_csv(phase2_root / "experiment_matrix.csv")
    assert set(matrix.run) == set(EXPECTED) and len(matrix) == 5

    if not args.skip_notebook:
        notebook_audit = json.loads((phase2_root / "notebook_append_audit.json").read_text())
        assert notebook_audit["existing_cells_unchanged"] is True
        assert notebook_audit["appended_cell_count"] == 6
        notebook = nbformat.read("notebooks/label_agnostic_benchmark.ipynb", as_version=4)
        assert len(notebook.cells) == notebook_audit["original_cell_count"] + 6
        assert (phase2_root / "summary_phase2.csv").exists()
        assert (phase2_root / "summary_all.csv").exists()
    (phase2_root / "audit_report.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
