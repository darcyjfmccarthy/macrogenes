#!/usr/bin/env python3
"""Run one complete synthetic CPU epoch for all five phase-2 objectives."""

from pathlib import Path
from types import SimpleNamespace
import json
import sys
import tempfile

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fabio-saturn"))

from data.multi_species_data import ExperimentDatasetMultiLabelFree, label_free_multi_species_collate_fn  # noqa: E402
from label_free_utils import embed_label_free_dataset  # noqa: E402
from phase2_train import run_phase2_finetuning  # noqa: E402
from phase2_utils import PHASE2_OBJECTIVES, build_multiscale_preservation_artifacts  # noqa: E402


class SmokeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.network = torch.nn.Sequential(
            torch.nn.Linear(8, 12), torch.nn.ReLU(), torch.nn.Linear(12, 6)
        )

    def forward(self, values, species=None):
        return self.network(values)


def main():
    torch.manual_seed(0)
    species_names = ["a", "b", "c", "d"]
    data = {name: torch.randn(12, 8) for name in species_names}
    dataset = ExperimentDatasetMultiLabelFree(data)
    species = np.repeat(species_names, 12)
    base_model = SmokeModel()
    teacher = embed_label_free_dataset(base_model, dataset, "cpu").numpy()
    artifacts = build_multiscale_preservation_artifacts(teacher, species, seed=0)
    global_indices = np.arange(48)
    frozen = np.stack([(global_indices + 12 * offset) % 48 for offset in (1, 2, 3)], axis=1)
    phase1 = {
        "embeddings": teacher,
        "macrogenes": np.concatenate([data[name].numpy() for name in species_names]),
        "species": species,
        "frozen_positives": frozen,
        "frozen_positive_weights": np.full((48, 3), 1 / 3, dtype=np.float32),
        "mmd_bandwidth": np.asarray(1.0, dtype=np.float32),
    }
    phase2 = {
        **artifacts,
        "cycle_positive_indices": frozen,
        "cycle_confidence": np.tile(np.asarray([0.9, 0.8, 0.7], dtype=np.float32), (48, 1)),
        "cycle_support": np.ones((48, 3), dtype=np.float32),
        "curriculum_thresholds": np.asarray([0.9, 0.8, 0.7, 0.7], dtype=np.float32),
        "diagnostic_indices": global_indices,
    }

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        phase2_path = root / "phase2.npz"
        np.savez_compressed(phase2_path, **phase2)
        anchor_path = root / "anchors.json"
        anchor_path.write_text(json.dumps({"fallback_used": False}))
        checkpoint = root / "checkpoint.pt"
        torch.save(base_model.state_dict(), checkpoint)
        teacher_path = root / "teacher.npz"
        np.savez_compressed(teacher_path, embeddings=teacher)
        centroids = root / "centroids.pkl"
        centroids.write_bytes(b"smoke")

        for objective in sorted(PHASE2_OBJECTIVES):
            model = SmokeModel()
            model.load_state_dict(base_model.state_dict())
            loader = torch.utils.data.DataLoader(
                dataset, batch_size=24, shuffle=True,
                collate_fn=label_free_multi_species_collate_fn,
                generator=torch.Generator().manual_seed(0),
            )
            metric_dir = root / objective / "saturn_results"
            metric_dir.mkdir(parents=True)
            args = SimpleNamespace(
                finetune_objective=objective, phase2_artifacts_path=str(phase2_path),
                anchor_diagnostics_path=str(anchor_path), metric_lr=1e-3,
                batch_size=24, epochs=1, polling_freq=1, seed=0,
                ot_epsilon=0.05, ot_iterations=10,
                pretrain_model_path=str(checkpoint), teacher_artifacts_path=str(teacher_path),
                centroids_init_path=str(centroids),
            )

            def save_placeholder(path):
                Path(path).write_text("cpu smoke")

            run_phase2_finetuning(
                args, model, dataset, loader, "cpu", species_names, metric_dir,
                phase1, save_placeholder,
            )
            assert (metric_dir / "epoch_history.csv").exists()
            print(f"PASS one-epoch CPU smoke: {objective}")


if __name__ == "__main__":
    main()
