#!/usr/bin/env python3
"""One synthetic CPU epoch through the strict label-free training interface."""

from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fabio-saturn"))

from data.multi_species_data import (  # noqa: E402
    ExperimentDatasetMultiLabelFree,
    label_free_multi_species_collate_fn,
)
from label_free_utils import (  # noqa: E402
    build_within_species_knn,
    embed_label_free_dataset,
    frozen_topology_loss,
    online_cross_species_mnn_loss,
    teacher_neighbor_probabilities,
)


def main():
    torch.manual_seed(0)
    data = {name: torch.randn(12, 8) for name in ("a", "b", "c", "d")}
    dataset = ExperimentDatasetMultiLabelFree(data)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=24,
        shuffle=True,
        collate_fn=label_free_multi_species_collate_fn,
        generator=torch.Generator().manual_seed(0),
    )
    class SmokeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.network = torch.nn.Sequential(
                torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 6)
            )

        def forward(self, values, species=None):
            return self.network(values)

    model = SmokeModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    teacher = embed_label_free_dataset(model, dataset, "cpu")
    species = np.concatenate([[name] * 12 for name in dataset.species])
    neighbors = torch.from_numpy(build_within_species_knn(teacher.numpy(), species, k=3))
    probabilities = torch.from_numpy(
        teacher_neighbor_probabilities(teacher.numpy(), neighbors.numpy())
    )
    bank = teacher.clone()

    losses = []
    for batch in loader:
        embedding_parts = []
        species_parts = []
        index_parts = []
        for code, (name, (values, indices)) in enumerate(batch.items()):
            embedding_parts.append(F.normalize(model(values), dim=1))
            species_parts.append(torch.full((len(values),), code))
            index_parts.append(indices)
        embeddings = torch.cat(embedding_parts)
        species_codes = torch.cat(species_parts)
        indices = torch.cat(index_parts)
        alignment, _ = online_cross_species_mnn_loss(embeddings, species_codes)
        topology = frozen_topology_loss(
            embeddings, indices, bank, neighbors, probabilities, temperature=0.1
        )
        loss = alignment + 0.1 * topology
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    assert losses and np.all(np.isfinite(losses))
    print(f"CPU smoke epoch passed: {len(losses)} batches, mean loss {np.mean(losses):.6f}")


if __name__ == "__main__":
    main()
