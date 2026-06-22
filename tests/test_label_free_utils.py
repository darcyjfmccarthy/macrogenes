from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fabio-saturn"))

from benchmark_metrics import embedding_benchmark_metrics, fixed_triplet_margin_loss
from data.multi_species_data import (
    ExperimentDatasetMultiLabelFree,
    label_free_multi_species_collate_fn,
)
from label_free_utils import (
    build_frozen_cross_species_neighbors,
    build_within_species_knn,
    multi_species_mmd,
    online_cross_species_mnn_loss,
    partial_ot_alignment_loss,
    partial_sinkhorn,
)


def test_label_free_dataset_has_no_label_storage_or_batch_fields():
    data = {"a": torch.randn(3, 4), "b": torch.randn(2, 4)}
    dataset = ExperimentDatasetMultiLabelFree(data)
    assert not hasattr(dataset, "ys")
    assert not hasattr(dataset, "ref_labels")
    batch = label_free_multi_species_collate_fn([dataset[i] for i in range(len(dataset))])
    assert set(batch) == {"a", "b"}
    assert all(len(value) == 2 for value in batch.values())


def test_label_permutation_cannot_change_a_label_free_update():
    torch.manual_seed(7)
    values = torch.randn(8, 5)
    species = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    external_labels_a = torch.arange(8)
    external_labels_b = external_labels_a.flip(0)

    def update(state, ignored_labels):
        model = torch.nn.Linear(5, 3, bias=False)
        model.load_state_dict(state)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        embeddings = model(values)
        loss = multi_species_mmd(embeddings, species, 1.0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return model.weight.detach().clone()

    initial = torch.nn.Linear(5, 3, bias=False).state_dict()
    assert torch.equal(update(initial, external_labels_a), update(initial, external_labels_b))


def test_global_neighbor_builders_return_valid_cross_and_within_indices():
    embeddings = np.asarray(
        [[1, 0], [0.9, 0.1], [-1, 0], [-0.9, 0.1]], dtype=np.float32
    )
    species = np.asarray(["a", "a", "b", "b"])
    within = build_within_species_knn(embeddings, species, k=1)
    assert within[:, 0].tolist() == [1, 0, 3, 2]
    positives, weights = build_frozen_cross_species_neighbors(
        embeddings, embeddings, species, candidate_k=2, positives_per_anchor=1
    )
    for anchor, positive in enumerate(positives[:, 0]):
        assert positive >= 0
        assert species[anchor] != species[positive]
        assert weights[anchor, 0] == 1.0


def test_objectives_have_finite_gradients():
    torch.manual_seed(3)
    embeddings = torch.randn(12, 6, requires_grad=True)
    species = torch.tensor([0] * 6 + [1] * 6)
    teacher = torch.randn(12, 6)
    macrogenes = torch.randn(12, 4)
    mnn_loss, _ = online_cross_species_mnn_loss(embeddings, species)
    mmd_loss = multi_species_mmd(embeddings, species, 1.0)
    ot_loss = partial_ot_alignment_loss(
        embeddings, teacher, macrogenes, species, iterations=10
    )
    total = mnn_loss + mmd_loss + ot_loss
    total.backward()
    assert torch.isfinite(total)
    assert torch.all(torch.isfinite(embeddings.grad))


def test_partial_sinkhorn_has_requested_mass_and_capped_marginals():
    cost = torch.tensor([[0.0, 1.0, 2.0], [1.0, 0.0, 1.0]])
    plan = partial_sinkhorn(cost, transported_mass=0.8, iterations=100)
    assert torch.isclose(plan.sum(), torch.tensor(0.8), atol=1e-5)
    assert torch.all(plan.sum(1) <= 0.5 + 1e-4)
    assert torch.all(plan.sum(0) <= 1.0 / 3.0 + 1e-4)


def test_metrics_and_fixed_loss_on_separated_toy_embedding():
    embeddings = np.asarray(
        [[1, 0], [0.99, 0.01], [-1, 0], [-0.99, 0.01]], dtype=np.float32
    )
    species = np.asarray(["a", "b", "a", "b"])
    labels = np.asarray(["x", "x", "y", "y"])
    metrics = embedding_benchmark_metrics(embeddings, species, labels, k=1)
    assert metrics["species_mixing_fraction"] == 1.0
    assert metrics["label_same_neighbor_fraction"] == 1.0
    triplets = (
        np.asarray([0, 2]),
        np.asarray([1, 3]),
        np.asarray([2, 0]),
    )
    assert fixed_triplet_margin_loss(embeddings, triplets) == 0.0


if __name__ == "__main__":
    tests = [
        value
        for name, value in sorted(globals().items())
        if name.startswith("test_") and callable(value)
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"{len(tests)} tests passed")
