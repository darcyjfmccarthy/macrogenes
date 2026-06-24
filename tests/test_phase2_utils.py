from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fabio-saturn"))

from label_free_utils import frozen_neighbor_attraction_loss, multi_species_mmd  # noqa: E402
from phase2_utils import (  # noqa: E402
    build_cycle_consistent_anchors,
    build_multiscale_preservation_artifacts,
    curriculum_anchor_loss,
    curriculum_fraction,
    fused_gw_loss_with_diagnostics,
    gradient_diagnostics,
    graph_preservation_metrics,
    multiscale_preservation_loss,
    partial_ot_loss_with_diagnostics,
    update_preservation_multiplier,
)


def test_multiscale_sampling_uses_three_rank_bands_and_far_negatives():
    rng = np.random.default_rng(2)
    embeddings = rng.normal(size=(260, 12)).astype(np.float32)
    species = np.repeat(["a", "b"], 130)
    artifacts = build_multiscale_preservation_artifacts(embeddings, species, seed=0)
    assert artifacts["preservation_pairs"].shape == (260, 6)
    anchor = 0
    normalized = embeddings[:130] / np.linalg.norm(embeddings[:130], axis=1, keepdims=True)
    ranking = np.argsort(-(normalized @ normalized[anchor]))
    ranking = ranking[ranking != anchor]
    pairs = artifacts["preservation_pairs"][anchor]
    assert pairs[0] in ranking[:5]
    assert pairs[1] in ranking[5:15]
    assert pairs[2] in ranking[15:50]
    assert not np.isin(pairs[3:], np.concatenate(([anchor], ranking[:100]))).any()


def test_constraint_update_is_one_sided_and_capped():
    updated, violation = update_preservation_multiplier(2.0, 0.60)
    assert np.isclose(violation, 0.10) and np.isclose(updated, 2.5)
    updated, violation = update_preservation_multiplier(2.0, 0.80)
    assert violation == 0 and updated == 2.0
    assert update_preservation_multiplier(49.9, 0.0)[0] == 50.0


def test_cycle_filter_and_curriculum_stages_on_aligned_toy_views():
    rng = np.random.default_rng(4)
    base = rng.normal(size=(12, 6)).astype(np.float32)
    embeddings = np.concatenate([base + 0.01 * rng.normal(size=base.shape) for _ in range(3)])
    macrogenes = np.concatenate([base + 0.01 * rng.normal(size=base.shape) for _ in range(3)])
    species = np.repeat(["a", "b", "c"], 12)
    positives, confidence, support, thresholds, diagnostics = build_cycle_consistent_anchors(
        embeddings, macrogenes, species, minimum_cell_coverage=0.0
    )
    assert diagnostics["cycle_supported_edges"] > 0
    assert np.any(positives >= 0) and np.any(support > 0)
    assert np.all(np.diff(thresholds) <= 0)
    assert [curriculum_fraction(epoch) for epoch in (1, 6, 11, 16)] == [0.25, 0.5, 0.75, 1.0]
    active_counts = [np.sum(confidence >= threshold) for threshold in thresholds]
    assert active_counts == sorted(active_counts)


def test_collapsed_embedding_has_worse_graph_preservation():
    rng = np.random.default_rng(5)
    teacher = rng.normal(size=(90, 10)).astype(np.float32)
    species = np.repeat(["a", "b", "c"], 30)
    artifacts = build_multiscale_preservation_artifacts(teacher, species, seed=0)
    neighbors = {k: artifacts[f"neighbors_{k}"] for k in (5, 15, 50)}
    teacher_score = graph_preservation_metrics(teacher, species, neighbors)
    collapsed = np.ones_like(teacher)
    collapse_score = graph_preservation_metrics(collapsed, species, neighbors)
    assert teacher_score["teacher_top15_recall_at_50"] == 1.0
    assert collapse_score["top15_overlap"] < teacher_score["top15_overlap"]


def test_gradient_diagnostics_aligns_unused_parameters():
    first = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    second = torch.nn.Parameter(torch.tensor([3.0]))
    diagnostics = gradient_diagnostics(
        first.square().sum(), first.sum() + second.square().sum(), [first, second], 0.25
    )
    assert all(np.isfinite(value) for value in diagnostics.values())


def test_ot_and_fgw_mass_shape_and_finite_gradients():
    torch.manual_seed(3)
    embeddings = torch.randn(18, 7, requires_grad=True)
    teacher = torch.randn(18, 7)
    macrogenes = torch.randn(18, 5)
    species = torch.repeat_interleave(torch.arange(3), 6)
    ot, ot_diagnostics = partial_ot_loss_with_diagnostics(
        embeddings, teacher, macrogenes, species, iterations=15
    )
    fgw, fgw_diagnostics = fused_gw_loss_with_diagnostics(
        embeddings, teacher, macrogenes, species, outer_iterations=2, sinkhorn_iterations=15
    )
    (ot + fgw).backward()
    assert torch.isfinite(ot + fgw) and torch.isfinite(embeddings.grad).all()
    for row in ot_diagnostics + fgw_diagnostics:
        assert np.isclose(row["requested_mass"], 0.3)
        assert np.isclose(row["realized_mass"], 0.3, atol=1e-5)
        assert row["row_marginal_violation"] < 1e-4
        assert row["column_marginal_violation"] < 1e-4


def test_labels_cannot_change_any_phase2_objective_update():
    torch.manual_seed(9)
    values = torch.randn(18, 8)
    species = torch.repeat_interleave(torch.arange(3), 6)
    teacher = torch.randn(18, 6)
    macro = torch.randn(18, 8)
    positives = torch.stack([(torch.arange(18) + 6) % 18] * 3, dim=1)
    weights = torch.full((18, 3), 1 / 3.0)
    preserve_pairs = torch.stack(
        [(torch.arange(18) // 6 * 6 + (torch.arange(18) + offset) % 6) for offset in (1, 2, 3, 4, 5, 1)],
        dim=1,
    )
    teacher_normalized = torch.nn.functional.normalize(teacher, dim=1)
    target_similarities = torch.einsum(
        "bd,bkd->bk", teacher_normalized, teacher_normalized[preserve_pairs]
    )
    confidence = torch.ones((18, 3))
    initial = torch.nn.Linear(8, 6, bias=False).state_dict()

    def update(objective, ignored_labels):
        model = torch.nn.Linear(8, 6, bias=False)
        model.load_state_dict(initial)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        embeddings = torch.nn.functional.normalize(model(values), dim=1)
        bank = embeddings.detach()
        indices = torch.arange(18)
        if objective == "bridge_frozen":
            alignment, _ = frozen_neighbor_attraction_loss(embeddings, indices, bank, positives, weights)
        elif objective == "bridge_mmd":
            alignment = multi_species_mmd(embeddings, species, 1.0)
        elif objective == "low_mass_ot":
            alignment, _ = partial_ot_loss_with_diagnostics(embeddings, teacher, macro, species, iterations=10)
        elif objective == "fused_gw":
            alignment, _ = fused_gw_loss_with_diagnostics(
                embeddings, teacher, macro, species, outer_iterations=2, sinkhorn_iterations=10
            )
        else:
            alignment, _ = curriculum_anchor_loss(
                embeddings, indices, bank, positives, confidence, threshold=0.0
            )
        preservation, _, _ = multiscale_preservation_loss(
            embeddings, indices, bank, teacher, preserve_pairs, target_similarities
        )
        loss = alignment + preservation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return model.weight.detach().clone()

    labels_a, labels_b = torch.arange(18), torch.arange(18).flip(0)
    for objective in ("bridge_frozen", "bridge_mmd", "low_mass_ot", "fused_gw", "anchor_curriculum"):
        assert torch.equal(update(objective, labels_a), update(objective, labels_b))


if __name__ == "__main__":
    tests = [
        value for name, value in sorted(globals().items())
        if name.startswith("test_") and callable(value)
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"{len(tests)} tests passed")
