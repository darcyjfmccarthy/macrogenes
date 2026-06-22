import sys
from pathlib import Path

import torch

SATURN_ROOT = Path(__file__).resolve().parents[1] / "fabio-saturn"
sys.path.insert(0, str(SATURN_ROOT))

from distances import CosineSimilarity
from miners import TripletMarginMiner
from utils.loss_and_miner_utils import (
    get_same_species_local_triplet_indices,
    neighborhood_kl_divergence,
    get_unsupervised_cross_species_contrastive_triplet_indices,
    get_unsupervised_cross_species_triplet_indices,
)


def test_unsupervised_cross_species_triplets_respect_species_roles():
    embeddings = torch.tensor(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [1.0, 0.1],
            [-1.0, 0.0],
            [-0.9, 0.1],
            [-1.0, 0.1],
        ]
    )
    labels = torch.arange(embeddings.shape[0])
    species = torch.tensor([0, 0, 1, 1, 1, 0])

    a, p, n = get_unsupervised_cross_species_triplet_indices(
        labels, species, embeddings, CosineSimilarity(), mnn=False
    )

    assert len(a) > 0
    assert torch.all(species[a] != species[p])
    assert torch.all(species[a] == species[n])
    assert torch.all(a != n)


def test_unsupervised_cross_species_mnn_is_subset_of_one_way():
    embeddings = torch.tensor(
        [
            [1.0, 0.0],
            [0.8, 0.2],
            [1.0, 0.1],
            [-1.0, 0.0],
            [-0.8, 0.2],
            [-1.0, 0.1],
        ]
    )
    labels = torch.arange(embeddings.shape[0])
    species = torch.tensor([0, 0, 1, 1, 1, 0])
    distance = CosineSimilarity()

    one_way = get_unsupervised_cross_species_triplet_indices(
        labels, species, embeddings, distance, mnn=False
    )
    mutual = get_unsupervised_cross_species_triplet_indices(
        labels, species, embeddings, distance, mnn=True
    )

    assert len(mutual[0]) <= len(one_way[0])


def test_unsupervised_cross_species_contrastive_roles_and_distances():
    embeddings = torch.tensor(
        [
            [1.0, 0.0],
            [0.8, 0.2],
            [-1.0, 0.0],
            [0.95, 0.05],
            [-0.9, 0.0],
            [0.0, 1.0],
        ]
    )
    labels = torch.arange(embeddings.shape[0])
    species = torch.tensor([0, 0, 0, 1, 1, 1])
    distance = CosineSimilarity()

    a, p, n = get_unsupervised_cross_species_contrastive_triplet_indices(
        labels, species, embeddings, distance, mnn=False
    )
    mat = distance(embeddings, embeddings)

    assert len(a) > 0
    assert torch.all(species[a] != species[p])
    assert torch.all(species[a] != species[n])
    assert torch.all(p != n)
    assert torch.all(mat[a, p] > mat[a, n])


def test_unsupervised_cross_species_contrastive_mnn_is_subset_of_one_way():
    embeddings = torch.tensor(
        [
            [1.0, 0.0],
            [0.8, 0.2],
            [-1.0, 0.0],
            [0.95, 0.05],
            [-0.9, 0.0],
            [0.0, 1.0],
        ]
    )
    labels = torch.arange(embeddings.shape[0])
    species = torch.tensor([0, 0, 0, 1, 1, 1])
    distance = CosineSimilarity()

    one_way = get_unsupervised_cross_species_contrastive_triplet_indices(
        labels, species, embeddings, distance, mnn=False
    )
    mutual = get_unsupervised_cross_species_contrastive_triplet_indices(
        labels, species, embeddings, distance, mnn=True
    )

    assert len(mutual[0]) <= len(one_way[0])


def test_same_species_local_triplets_respect_local_roles():
    embeddings = torch.tensor(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [-1.0, 0.0],
            [0.0, 1.0],
            [0.1, 0.9],
            [0.0, -1.0],
        ]
    )
    labels = torch.arange(embeddings.shape[0])
    species = torch.tensor([0, 0, 0, 1, 1, 1])
    distance = CosineSimilarity()

    a, p, n = get_same_species_local_triplet_indices(
        labels, species, embeddings, distance
    )
    mat = distance(embeddings, embeddings)

    assert len(a) > 0
    assert torch.all(species[a] == species[p])
    assert torch.all(species[a] == species[n])
    assert torch.all(a != p)
    assert torch.all(a != n)
    assert torch.all(p != n)
    assert torch.all(mat[a, p] > mat[a, n])


def test_neighborhood_kl_divergence_preserves_teacher_distribution():
    teacher = torch.tensor(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [-1.0, 0.0],
            [0.0, 1.0],
            [0.1, 0.9],
        ]
    )
    species = torch.tensor([0, 0, 0, 1, 1])

    identical_loss, rows, pairs = neighborhood_kl_divergence(
        teacher.clone(),
        teacher,
        species,
        temperature=0.2,
    )
    assert rows == 5
    assert pairs == 8
    assert identical_loss.item() < 1e-6

    student = torch.tensor(
        [
            [1.0, 0.0],
            [-1.0, 0.0],
            [0.9, 0.1],
            [0.1, 0.9],
            [0.0, 1.0],
        ],
        requires_grad=True,
    )
    perturbed_loss, rows, pairs = neighborhood_kl_divergence(
        student,
        teacher,
        species,
        temperature=0.2,
    )

    assert rows == 5
    assert pairs == 8
    assert perturbed_loss.item() > 0
    perturbed_loss.backward()
    assert student.grad is not None


def test_unsupervised_cross_species_returns_empty_for_single_species():
    embeddings = torch.tensor([[1.0, 0.0], [0.9, 0.1]])
    labels = torch.arange(embeddings.shape[0])
    species = torch.tensor([0, 0])

    a, p, n = get_unsupervised_cross_species_triplet_indices(
        labels, species, embeddings, CosineSimilarity(), mnn=False
    )

    assert len(a) == len(p) == len(n) == 0


def test_triplet_margin_miner_unfiltered_returns_all_candidates():
    embeddings = torch.tensor(
        [
            [1.0, 0.0],
            [-1.0, 0.0],
            [1.0, 0.0],
            [-1.0, 0.0],
        ]
    )
    labels = torch.arange(embeddings.shape[0])
    species = torch.tensor([0, 0, 1, 1])
    distance = CosineSimilarity()

    unfiltered = TripletMarginMiner(
        margin=0.2,
        distance=distance,
        type_of_triplets="unfiltered",
        miner_type="unsupervised_cross_species",
    )
    filtered = TripletMarginMiner(
        margin=0.2,
        distance=distance,
        type_of_triplets="all",
        miner_type="unsupervised_cross_species",
    )

    unfiltered_triplets = unfiltered(embeddings, labels, species, mnn=False)
    filtered_triplets = filtered(embeddings, labels, species, mnn=False)
    helper_triplets = get_unsupervised_cross_species_triplet_indices(
        labels, species, embeddings, distance, mnn=False
    )

    assert len(unfiltered_triplets[0]) == len(helper_triplets[0])
    assert unfiltered.candidate_triplets == len(helper_triplets[0])
    assert len(filtered_triplets[0]) < len(unfiltered_triplets[0])
