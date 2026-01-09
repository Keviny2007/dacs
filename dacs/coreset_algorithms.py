"""
Coreset selection algorithms for DACS.

Implements diversity-based coreset selection algorithms including:
- K-Center Greedy (Farthest Point Sampling)
- Random Sampling (baseline)

References:
- Sener & Savarese (2018): Active Learning for Convolutional Neural Networks: A Core-Set Approach
- https://arxiv.org/abs/1708.00489
"""

from typing import Tuple, Optional
import numpy as np
from tqdm import tqdm


class KCenterGreedy:
    """
    K-Center Greedy algorithm for coreset selection.

    Selects k samples that maximize the minimum distance to the coreset,
    ensuring diverse coverage of the embedding space. This is also known
    as Farthest Point Sampling.

    Algorithm:
    1. Initialize with 1 random sample
    2. Repeat k-1 times:
       a. For each unselected sample, compute distance to nearest selected sample
       b. Select the sample with maximum distance (farthest from coreset)
       c. Add to coreset

    Complexity: O(N * k * d) where N=samples, k=coreset size, d=embedding dim
    """

    def __init__(
        self,
        metric: str = "euclidean",
        seed: int = 42,
    ):
        """
        Args:
            metric: Distance metric ("euclidean" or "cosine")
            seed: Random seed for initialization
        """
        if metric not in ["euclidean", "cosine"]:
            raise ValueError(f"Unknown metric: {metric}. Must be 'euclidean' or 'cosine'")

        self.metric = metric
        self.seed = seed
        np.random.seed(seed)

    def select_coreset(
        self,
        embeddings: np.ndarray,
        k: int,
        show_progress: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Select k samples using K-Center Greedy.

        Args:
            embeddings: (N, d) array of embeddings
            k: Number of samples to select
            show_progress: Show progress bar

        Returns:
            selected_indices: (k,) array of selected indices
            min_distances: (N,) array of min distances to coreset for each sample
        """
        N = len(embeddings)

        if k > N:
            raise ValueError(f"k ({k}) cannot be larger than number of samples ({N})")

        if k == N:
            print("Warning: k equals number of samples, selecting all samples")
            return np.arange(N), np.zeros(N)

        # Normalize embeddings for cosine distance
        if self.metric == "cosine":
            embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)

        # Step 1: Initialize with random sample
        first_idx = np.random.randint(N)
        selected = [first_idx]

        # Step 2: Initialize min_distances array
        # min_distances[i] = distance from sample i to nearest selected sample
        min_distances = np.full(N, np.inf)

        # Step 3: Iteratively select k-1 more samples
        iterator = tqdm(range(k - 1), desc="K-Center Greedy") if show_progress else range(k - 1)

        for iteration in iterator:
            # Get last selected sample
            last_selected = selected[-1]

            # Compute distances from all samples to last_selected
            if self.metric == "euclidean":
                # L2 distance
                dists = np.linalg.norm(
                    embeddings - embeddings[last_selected],
                    axis=1
                )
            elif self.metric == "cosine":
                # Cosine distance = 1 - cosine_similarity
                # For unit vectors: cosine_sim = dot product
                last_emb = embeddings[last_selected]
                cosine_sim = embeddings @ last_emb
                dists = 1 - cosine_sim

            # Update min_distances (element-wise minimum)
            min_distances = np.minimum(min_distances, dists)

            # Set distance to already selected samples to 0
            min_distances[selected] = 0

            # Select sample with maximum distance to coreset (farthest point)
            next_idx = np.argmax(min_distances)
            selected.append(next_idx)

        selected_indices = np.array(selected)

        # Final update of min_distances for statistics
        last_selected = selected[-1]
        if self.metric == "euclidean":
            dists = np.linalg.norm(embeddings - embeddings[last_selected], axis=1)
        elif self.metric == "cosine":
            last_emb = embeddings[last_selected]
            cosine_sim = embeddings @ last_emb
            dists = 1 - cosine_sim
        min_distances = np.minimum(min_distances, dists)
        min_distances[selected] = 0

        return selected_indices, min_distances


class RandomSampling:
    """
    Random sampling baseline for comparison.

    Randomly selects k samples without replacement.
    """

    def __init__(
        self,
        seed: int = 42,
    ):
        """
        Args:
            seed: Random seed
        """
        self.seed = seed
        np.random.seed(seed)

    def select_coreset(
        self,
        embeddings: np.ndarray,
        k: int,
        show_progress: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Randomly select k samples.

        Args:
            embeddings: (N, d) array of embeddings
            k: Number of samples to select
            show_progress: Ignored (kept for API consistency)

        Returns:
            selected_indices: (k,) array of selected indices (sorted)
            min_distances: (N,) array of zeros (no distance computation)
        """
        N = len(embeddings)

        if k > N:
            raise ValueError(f"k ({k}) cannot be larger than number of samples ({N})")

        # Random selection without replacement
        selected_indices = np.random.choice(N, k, replace=False)
        selected_indices = np.sort(selected_indices)

        # No meaningful distances for random sampling
        min_distances = np.zeros(N)

        return selected_indices, min_distances


def compute_min_distances(
    samples: np.ndarray,
    centers: np.ndarray,
    metric: str = "euclidean",
) -> np.ndarray:
    """
    Compute minimum distance from each sample to centers.

    Args:
        samples: (N, d) array of sample embeddings
        centers: (k, d) array of center embeddings
        metric: Distance metric ("euclidean" or "cosine")

    Returns:
        min_distances: (N,) array of minimum distances
    """
    if metric == "euclidean":
        # Compute all pairwise distances: (N, k)
        # Using broadcasting: samples[:, None, :] - centers[None, :, :] -> (N, k, d)
        dists = np.linalg.norm(
            samples[:, None, :] - centers[None, :, :],
            axis=2
        )
    elif metric == "cosine":
        # Normalize embeddings to unit vectors
        samples_norm = samples / (np.linalg.norm(samples, axis=1, keepdims=True) + 1e-8)
        centers_norm = centers / (np.linalg.norm(centers, axis=1, keepdims=True) + 1e-8)

        # Cosine similarity: (N, d) @ (k, d).T -> (N, k)
        cosine_sim = samples_norm @ centers_norm.T
        dists = 1 - cosine_sim
    else:
        raise ValueError(f"Unknown metric: {metric}")

    # Take minimum across centers
    min_distances = dists.min(axis=1)

    return min_distances


def compute_coverage_radius(
    embeddings: np.ndarray,
    selected_indices: np.ndarray,
    metric: str = "euclidean",
) -> float:
    """
    Compute the coverage radius of the coreset.

    The coverage radius is the maximum distance from any sample to the
    nearest coreset member. A smaller radius indicates better coverage.

    Args:
        embeddings: (N, d) array of all embeddings
        selected_indices: (k,) array of selected coreset indices
        metric: Distance metric ("euclidean" or "cosine")

    Returns:
        coverage_radius: Maximum distance to nearest coreset member
    """
    coreset_embeddings = embeddings[selected_indices]
    min_dists = compute_min_distances(embeddings, coreset_embeddings, metric=metric)
    coverage_radius = min_dists.max()

    return coverage_radius


def compute_diversity_score(
    embeddings: np.ndarray,
    selected_indices: np.ndarray,
    metric: str = "euclidean",
) -> float:
    """
    Compute average minimum distance within the coreset.

    Higher values indicate more diverse coreset.

    Args:
        embeddings: (N, d) array of all embeddings
        selected_indices: (k,) array of selected coreset indices
        metric: Distance metric ("euclidean" or "cosine")

    Returns:
        diversity_score: Average min distance within coreset
    """
    coreset_embeddings = embeddings[selected_indices]
    k = len(selected_indices)

    if k <= 1:
        return 0.0

    # For each coreset sample, compute distance to nearest other coreset sample
    min_dists = []
    for i in range(k):
        # Compute distances to all other coreset samples
        other_indices = np.concatenate([np.arange(i), np.arange(i+1, k)])
        other_embeddings = coreset_embeddings[other_indices]

        if metric == "euclidean":
            dists = np.linalg.norm(
                other_embeddings - coreset_embeddings[i],
                axis=1
            )
        elif metric == "cosine":
            # Normalize
            sample_norm = coreset_embeddings[i] / (np.linalg.norm(coreset_embeddings[i]) + 1e-8)
            others_norm = other_embeddings / (np.linalg.norm(other_embeddings, axis=1, keepdims=True) + 1e-8)
            cosine_sim = others_norm @ sample_norm
            dists = 1 - cosine_sim
        else:
            raise ValueError(f"Unknown metric: {metric}")

        min_dists.append(dists.min())

    diversity_score = np.mean(min_dists)

    return diversity_score
