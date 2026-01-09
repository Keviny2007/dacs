"""
Episode-level coreset selection.

Aggregates frame-level embeddings to episode-level and performs coreset selection
at the episode granularity to prevent "jitters" and ensure diverse skill coverage.
"""

from typing import Dict, List, Tuple, Optional
from pathlib import Path
from collections import defaultdict
import numpy as np
import json
from tqdm import tqdm

from dacs.coreset_algorithms import KCenterGreedy, RandomSampling


class EpisodeAggregator:
    """
    Aggregates frame-level embeddings to episode-level representations.

    Supports multiple aggregation strategies:
    - Mean pooling (default): Average of all frame embeddings in episode
    - Max pooling: Element-wise maximum
    - First frame: Use only the first frame of each episode
    """

    def __init__(
        self,
        aggregation: str = "mean",
    ):
        """
        Args:
            aggregation: Aggregation method ("mean", "max", or "first")
        """
        if aggregation not in ["mean", "max", "first"]:
            raise ValueError(f"Unknown aggregation: {aggregation}. Must be 'mean', 'max', or 'first'")

        self.aggregation = aggregation

    def aggregate_episodes(
        self,
        frame_embeddings: np.ndarray,
        frame_metadata: List[Dict],
    ) -> Tuple[np.ndarray, List[int], Dict[int, List[int]]]:
        """
        Aggregate frame embeddings by episode.

        Args:
            frame_embeddings: (N_frames, d) array of frame embeddings
            frame_metadata: List of dicts with "episode_index", "frame_index" for each frame

        Returns:
            episode_embeddings: (N_episodes, d) array
            episode_indices: List of episode IDs (sorted)
            episode_info: Dict mapping episode_id -> list of frame indices
        """
        print(f"Aggregating {len(frame_embeddings)} frames to episodes using {self.aggregation} pooling...")

        # Step 1: Group frames by episode
        episode_groups = defaultdict(list)
        for frame_idx, meta in enumerate(frame_metadata):
            ep_idx = meta["episode_index"]
            episode_groups[ep_idx].append(frame_idx)

        # Step 2: Sort episode IDs for consistent ordering
        episode_indices = sorted(episode_groups.keys())
        n_episodes = len(episode_indices)

        # Print episode length statistics
        episode_lengths = [len(episode_groups[ep_idx]) for ep_idx in episode_indices]
        print(f"Found {n_episodes} episodes")
        print(f"  Episode lengths: min={min(episode_lengths)}, max={max(episode_lengths)}, "
              f"mean={np.mean(episode_lengths):.1f}")

        # Step 3: Aggregate embeddings per episode
        episode_embeddings = []
        episode_info = {}

        for ep_idx in tqdm(episode_indices, desc="Aggregating episodes"):
            frame_indices = episode_groups[ep_idx]
            frame_embs = frame_embeddings[frame_indices]  # (T, d)

            # Apply aggregation
            if self.aggregation == "mean":
                ep_emb = frame_embs.mean(axis=0)
            elif self.aggregation == "max":
                ep_emb = frame_embs.max(axis=0)
            elif self.aggregation == "first":
                ep_emb = frame_embs[0]

            episode_embeddings.append(ep_emb)
            episode_info[ep_idx] = frame_indices

        episode_embeddings = np.stack(episode_embeddings)  # (N_episodes, d)

        print(f"Aggregated to {n_episodes} episodes with shape {episode_embeddings.shape}")

        return episode_embeddings, episode_indices, episode_info


class EpisodeCoresetSelector:
    """
    High-level orchestrator for episode coreset selection.

    Combines:
    - Episode aggregation
    - Coreset selection algorithm
    - Result saving and statistics
    """

    def __init__(
        self,
        algorithm: str = "k_center_greedy",
        aggregation: str = "mean",
        metric: str = "euclidean",
        seed: int = 42,
    ):
        """
        Args:
            algorithm: Coreset algorithm ("k_center_greedy" or "random")
            aggregation: Episode aggregation method ("mean", "max", or "first")
            metric: Distance metric ("euclidean" or "cosine")
            seed: Random seed
        """
        self.algorithm = algorithm
        self.aggregation = aggregation
        self.metric = metric
        self.seed = seed

        # Create aggregator
        self.aggregator = EpisodeAggregator(aggregation=aggregation)

        # Create selector
        if algorithm == "k_center_greedy":
            self.selector = KCenterGreedy(metric=metric, seed=seed)
        elif algorithm == "random":
            self.selector = RandomSampling(seed=seed)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

    def select_from_embeddings(
        self,
        frame_embeddings: np.ndarray,
        frame_metadata: List[Dict],
        k_percent: float = 30.0,
        output_dir: str = "outputs/episode_coreset",
    ) -> Dict:
        """
        Complete pipeline from frame embeddings to episode coreset.

        Args:
            frame_embeddings: (N_frames, d) CLIP embeddings
            frame_metadata: List of dicts with episode_index for each frame
            k_percent: Percentage of episodes to select (0-100)
            output_dir: Directory to save results

        Returns:
            results: Dict with selected episodes, statistics, etc.
        """
        # Step 1: Aggregate to episodes
        episode_embeddings, episode_indices, episode_info = self.aggregator.aggregate_episodes(
            frame_embeddings, frame_metadata
        )

        n_episodes = len(episode_indices)

        # Step 2: Determine k from percentage
        k = int(n_episodes * (k_percent / 100.0))
        print(f"\nSelecting {k} episodes ({k_percent}% of {n_episodes})")

        # Step 3: Run coreset algorithm
        print(f"Running {self.algorithm} with {self.metric} metric...")
        selected_positions, min_distances = self.selector.select_coreset(
            episode_embeddings, k, show_progress=True
        )

        # Convert positions to actual episode IDs
        selected_episodes = np.array([episode_indices[pos] for pos in selected_positions])

        print(f"Selected {len(selected_episodes)} episodes")

        # Step 4: Compute statistics
        stats = compute_episode_statistics(
            selected_episodes=selected_episodes,
            episode_info=episode_info,
            frame_metadata=frame_metadata,
            algorithm=self.algorithm,
            aggregation=self.aggregation,
            metric=self.metric,
            k_percent=k_percent,
        )

        # Add algorithm-specific stats
        if self.algorithm == "k_center_greedy":
            from dacs.coreset_algorithms import compute_coverage_radius, compute_diversity_score

            coverage = compute_coverage_radius(episode_embeddings, selected_positions, metric=self.metric)
            diversity = compute_diversity_score(episode_embeddings, selected_positions, metric=self.metric)

            stats["k_center_stats"] = {
                "final_coverage_radius": float(coverage),
                "avg_min_distance_within_coreset": float(diversity),
                "iterations": k - 1,
            }

        # Step 5: Save results
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save selected episode indices
        np.save(output_path / "selected_episode_indices.npy", selected_episodes)
        with open(output_path / "selected_episode_indices.json", "w") as f:
            json.dump(selected_episodes.tolist(), f, indent=2)

        # Save selected frame indices (all frames in selected episodes)
        selected_frame_indices = []
        for ep_idx in selected_episodes:
            selected_frame_indices.extend(episode_info[ep_idx])
        selected_frame_indices = np.array(sorted(selected_frame_indices))
        np.save(output_path / "selected_frame_indices.npy", selected_frame_indices)

        # Save episode embeddings for visualization
        np.save(output_path / "episode_embeddings.npy", episode_embeddings)

        # Save episode info
        # Convert to JSON-serializable format
        episode_info_json = {str(k): v for k, v in episode_info.items()}
        with open(output_path / "episode_info.json", "w") as f:
            json.dump(episode_info_json, f, indent=2)

        # Save statistics
        with open(output_path / "statistics.json", "w") as f:
            json.dump(stats, f, indent=2)

        print(f"\nResults saved to {output_dir}")
        print(f"  - selected_episode_indices.npy/json")
        print(f"  - selected_frame_indices.npy")
        print(f"  - episode_embeddings.npy")
        print(f"  - episode_info.json")
        print(f"  - statistics.json")

        # Return results
        results = {
            "selected_episodes": selected_episodes,
            "selected_frame_indices": selected_frame_indices,
            "episode_embeddings": episode_embeddings,
            "episode_info": episode_info,
            **stats,
        }

        return results


def extract_episode_metadata(
    dataset,
    show_progress: bool = True,
) -> List[Dict]:
    """
    Extract episode_index and frame_index for all samples in a dataset.

    Args:
        dataset: LeRobotDatasetWrapper or similar dataset with lerobot_dataset attribute
        show_progress: Show progress bar

    Returns:
        metadata: List of dicts with keys:
            - index: Dataset index
            - episode_index: Episode ID
            - frame_index: Frame within episode
    """
    print(f"Extracting episode metadata from {len(dataset)} samples...")

    lerobot_ds = dataset.lerobot_dataset

    # Method 1: Try to access HuggingFace dataset directly (fastest)
    # This avoids loading images/videos entirely
    if hasattr(lerobot_ds, 'hf_dataset'):
        print("Using fast metadata extraction (HuggingFace dataset)...")
        hf_dataset = lerobot_ds.hf_dataset

        # Check if episode_index and frame_index columns exist
        if 'episode_index' in hf_dataset.column_names and 'frame_index' in hf_dataset.column_names:
            metadata = []

            # Select only the metadata columns (no images loaded!)
            metadata_subset = hf_dataset.select_columns(['episode_index', 'frame_index'])

            # Iterate through (much faster as no images are loaded)
            iterator = tqdm(range(len(dataset)), desc="Extracting metadata") if show_progress else range(len(dataset))
            for idx in iterator:
                metadata.append({
                    "index": idx,
                    "episode_index": int(metadata_subset[idx]['episode_index']),
                    "frame_index": int(metadata_subset[idx]['frame_index']),
                })

            # Print summary
            episode_ids = set(m["episode_index"] for m in metadata)
            print(f"Found {len(episode_ids)} unique episodes in {len(metadata)} frames")
            return metadata

    # Method 2: Fallback to loading full samples (slower)
    print("Using standard metadata extraction (loading full samples)...")
    metadata = []

    iterator = tqdm(range(len(dataset)), desc="Extracting metadata") if show_progress else range(len(dataset))

    for idx in iterator:
        # Access raw LeRobot dataset to get episode metadata
        raw_sample = lerobot_ds[idx]

        metadata.append({
            "index": idx,
            "episode_index": int(raw_sample["episode_index"].item()),
            "frame_index": int(raw_sample["frame_index"].item()),
        })

    # Print summary
    episode_ids = set(m["episode_index"] for m in metadata)
    print(f"Found {len(episode_ids)} unique episodes in {len(metadata)} frames")

    return metadata


def compute_episode_statistics(
    selected_episodes: np.ndarray,
    episode_info: Dict[int, List[int]],
    frame_metadata: List[Dict],
    algorithm: str,
    aggregation: str,
    metric: str,
    k_percent: float,
) -> Dict:
    """
    Compute statistics about the selected coreset.

    Returns:
        stats: Dict with summary statistics
    """
    n_episodes = len(episode_info)
    n_selected = len(selected_episodes)

    # Total frames
    total_frames = len(frame_metadata)

    # Selected frames
    selected_frame_count = sum(len(episode_info[ep_idx]) for ep_idx in selected_episodes)

    # Average episode length
    all_episode_lengths = [len(frames) for frames in episode_info.values()]
    avg_episode_length = np.mean(all_episode_lengths)

    # Frame reduction percentage
    frame_reduction = 100 * (1 - selected_frame_count / total_frames)

    stats = {
        "n_episodes": n_episodes,
        "n_selected_episodes": n_selected,
        "selection_percentage": k_percent,
        "total_frames": total_frames,
        "selected_frames": selected_frame_count,
        "frame_reduction_percentage": float(frame_reduction),
        "avg_episode_length": float(avg_episode_length),
        "algorithm": algorithm,
        "aggregation": aggregation,
        "metric": metric,
        "embedding_dim": 512,  # CLIP ViT-B/32
        "model": "ViT-B/32",
    }

    return stats


def sanity_check_coreset(
    episode_embeddings: np.ndarray,
    selected_episodes: np.ndarray,
    metric: str = "euclidean",
):
    """
    Run sanity checks on coreset selection.

    Prints warnings if:
    - Selected episodes are not diverse (low avg distance)
    - Coverage is poor (high max distance)
    """
    from dacs.coreset_algorithms import compute_coverage_radius, compute_diversity_score

    print("\n" + "="*60)
    print("Sanity Checks")
    print("="*60)

    # Find selected positions
    episode_indices_list = list(range(len(episode_embeddings)))
    selected_positions = np.array([i for i, _ in enumerate(episode_indices_list) if i in selected_episodes or episode_indices_list[i] in selected_episodes])

    # Check 1: Diversity within coreset
    diversity = compute_diversity_score(episode_embeddings, selected_positions, metric=metric)
    print(f"Average min distance within coreset: {diversity:.4f}")

    if diversity < 0.1:
        print("  ⚠️  WARNING: Coreset episodes are very similar (low diversity)")
    else:
        print("  ✓ Diversity looks good")

    # Check 2: Coverage
    coverage = compute_coverage_radius(episode_embeddings, selected_positions, metric=metric)
    print(f"Coverage radius (max distance to coreset): {coverage:.4f}")

    if coverage > 2.0:
        print("  ⚠️  WARNING: Some episodes are very far from coreset (poor coverage)")
    else:
        print("  ✓ Coverage looks good")

    print("="*60)
