#!/usr/bin/env python3
"""
Frame-level coreset selection.

This script takes the frame-level CLIP embeddings from Phase 1 and uses
K-Center Greedy algorithm to select a diverse subset of individual frames
(coreset), rather than selecting entire episodes.

Usage:
    python scripts/select_frame_coreset.py \
        --embeddings-dir outputs/libero_episode_coreset/clip_embeddings \
        --output-dir outputs/libero_frame_coreset/selected \
        --algorithm k_center_greedy \
        --percentage 30.0 \
        --metric euclidean \
        --seed 42

Output files:
    - {output_dir}/selected_frame_indices.{npy,json}: Selected frame IDs
    - {output_dir}/statistics.json: Summary statistics
"""

import argparse
from pathlib import Path
import json
import numpy as np
from tqdm import tqdm

from dacs.clip_encoder import load_embeddings
from dacs.coreset_algorithms import KCenterGreedy, RandomSampling, compute_coverage_radius, compute_diversity_score


def compute_frame_statistics(
    selected_frame_indices: np.ndarray,
    frame_metadata: list,
    algorithm: str,
    metric: str,
    k_percent: float,
) -> dict:
    """
    Compute statistics about the selected frame coreset.

    Returns:
        stats: Dict with summary statistics
    """
    total_frames = len(frame_metadata)
    n_selected = len(selected_frame_indices)

    # Count unique episodes in selected frames
    selected_episodes = set()
    for frame_idx in selected_frame_indices:
        selected_episodes.add(frame_metadata[frame_idx]["episode_index"])

    # Count total episodes
    all_episodes = set(meta["episode_index"] for meta in frame_metadata)

    # Frame reduction percentage
    frame_reduction = 100 * (1 - n_selected / total_frames)

    stats = {
        "n_total_frames": total_frames,
        "n_selected_frames": n_selected,
        "selection_percentage": k_percent,
        "frame_reduction_percentage": float(frame_reduction),
        "n_total_episodes": len(all_episodes),
        "n_episodes_with_selected_frames": len(selected_episodes),
        "algorithm": algorithm,
        "metric": metric,
        "embedding_dim": 512,  # CLIP ViT-B/32
        "model": "ViT-B/32",
    }

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Frame-level coreset selection"
    )
    parser.add_argument(
        "--embeddings-dir",
        type=str,
        default="outputs/libero_episode_coreset/clip_embeddings",
        help="Directory containing frame embeddings from Phase 1",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/libero_frame_coreset/selected",
        help="Directory to save selected coreset",
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        default="k_center_greedy",
        choices=["k_center_greedy", "random"],
        help="Coreset selection algorithm",
    )
    parser.add_argument(
        "--percentage",
        type=float,
        default=30.0,
        help="Percentage of frames to select (0-100)",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="euclidean",
        choices=["euclidean", "cosine"],
        help="Distance metric for coreset selection",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )

    args = parser.parse_args()

    print("="*80)
    print("Frame-level Coreset Selection")
    print("="*80)
    print(f"Embeddings directory: {args.embeddings_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Algorithm: {args.algorithm}")
    print(f"Percentage: {args.percentage}%")
    print(f"Metric: {args.metric}")
    print(f"Seed: {args.seed}")
    print("="*80 + "\n")

    # Step 1: Load embeddings and metadata
    print("Step 1: Loading embeddings and metadata...")
    embeddings_path = Path(args.embeddings_dir) / "frame_embeddings.h5"
    metadata_path = Path(args.embeddings_dir) / "frame_metadata.json"

    if not embeddings_path.exists():
        raise FileNotFoundError(
            f"Embeddings file not found: {embeddings_path}\n"
            "Please run scripts/extract_clip_embeddings.py first"
        )

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {metadata_path}\n"
            "Please run scripts/extract_clip_embeddings.py first"
        )

    frame_embeddings, indices, embed_metadata = load_embeddings(str(embeddings_path))
    print(f"Loaded {len(frame_embeddings)} frame embeddings with shape {frame_embeddings.shape}")

    with open(metadata_path) as f:
        frame_metadata = json.load(f)
    print(f"Loaded metadata for {len(frame_metadata)} frames\n")

    # Verify alignment
    if len(frame_embeddings) != len(frame_metadata):
        raise ValueError(
            f"Mismatch: {len(frame_embeddings)} embeddings but {len(frame_metadata)} metadata entries"
        )

    # Step 2: Create coreset selector
    print("Step 2: Creating coreset selector...")
    if args.algorithm == "k_center_greedy":
        selector = KCenterGreedy(metric=args.metric, seed=args.seed)
    elif args.algorithm == "random":
        selector = RandomSampling(seed=args.seed)
    else:
        raise ValueError(f"Unknown algorithm: {args.algorithm}")
    print()

    # Step 3: Determine k from percentage
    n_frames = len(frame_embeddings)
    k = int(n_frames * (args.percentage / 100.0))
    print(f"Step 3: Selecting {k} frames ({args.percentage}% of {n_frames})...")

    # Step 4: Run coreset selection
    print(f"Running {args.algorithm} with {args.metric} metric...")
    selected_positions, min_distances = selector.select_coreset(
        frame_embeddings, k, show_progress=True
    )

    # selected_positions are indices into the embeddings array
    # which correspond to frame indices in the dataset
    selected_frame_indices = indices[selected_positions]
    print(f"Selected {len(selected_frame_indices)} frames\n")

    # Step 5: Compute statistics
    print("Step 5: Computing statistics...")
    stats = compute_frame_statistics(
        selected_frame_indices=selected_frame_indices,
        frame_metadata=frame_metadata,
        algorithm=args.algorithm,
        metric=args.metric,
        k_percent=args.percentage,
    )

    # Add algorithm-specific stats
    if args.algorithm == "k_center_greedy":
        coverage = compute_coverage_radius(frame_embeddings, selected_positions, metric=args.metric)
        diversity = compute_diversity_score(frame_embeddings, selected_positions, metric=args.metric)

        stats["k_center_stats"] = {
            "final_coverage_radius": float(coverage),
            "avg_min_distance_within_coreset": float(diversity),
            "iterations": k - 1,
        }
    print()

    # Step 6: Save results
    print("Step 6: Saving results...")
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save selected frame indices
    np.save(output_path / "selected_frame_indices.npy", selected_frame_indices)
    with open(output_path / "selected_frame_indices.json", "w") as f:
        json.dump(selected_frame_indices.tolist(), f, indent=2)

    # Save statistics
    with open(output_path / "statistics.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"Results saved to {args.output_dir}")
    print(f"  - selected_frame_indices.npy/json")
    print(f"  - statistics.json\n")

    # Step 7: Print summary
    print("="*80)
    print("Frame-level Coreset Selection Complete!")
    print("="*80)
    print(f"Total frames: {stats['n_total_frames']}")
    print(f"Selected frames: {stats['n_selected_frames']} ({args.percentage}%)")
    print(f"Frame reduction: {stats['frame_reduction_percentage']:.1f}%")
    print(f"Total episodes: {stats['n_total_episodes']}")
    print(f"Episodes with selected frames: {stats['n_episodes_with_selected_frames']}")

    if args.algorithm == "k_center_greedy":
        print(f"\nK-Center Greedy Statistics:")
        print(f"  Coverage radius: {stats['k_center_stats']['final_coverage_radius']:.4f}")
        print(f"  Avg diversity: {stats['k_center_stats']['avg_min_distance_within_coreset']:.4f}")

    print(f"\nOutput directory: {args.output_dir}")
    print("="*80)


if __name__ == "__main__":
    main()
