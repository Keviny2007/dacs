#!/usr/bin/env python3
"""
Phase 2-3: Aggregate episodes and select coreset.

This script takes the frame-level CLIP embeddings from Phase 1, aggregates
them to episode-level representations, and uses K-Center Greedy algorithm
to select a diverse subset of episodes (coreset).

Usage:
    python scripts/select_episode_coreset.py \\
        --embeddings-dir outputs/libero_episode_coreset/clip_embeddings \\
        --output-dir outputs/libero_episode_coreset/selected \\
        --algorithm k_center_greedy \\
        --percentage 30.0 \\
        --aggregation mean \\
        --metric euclidean \\
        --seed 42

Output files:
    - {output_dir}/selected_episode_indices.{npy,json}: Selected episode IDs
    - {output_dir}/selected_frame_indices.npy: All frames in selected episodes
    - {output_dir}/episode_embeddings.npy: Aggregated episode embeddings
    - {output_dir}/episode_info.json: Mapping episode_id -> frame_indices
    - {output_dir}/statistics.json: Summary statistics
"""

import argparse
from pathlib import Path
import json
import numpy as np

from dacs.clip_encoder import load_embeddings
from dacs.episode_coreset import EpisodeCoresetSelector


def main():
    parser = argparse.ArgumentParser(
        description="Phase 2-3: Aggregate episodes and select coreset"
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
        default="outputs/libero_episode_coreset/selected",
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
        help="Percentage of episodes to select (0-100)",
    )
    parser.add_argument(
        "--aggregation",
        type=str,
        default="mean",
        choices=["mean", "max", "first"],
        help="Episode aggregation method",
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
    print("Phase 2-3: Episode Aggregation and Coreset Selection")
    print("="*80)
    print(f"Embeddings directory: {args.embeddings_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Algorithm: {args.algorithm}")
    print(f"Percentage: {args.percentage}%")
    print(f"Aggregation: {args.aggregation}")
    print(f"Metric: {args.metric}")
    print(f"Seed: {args.seed}")
    print("="*80 + "\n")

    # Step 1: Load embeddings and metadata from Phase 1
    print("Step 1: Loading embeddings and metadata from Phase 1...")
    embeddings_path = Path(args.embeddings_dir) / "frame_embeddings.h5"
    metadata_path = Path(args.embeddings_dir) / "frame_metadata.json"

    if not embeddings_path.exists():
        raise FileNotFoundError(
            f"Embeddings file not found: {embeddings_path}\n"
            "Please run scripts/extract_clip_embeddings.py first (Phase 1)"
        )

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {metadata_path}\n"
            "Please run scripts/extract_clip_embeddings.py first (Phase 1)"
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

    # Step 2: Create episode coreset selector
    print("Step 2: Creating episode coreset selector...")
    selector = EpisodeCoresetSelector(
        algorithm=args.algorithm,
        aggregation=args.aggregation,
        metric=args.metric,
        seed=args.seed,
    )
    print()

    # Step 3: Run complete pipeline (aggregation + selection)
    print("Step 3: Running episode aggregation and coreset selection...")
    results = selector.select_from_embeddings(
        frame_embeddings=frame_embeddings,
        frame_metadata=frame_metadata,
        k_percent=args.percentage,
        output_dir=args.output_dir,
    )
    print()

    # Step 4: Print summary
    print("="*80)
    print("Phase 2-3 Complete!")
    print("="*80)
    print(f"Total episodes: {results['n_episodes']}")
    print(f"Selected episodes: {results['n_selected_episodes']} ({args.percentage}%)")
    print(f"Total frames: {results['total_frames']}")
    print(f"Selected frames: {results['selected_frames']}")
    print(f"Frame reduction: {results['frame_reduction_percentage']:.1f}%")
    print(f"Avg episode length: {results['avg_episode_length']:.1f} frames")

    if args.algorithm == "k_center_greedy":
        print(f"\nK-Center Greedy Statistics:")
        print(f"  Coverage radius: {results['k_center_stats']['final_coverage_radius']:.4f}")
        print(f"  Avg diversity: {results['k_center_stats']['avg_min_distance_within_coreset']:.4f}")

    print(f"\nOutput directory: {args.output_dir}")
    print(f"  - selected_episode_indices.npy/json")
    print(f"  - selected_frame_indices.npy")
    print(f"  - episode_embeddings.npy")
    print(f"  - episode_info.json")
    print(f"  - statistics.json")

    print("\nNext step: Run Phase 4 with scripts/visualize_episode_coreset.py")
    print("="*80)

    # Optional: Run sanity checks
    if args.algorithm == "k_center_greedy":
        from dacs.episode_coreset import sanity_check_coreset

        # Get selected positions (indices in episode_embeddings array)
        episode_embeddings = results['episode_embeddings']
        all_episode_ids = sorted(results['episode_info'].keys())
        selected_episode_ids = results['selected_episodes']

        # Map episode IDs to positions
        episode_id_to_pos = {ep_id: pos for pos, ep_id in enumerate(all_episode_ids)}
        selected_positions = np.array([episode_id_to_pos[ep_id] for ep_id in selected_episode_ids])

        sanity_check_coreset(
            episode_embeddings=episode_embeddings,
            selected_episodes=selected_positions,
            metric=args.metric,
        )


if __name__ == "__main__":
    main()
