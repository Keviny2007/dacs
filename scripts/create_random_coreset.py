#!/usr/bin/env python3
"""
Create a random coreset by sampling frames or episodes from the dataset.
This serves as a baseline to compare against DACS-based coreset selection.
"""

import numpy as np
from pathlib import Path
import argparse


def create_random_frame_coreset(
    total_frames: int,
    percentage: float,
    output_path: Path,
    seed: int = 42
):
    """
    Create a random coreset by sampling a percentage of frames.
    
    Args:
        total_frames: Total number of frames in the dataset
        percentage: Percentage of frames to sample (0-100)
        output_path: Path to save the coreset indices
        seed: Random seed for reproducibility
    """
    np.random.seed(seed)
    
    # Calculate number of frames to sample
    n_samples = int(total_frames * (percentage / 100))
    
    print(f"Creating random frame coreset:")
    print(f"  Total frames: {total_frames:,}")
    print(f"  Percentage: {percentage}%")
    print(f"  Sampled frames: {n_samples:,}")
    
    # Random sample without replacement
    coreset_indices = np.random.choice(total_frames, size=n_samples, replace=False)
    coreset_indices = np.sort(coreset_indices)  # Sort for consistency
    
    # Save to file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, coreset_indices)
    
    print(f"  Saved to: {output_path}")
    print(f"  Min index: {coreset_indices.min()}")
    print(f"  Max index: {coreset_indices.max()}")
    
    return coreset_indices


def create_random_episode_coreset(
    dataset_path: str,
    percentage: float,
    output_path: Path,
    seed: int = 42
):
    """
    Create a random coreset by sampling entire episodes.
    
    Args:
        dataset_path: Path or repo_id of the dataset
        percentage: Percentage of episodes to sample (0-100)
        output_path: Path to save the coreset frame indices
        seed: Random seed for reproducibility
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    
    np.random.seed(seed)
    
    print(f"Loading dataset: {dataset_path}")
    dataset = LeRobotDataset(dataset_path)
    episodes = dataset.meta.episodes
    
    total_episodes = len(episodes)
    n_episodes = int(total_episodes * (percentage / 100))
    
    print(f"\nCreating random episode coreset:")
    print(f"  Total episodes: {total_episodes:,}")
    print(f"  Percentage: {percentage}%")
    print(f"  Sampled episodes: {n_episodes:,}")
    
    # Random sample episodes
    selected_episode_ids = np.random.choice(total_episodes, size=n_episodes, replace=False)
    selected_episode_ids = np.sort(selected_episode_ids)
    
    # Get all frame indices from selected episodes
    coreset_indices = []
    for ep_id in selected_episode_ids:
        ep_start = episodes[ep_id]['from']
        ep_end = episodes[ep_id]['to']
        coreset_indices.extend(range(ep_start, ep_end))
    
    coreset_indices = np.array(coreset_indices)
    
    print(f"  Selected episodes: {list(selected_episode_ids[:10])}{'...' if len(selected_episode_ids) > 10 else ''}")
    print(f"  Total frames in coreset: {len(coreset_indices):,}")
    print(f"  Frame coverage: {len(coreset_indices) / len(dataset) * 100:.1f}%")
    
    # Save to file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, coreset_indices)
    
    print(f"  Saved to: {output_path}")
    
    return coreset_indices


def main():
    parser = argparse.ArgumentParser(
        description="Create a random coreset for baseline comparison (frames or episodes)"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["frame", "episode"],
        default="frame",
        help="Sampling mode: 'frame' for random frames, 'episode' for random episodes"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="HuggingFaceVLA/libero",
        help="Dataset repo_id or path (required for episode mode)"
    )
    parser.add_argument(
        "--total-frames",
        type=int,
        default=273465,
        help="Total number of frames in the dataset (for frame mode)"
    )
    parser.add_argument(
        "--percentage",
        type=float,
        default=30.0,
        help="Percentage of frames/episodes to sample (0-100)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for coreset indices (auto-generated if not provided)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    
    args = parser.parse_args()
    
    # Auto-generate output filename if not provided
    if args.output is None:
        mode_suffix = "frames" if args.mode == "frame" else "episodes"
        args.output = f"outputs/scored_data/random_coreset_{int(args.percentage)}pct_{mode_suffix}.npy"
    
    output_path = Path(args.output)
    
    if args.mode == "frame":
        create_random_frame_coreset(
            total_frames=args.total_frames,
            percentage=args.percentage,
            output_path=output_path,
            seed=args.seed
        )
    else:  # episode mode
        create_random_episode_coreset(
            dataset_path=args.dataset,
            percentage=args.percentage,
            output_path=output_path,
            seed=args.seed
        )


if __name__ == "__main__":
    main()
