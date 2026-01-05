#!/usr/bin/env python3
"""
DACS Phase 2: Score Dataset and Select Coreset

This script loads a trained proxy model and scores all samples
in the dataset based on "Action Error" (prediction difficulty).
The top-k% hardest samples are selected to form the coreset.

Usage:
    python scripts/score_dataset.py \
        --checkpoint outputs/proxy_model/final_model.pt \
        --output-dir scored_data

    # Custom top-k percentage
    python scripts/score_dataset.py \
        --checkpoint outputs/proxy_model/final_model.pt \
        --top-k 20

    # Use synthetic data for testing
    python scripts/score_dataset.py --synthetic --num-samples 5000
"""

import argparse
import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import yaml
import torch
import numpy as np

from dacs.dataset import load_lerobot_dataset, SyntheticDataset, create_dataloader
from dacs.model import ProxyModel
from dacs.scorer import ActionScorer, score_and_select_coreset, visualize_scores


def load_checkpoint(checkpoint_path: str, device: str) -> tuple:
    """Load model checkpoint and config."""
    checkpoint = torch.load(checkpoint_path, map_location=device)

    config = checkpoint.get("config", {})
    model_config = config.get("model", {})

    # Create model
    model = ProxyModel(
        action_dim=model_config.get("action_dim", 7),
        hidden_dim=model_config.get("hidden_dim", 512),
        pretrained=False,  # Will load weights from checkpoint
    )

    # Load weights
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded checkpoint from {checkpoint_path}")
    print(f"  Training steps: {checkpoint.get('global_step', 'unknown')}")

    return model, config


def get_device(config: dict) -> str:
    """Determine the best available device."""
    device_config = config.get("device", "cuda")

    if device_config == "cuda" and torch.cuda.is_available():
        return "cuda"
    elif device_config == "mps" and torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


def main():
    parser = argparse.ArgumentParser(description="Score Dataset and Select Coreset")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/proxy_model/final_model.pt",
        help="Path to trained proxy model checkpoint",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/scored_data",
        help="Output directory for scores and coreset indices",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional config override (uses checkpoint config by default)",
    )
    parser.add_argument(
        "--top-k",
        type=float,
        default=30.0,
        help="Percentage of hardest samples to select (0-100)",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="action_error",
        choices=["action_error"],
        help="Scoring metric",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use synthetic data for testing",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=10000,
        help="Number of synthetic samples (only with --synthetic)",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Maximum number of episodes to load",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Generate score distribution visualization",
    )
    args = parser.parse_args()

    # Determine device first
    temp_config = {}
    if args.config:
        with open(args.config, "r") as f:
            temp_config = yaml.safe_load(f)
    device = get_device(temp_config)
    print(f"Using device: {device}")

    # Load checkpoint and model
    checkpoint_path = project_root / args.checkpoint
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        print("Please train the proxy model first using: python scripts/train_proxy.py")
        sys.exit(1)

    model, config = load_checkpoint(str(checkpoint_path), device)
    model = model.to(device)

    # Override config if provided
    if args.config:
        with open(args.config, "r") as f:
            config.update(yaml.safe_load(f))

    # Update scoring config
    if "scoring" not in config:
        config["scoring"] = {}
    config["scoring"]["top_k_percent"] = args.top_k
    config["scoring"]["metric"] = args.metric

    # Create output directory
    output_dir = project_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    data_config = config.get("data", {})
    model_config = config.get("model", {})

    if args.synthetic:
        print(f"\nUsing synthetic dataset with {args.num_samples} samples")
        dataset = SyntheticDataset(
            num_samples=args.num_samples,
            image_size=data_config.get("image_size", 224),
            action_dim=model_config.get("action_dim", 7),
        )
    else:
        dataset_name = data_config.get("dataset_name", "aloha_static_coffee")
        print(f"\nLoading dataset: {dataset_name}")

        dataset = load_lerobot_dataset(
            dataset_name=dataset_name,
            image_size=data_config.get("image_size", 224),
            max_samples=args.max_episodes,
            normalize_actions=data_config.get("normalize_actions", True),
        )

    print(f"Dataset size: {len(dataset)} samples")

    # Score and select coreset
    print("\n" + "=" * 60)
    print("Phase 2: Scoring Dataset")
    print("=" * 60 + "\n")

    indices, scores, selected_indices = score_and_select_coreset(
        model=model,
        dataset=dataset,
        config=config,
        device=device,
        output_dir=str(output_dir),
    )

    # Generate visualization if requested
    if args.visualize:
        print("\nGenerating visualization...")
        vis_path = output_dir / "score_distribution.png"
        visualize_scores(scores, selected_indices, str(vis_path))

    print("\n" + "=" * 60)
    print("Scoring Complete!")
    print("=" * 60)
    print(f"Total samples scored: {len(indices)}")
    print(f"Coreset size: {len(selected_indices)} ({args.top_k}%)")
    print(f"Results saved to: {output_dir}/")
    print(f"  - all_scores.json: All sample scores")
    print(f"  - coreset_indices.npy: Selected coreset indices")
    print(f"  - stats.json: Summary statistics")

    # Print sample analysis
    print("\n--- Sample Analysis ---")
    print(f"Easiest sample score: {scores.min():.4f}")
    print(f"Hardest sample score: {scores.max():.4f}")
    print(f"Mean score: {scores.mean():.4f}")
    print(f"Coreset threshold: {np.sort(scores)[-len(selected_indices)]:.4f}")


if __name__ == "__main__":
    main()
