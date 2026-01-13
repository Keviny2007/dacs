#!/usr/bin/env python3
"""
Visualize coreset samples by showing their frames and action errors.
"""

import argparse
import json
import numpy as np
from pathlib import Path
import sys

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from dacs.dataset import load_lerobot_dataset
from dacs.scorer import visualize_scores
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def main():
    parser = argparse.ArgumentParser(description="Visualize coreset samples")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/scored_data",
        help="Directory with scored data",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=10,
        help="Number of samples to visualize",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="aloha_static_coffee",
        help="Dataset name",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Max samples (should match what was used in scoring)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    
    # Load scores and indices
    with open(output_dir / "all_scores.json", "r") as f:
        score_data = json.load(f)
    
    indices = np.array(score_data["indices"])
    scores = np.array(score_data["scores"])
    
    # Load coreset indices
    coreset_indices = np.load(output_dir / "coreset_indices.npy")
    coreset_set = set(coreset_indices)

    # Generate score distribution and temporal visualizations without rerunning main.py
    print("\nGenerating score visualizations...")
    visualize_scores(
        scores=scores,
        selected_indices=coreset_indices,
        output_path=str(output_dir / "score_distribution.png"),
        temporal_output_path=str(output_dir / "score_temporal.png"),
    )
    
    print(f"Total samples: {len(indices)}")
    print(f"Coreset size: {len(coreset_indices)}")
    
    # Get samples IN the coreset (hardest)
    coreset_mask = np.isin(indices, coreset_indices)
    coreset_positions = np.where(coreset_mask)[0]
    coreset_sample_indices = indices[coreset_positions]
    coreset_sample_scores = scores[coreset_positions]

    # Randomly sample from coreset
    num_to_sample = min(args.num_samples, len(coreset_sample_indices))
    random_coreset_order = np.random.choice(len(coreset_sample_indices), size=num_to_sample, replace=False)
    top_coreset_indices = coreset_sample_indices[random_coreset_order]
    top_coreset_scores = coreset_sample_scores[random_coreset_order]

    print(f"\nRandom {num_to_sample} samples IN coreset:")
    for i, (idx, score) in enumerate(zip(top_coreset_indices, top_coreset_scores)):
        print(f"{i+1}. Index: {idx}, Score: {score:.4f}")
    
    # Get samples NOT in the coreset (easiest)
    excluded_mask = ~coreset_mask
    excluded_positions = np.where(excluded_mask)[0]
    excluded_sample_indices = indices[excluded_positions]
    excluded_sample_scores = scores[excluded_positions]

    # Randomly sample from excluded
    num_excluded_to_sample = min(args.num_samples, len(excluded_sample_indices))
    random_excluded_order = np.random.choice(len(excluded_sample_indices), size=num_excluded_to_sample, replace=False)
    bottom_excluded_indices = excluded_sample_indices[random_excluded_order]
    bottom_excluded_scores = excluded_sample_scores[random_excluded_order]

    print(f"\nRandom {num_excluded_to_sample} samples EXCLUDED from coreset:")
    for i, (idx, score) in enumerate(zip(bottom_excluded_indices, bottom_excluded_scores)):
        print(f"{i+1}. Index: {idx}, Score: {score:.4f}")
    
    # Load dataset to get images
    print(f"\nLoading dataset to extract frames...")
    dataset = load_lerobot_dataset(
        dataset_name=args.dataset,
        image_size=224,
        max_samples=args.max_samples,
        normalize_actions=True,
    )
    
    # Create visualization - samples IN coreset
    num_samples = min(args.num_samples, len(top_coreset_indices))
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()
    
    for i in range(num_samples):
        idx = int(top_coreset_indices[i])
        score = top_coreset_scores[i]
        
        # Get sample and episode info
        sample = dataset[idx]
        raw_sample = dataset.lerobot_dataset[idx]
        episode_idx = int(raw_sample["episode_index"].item())
        frame_idx = int(raw_sample["frame_index"].item())
        
        image = sample["image"]
        
        # Denormalize image for display
        mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
        std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
        image = image.numpy() * std + mean
        image = np.clip(image, 0, 1)
        image = np.transpose(image, (1, 2, 0))
        
        # Plot
        axes[i].imshow(image)
        axes[i].set_title(f"Ep {episode_idx}, Frame {frame_idx}\nIdx: {idx}, Score: {score:.3f}", fontsize=9)
        axes[i].axis("off")
        
        # Green border for coreset samples
        rect = patches.Rectangle(
            (0, 0), 224, 224,
            linewidth=3, edgecolor='green', facecolor='none'
        )
        axes[i].add_patch(rect)
    
    plt.suptitle(f"Random Samples IN Coreset (Hard - High Prediction Error)", fontsize=14)
    plt.tight_layout()
    
    output_path = output_dir / "coreset_samples.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved coreset samples to {output_path}")
    
    # Show samples NOT in coreset (excluded)
    num_excluded = min(args.num_samples, len(bottom_excluded_indices))
    fig2, axes2 = plt.subplots(2, 5, figsize=(20, 8))
    axes2 = axes2.flatten()
    
    for i in range(num_excluded):
        idx = int(bottom_excluded_indices[i])
        score = bottom_excluded_scores[i]
        
        # Get sample and episode info
        sample = dataset[idx]
        raw_sample = dataset.lerobot_dataset[idx]
        episode_idx = int(raw_sample["episode_index"].item())
        frame_idx = int(raw_sample["frame_index"].item())
        
        image = sample["image"]
        
        # Denormalize
        mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
        std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
        image = image.numpy() * std + mean
        image = np.clip(image, 0, 1)
        image = np.transpose(image, (1, 2, 0))
        
        axes2[i].imshow(image)
        axes2[i].set_title(f"Ep {episode_idx}, Frame {frame_idx}\nIdx: {idx}, Score: {score:.3f}", fontsize=9)
        axes2[i].axis("off")
        
        # Red border for excluded samples
        rect = patches.Rectangle(
            (0, 0), 224, 224,
            linewidth=3, edgecolor='red', facecolor='none'
        )
        axes2[i].add_patch(rect)
    
    plt.suptitle(f"Random Samples EXCLUDED from Coreset (Easy - Low Prediction Error)", fontsize=14)
    plt.tight_layout()
    
    output_path2 = output_dir / "excluded_samples.png"
    plt.savefig(output_path2, dpi=150, bbox_inches='tight')
    print(f"Saved excluded samples to {output_path2}")


if __name__ == "__main__":
    main()
