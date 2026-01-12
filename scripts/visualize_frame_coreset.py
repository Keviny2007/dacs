#!/usr/bin/env python3
"""
Visualize frame-level coreset.

This script generates comprehensive visualizations of the selected frame coreset
including t-SNE, PCA, distance distributions, coverage analysis, and sample frames.

Usage:
    python scripts/visualize_frame_coreset.py \
        --coreset-dir outputs/libero_frame_coreset/selected \
        --embeddings-dir outputs/libero_episode_coreset/clip_embeddings \
        --dataset /path/to/libero/dataset \
        --output-dir outputs/libero_frame_coreset/visualizations \
        --max-samples-viz 20

Output files:
    - {output_dir}/tsne_plot.png: t-SNE 2D projection
    - {output_dir}/pca_plot.png: PCA 2D projection
    - {output_dir}/distance_histograms.png: Distance distributions
    - {output_dir}/coverage_analysis.png: Coverage metrics
    - {output_dir}/sample_frames.png: Sample frames comparison
"""

import argparse
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

from dacs.coreset_algorithms import compute_min_distances
from dacs.dataset import load_lerobot_dataset


def visualize_tsne(
    embeddings: np.ndarray,
    selected_indices: np.ndarray,
    output_path: Path,
    perplexity: int = 30,
):
    """Generate t-SNE visualization of frame embeddings."""
    n_samples = len(embeddings)

    # Skip t-SNE if too few samples
    if n_samples < 3:
        print(f"⚠️  Skipping t-SNE: need at least 3 frames, got {n_samples}")
        return

    # Adjust perplexity for small datasets
    # Perplexity must be less than n_samples
    adjusted_perplexity = min(perplexity, n_samples - 1)
    adjusted_perplexity = max(1, adjusted_perplexity)  # At least 1

    print(f"Generating t-SNE plot (n_samples={n_samples}, perplexity={adjusted_perplexity})...")

    # Reduce to 2D
    tsne = TSNE(n_components=2, random_state=42, perplexity=adjusted_perplexity)
    coords = tsne.fit_transform(embeddings)

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 10))

    # Plot all frames (gray)
    ax.scatter(
        coords[:, 0], coords[:, 1],
        c='lightgray', s=20, alpha=0.5, label='Not selected', zorder=1
    )

    # Plot selected frames (blue)
    selected_mask = np.isin(np.arange(len(embeddings)), selected_indices)
    ax.scatter(
        coords[selected_mask, 0], coords[selected_mask, 1],
        c='blue', s=100, alpha=0.8, edgecolors='black',
        linewidths=1, label='Selected (coreset)', zorder=2
    )

    ax.set_title("t-SNE Visualization of Frame Embeddings", fontsize=16, fontweight='bold')
    ax.set_xlabel("t-SNE Dimension 1", fontsize=12)
    ax.set_ylabel("t-SNE Dimension 2", fontsize=12)
    ax.legend(fontsize=12, loc='upper right')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved t-SNE plot to {output_path}")


def visualize_pca(
    embeddings: np.ndarray,
    selected_indices: np.ndarray,
    output_path: Path,
):
    """Generate PCA visualization of frame embeddings."""
    n_samples = len(embeddings)

    # Skip PCA if too few samples
    if n_samples < 3:
        print(f"⚠️  Skipping PCA: need at least 3 frames, got {n_samples}")
        return

    print("Generating PCA plot...")

    # Reduce to 2D
    pca = PCA(n_components=2)
    coords = pca.fit_transform(embeddings)

    # Variance explained
    var_explained = pca.explained_variance_ratio_

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 10))

    # Plot all frames (gray)
    ax.scatter(
        coords[:, 0], coords[:, 1],
        c='lightgray', s=20, alpha=0.5, label='Not selected', zorder=1
    )

    # Plot selected frames (blue)
    selected_mask = np.isin(np.arange(len(embeddings)), selected_indices)
    ax.scatter(
        coords[selected_mask, 0], coords[selected_mask, 1],
        c='blue', s=100, alpha=0.8, edgecolors='black',
        linewidths=1, label='Selected (coreset)', zorder=2
    )

    ax.set_title("PCA Visualization of Frame Embeddings", fontsize=16, fontweight='bold')
    ax.set_xlabel(f"PC1 ({var_explained[0]*100:.1f}% variance)", fontsize=12)
    ax.set_ylabel(f"PC2 ({var_explained[1]*100:.1f}% variance)", fontsize=12)
    ax.legend(fontsize=12, loc='upper right')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved PCA plot to {output_path}")


def visualize_distance_distribution(
    embeddings: np.ndarray,
    selected_indices: np.ndarray,
    output_path: Path,
    metric: str = "euclidean",
):
    """Generate distance distribution histograms."""
    print("Generating distance distribution plots...")

    # Compute min distances to coreset
    coreset_embeddings = embeddings[selected_indices]
    min_dists = compute_min_distances(embeddings, coreset_embeddings, metric=metric)

    selected_mask = np.isin(np.arange(len(embeddings)), selected_indices)

    # Create figure with 2 subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Subplot 1: Histogram
    ax1.hist(min_dists[~selected_mask], bins=50, alpha=0.7,
             label='Non-selected', color='gray', edgecolor='black')
    ax1.hist(min_dists[selected_mask], bins=50, alpha=0.7,
             label='Selected (coreset)', color='blue', edgecolor='black')
    ax1.set_xlabel("Distance to Nearest Coreset Member", fontsize=12)
    ax1.set_ylabel("Count", fontsize=12)
    ax1.set_title("Distance Distribution", fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(alpha=0.3)

    # Subplot 2: Box plot
    data_to_plot = [min_dists[~selected_mask], min_dists[selected_mask]]
    positions = [1, 2]
    ax2.boxplot(data_to_plot, positions=positions, widths=0.6,
                patch_artist=True,
                boxprops=dict(facecolor='lightblue', alpha=0.7),
                medianprops=dict(color='red', linewidth=2))
    ax2.set_xticks(positions)
    ax2.set_xticklabels(['Non-selected', 'Selected'], fontsize=11)
    ax2.set_ylabel("Distance to Nearest Coreset Member", fontsize=12)
    ax2.set_title("Distance Distribution (Box Plot)", fontsize=14, fontweight='bold')
    ax2.grid(alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved distance distribution to {output_path}")


def visualize_coverage_analysis(
    embeddings: np.ndarray,
    selected_indices: np.ndarray,
    output_path: Path,
    metric: str = "euclidean",
    n_random_trials: int = 5,
):
    """Generate coverage analysis comparing K-Center vs Random."""
    n_samples = len(embeddings)
    k = len(selected_indices)

    # Skip if too few samples for meaningful comparison
    if n_samples < 3 or k < 2:
        print(f"⚠️  Skipping coverage analysis: need at least 3 frames and 2 selected, got {n_samples} frames and {k} selected")
        return

    print("Generating coverage analysis...")

    from dacs.coreset_algorithms import compute_coverage_radius, RandomSampling

    # K-Center Greedy coverage
    kcg_coverage = compute_coverage_radius(embeddings, selected_indices, metric=metric)

    # Random sampling baseline (average over trials)
    random_coverages = []
    for seed in range(n_random_trials):
        rs = RandomSampling(seed=42 + seed)
        rs_selected, _ = rs.select_coreset(embeddings, k, show_progress=False)
        rs_coverage = compute_coverage_radius(embeddings, rs_selected, metric=metric)
        random_coverages.append(rs_coverage)

    avg_random_coverage = np.mean(random_coverages)
    std_random_coverage = np.std(random_coverages)

    # Improvement
    improvement = ((avg_random_coverage - kcg_coverage) / avg_random_coverage) * 100

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))

    # Bar plot
    methods = ['K-Center\nGreedy', 'Random\nSampling']
    coverages = [kcg_coverage, avg_random_coverage]
    colors = ['blue', 'gray']
    bars = ax.bar(methods, coverages, color=colors, alpha=0.7, edgecolor='black', width=0.5)

    # Add error bar for random sampling
    ax.errorbar([1], [avg_random_coverage], yerr=[std_random_coverage],
                fmt='none', color='black', capsize=10, capthick=2)

    # Add value labels
    for i, (method, coverage) in enumerate(zip(methods, coverages)):
        ax.text(i, coverage + 0.05, f'{coverage:.3f}',
                ha='center', va='bottom', fontsize=12, fontweight='bold')

    # Add improvement text
    ax.text(0.5, max(coverages) * 0.9,
            f'Improvement: {improvement:.1f}%',
            ha='center', fontsize=14, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

    ax.set_ylabel("Coverage Radius (Max Distance to Coreset)", fontsize=12)
    ax.set_title("Coverage Analysis: K-Center Greedy vs Random Sampling",
                 fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved coverage analysis to {output_path}")
    print(f"  K-Center Greedy: {kcg_coverage:.4f}")
    print(f"  Random Sampling: {avg_random_coverage:.4f} ± {std_random_coverage:.4f}")
    print(f"  Improvement: {improvement:.1f}%")


def visualize_sample_frames(
    dataset,
    frame_metadata: list,
    selected_frame_indices: np.ndarray,
    output_path: Path,
    n_samples: int = 20,
):
    """Visualize selected vs random frames."""
    print(f"Generating sample frames visualization (n={n_samples})...")

    # Select random non-selected frames for comparison
    all_frames = np.arange(len(frame_metadata))
    non_selected = np.setdiff1d(all_frames, selected_frame_indices)

    n_selected_to_show = min(n_samples, len(selected_frame_indices))
    n_random_to_show = min(n_samples, len(non_selected))

    # Sample frames
    np.random.seed(42)
    selected_sample = np.random.choice(selected_frame_indices, n_selected_to_show, replace=False)
    random_sample = np.random.choice(non_selected, n_random_to_show, replace=False)

    # Create figure (2 rows)
    n_cols = n_samples
    fig, axes = plt.subplots(2, n_cols, figsize=(n_cols * 2, 4))

    # Top row: Selected frames
    for i in range(n_cols):
        if i < len(selected_sample):
            frame_idx = selected_sample[i]
            sample = dataset[int(frame_idx)]
            image = sample["image"].permute(1, 2, 0).numpy()

            # Denormalize ImageNet
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            image = image * std + mean
            image = np.clip(image, 0, 1)

            axes[0, i].imshow(image)
            ep_idx = frame_metadata[frame_idx]["episode_index"]
            axes[0, i].set_title(f"F{frame_idx}\n(Ep{ep_idx})", fontsize=8)
        else:
            axes[0, i].axis('off')
        axes[0, i].set_xticks([])
        axes[0, i].set_yticks([])

    # Bottom row: Random frames
    for i in range(n_cols):
        if i < len(random_sample):
            frame_idx = random_sample[i]
            sample = dataset[int(frame_idx)]
            image = sample["image"].permute(1, 2, 0).numpy()

            # Denormalize ImageNet
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            image = image * std + mean
            image = np.clip(image, 0, 1)

            axes[1, i].imshow(image)
            ep_idx = frame_metadata[frame_idx]["episode_index"]
            axes[1, i].set_title(f"F{frame_idx}\n(Ep{ep_idx})", fontsize=8)
        else:
            axes[1, i].axis('off')
        axes[1, i].set_xticks([])
        axes[1, i].set_yticks([])

    # Row labels
    fig.text(0.01, 0.75, 'Selected\n(Coreset)', va='center', fontsize=12,
             fontweight='bold', rotation=90)
    fig.text(0.01, 0.25, 'Random\n(Non-selected)', va='center', fontsize=12,
             fontweight='bold', rotation=90)

    plt.suptitle("Sample Frames Comparison", fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0.02, 0, 1, 0.96])
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved sample frames to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Visualize frame-level coreset"
    )
    parser.add_argument(
        "--coreset-dir",
        type=str,
        default="outputs/libero_frame_coreset/selected",
        help="Directory containing coreset results",
    )
    parser.add_argument(
        "--embeddings-dir",
        type=str,
        default="outputs/libero_episode_coreset/clip_embeddings",
        help="Directory containing embeddings",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Dataset name or path for loading images",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/libero_frame_coreset/visualizations",
        help="Directory to save visualizations",
    )
    parser.add_argument(
        "--max-samples-viz",
        type=int,
        default=20,
        help="Maximum number of sample frames to visualize",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="euclidean",
        choices=["euclidean", "cosine"],
        help="Distance metric (should match selection script)",
    )

    args = parser.parse_args()

    print("="*80)
    print("Frame-level Coreset Visualization")
    print("="*80)
    print(f"Coreset directory: {args.coreset_dir}")
    print(f"Output directory: {args.output_dir}")
    print("="*80 + "\n")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load coreset results
    print("Loading coreset results...")
    coreset_dir = Path(args.coreset_dir)

    selected_frame_indices = np.load(coreset_dir / "selected_frame_indices.npy")

    with open(coreset_dir / "statistics.json") as f:
        stats = json.load(f)

    # Load embeddings
    print("Loading embeddings...")
    embeddings_dir = Path(args.embeddings_dir)

    from dacs.clip_encoder import load_embeddings
    frame_embeddings, indices, embed_metadata = load_embeddings(
        str(embeddings_dir / "frame_embeddings.h5")
    )

    with open(embeddings_dir / "frame_metadata.json") as f:
        frame_metadata = json.load(f)

    print(f"Loaded {len(selected_frame_indices)} selected frames")
    print(f"Frame embeddings shape: {frame_embeddings.shape}\n")

    # Map frame indices to positions in embeddings array
    # indices array maps position -> frame_idx
    # We need to create position mapping for selected frames
    frame_idx_to_pos = {frame_idx: pos for pos, frame_idx in enumerate(indices)}
    selected_positions = np.array([frame_idx_to_pos[frame_idx] for frame_idx in selected_frame_indices])

    # Generate visualizations
    print("Generating visualizations...")
    print()

    # 1. t-SNE
    visualize_tsne(
        embeddings=frame_embeddings,
        selected_indices=selected_positions,
        output_path=output_dir / "tsne_plot.png",
    )

    # 2. PCA
    visualize_pca(
        embeddings=frame_embeddings,
        selected_indices=selected_positions,
        output_path=output_dir / "pca_plot.png",
    )

    # 3. Distance histograms
    visualize_distance_distribution(
        embeddings=frame_embeddings,
        selected_indices=selected_positions,
        output_path=output_dir / "distance_histograms.png",
        metric=args.metric,
    )

    # 4. Coverage analysis
    visualize_coverage_analysis(
        embeddings=frame_embeddings,
        selected_indices=selected_positions,
        output_path=output_dir / "coverage_analysis.png",
        metric=args.metric,
    )

    # 5. Sample frames
    print("Loading dataset for sample frame visualization...")
    # Skip action normalization (we only need images, not actions)
    dataset = load_lerobot_dataset(
        dataset_name=args.dataset,
        normalize_actions=False,  # Skip expensive action statistics computation
    )

    visualize_sample_frames(
        dataset=dataset,
        frame_metadata=frame_metadata,
        selected_frame_indices=selected_frame_indices,
        output_path=output_dir / "sample_frames.png",
        n_samples=args.max_samples_viz,
    )

    # Summary
    print("\n" + "="*80)
    print("Frame-level Coreset Visualization Complete!")
    print("="*80)
    print(f"Generated {5} visualizations:")
    print(f"  1. tsne_plot.png - t-SNE 2D projection")
    print(f"  2. pca_plot.png - PCA 2D projection")
    print(f"  3. distance_histograms.png - Distance distributions")
    print(f"  4. coverage_analysis.png - Coverage metrics vs random")
    print(f"  5. sample_frames.png - Sample frame comparison")
    print(f"\nAll saved to: {args.output_dir}")
    print("="*80)


if __name__ == "__main__":
    main()
