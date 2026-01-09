#!/usr/bin/env python3
"""
Phase 4: Visualize episode coreset.

This script generates comprehensive visualizations of the selected episode coreset
including t-SNE, PCA, distance distributions, coverage analysis, and sample episodes.

Usage:
    python scripts/visualize_episode_coreset.py \\
        --coreset-dir outputs/libero_episode_coreset/selected \\
        --embeddings-dir outputs/libero_episode_coreset/clip_embeddings \\
        --dataset /path/to/libero/dataset \\
        --output-dir outputs/libero_episode_coreset/visualizations \\
        --max-samples-viz 10

Output files:
    - {output_dir}/tsne_plot.png: t-SNE 2D projection
    - {output_dir}/pca_plot.png: PCA 2D projection
    - {output_dir}/distance_histograms.png: Distance distributions
    - {output_dir}/coverage_analysis.png: Coverage metrics
    - {output_dir}/sample_episodes.png: Sample episode frames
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
    """Generate t-SNE visualization of episode embeddings."""
    n_samples = len(embeddings)

    # Skip t-SNE if too few samples
    if n_samples < 3:
        print(f"⚠️  Skipping t-SNE: need at least 3 episodes, got {n_samples}")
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

    # Plot all episodes (gray)
    ax.scatter(
        coords[:, 0], coords[:, 1],
        c='lightgray', s=20, alpha=0.5, label='Not selected', zorder=1
    )

    # Plot selected episodes (red)
    selected_mask = np.isin(np.arange(len(embeddings)), selected_indices)
    ax.scatter(
        coords[selected_mask, 0], coords[selected_mask, 1],
        c='red', s=100, alpha=0.8, edgecolors='black',
        linewidths=1, label='Selected (coreset)', zorder=2
    )

    ax.set_title("t-SNE Visualization of Episode Embeddings", fontsize=16, fontweight='bold')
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
    """Generate PCA visualization of episode embeddings."""
    n_samples = len(embeddings)

    # Skip PCA if too few samples
    if n_samples < 3:
        print(f"⚠️  Skipping PCA: need at least 3 episodes, got {n_samples}")
        return

    print("Generating PCA plot...")

    # Reduce to 2D
    pca = PCA(n_components=2)
    coords = pca.fit_transform(embeddings)

    # Variance explained
    var_explained = pca.explained_variance_ratio_

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 10))

    # Plot all episodes (gray)
    ax.scatter(
        coords[:, 0], coords[:, 1],
        c='lightgray', s=20, alpha=0.5, label='Not selected', zorder=1
    )

    # Plot selected episodes (red)
    selected_mask = np.isin(np.arange(len(embeddings)), selected_indices)
    ax.scatter(
        coords[selected_mask, 0], coords[selected_mask, 1],
        c='red', s=100, alpha=0.8, edgecolors='black',
        linewidths=1, label='Selected (coreset)', zorder=2
    )

    ax.set_title("PCA Visualization of Episode Embeddings", fontsize=16, fontweight='bold')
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
             label='Selected (coreset)', color='red', edgecolor='black')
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
        print(f"⚠️  Skipping coverage analysis: need at least 3 episodes and 2 selected, got {n_samples} episodes and {k} selected")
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
    colors = ['red', 'gray']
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


def visualize_sample_episodes(
    dataset,
    episode_info: dict,
    selected_episodes: np.ndarray,
    output_path: Path,
    n_samples: int = 10,
):
    """Visualize first frames of selected vs random episodes."""
    print(f"Generating sample episodes visualization (n={n_samples})...")

    # Select random non-selected episodes for comparison
    all_episodes = np.array(list(episode_info.keys()))
    non_selected = np.setdiff1d(all_episodes, selected_episodes)

    n_selected_to_show = min(n_samples, len(selected_episodes))
    n_random_to_show = min(n_samples, len(non_selected))

    # Sample episodes
    np.random.seed(42)
    selected_sample = np.random.choice(selected_episodes, n_selected_to_show, replace=False)
    random_sample = np.random.choice(non_selected, n_random_to_show, replace=False)

    # Create figure
    fig, axes = plt.subplots(2, n_samples, figsize=(n_samples * 3, 6))

    # Top row: Selected episodes
    for i in range(n_samples):
        if i < len(selected_sample):
            ep_id = selected_sample[i]
            # Get first frame of episode
            first_frame_idx = episode_info[str(ep_id)][0]
            sample = dataset[first_frame_idx]
            image = sample["image"].permute(1, 2, 0).numpy()

            # Denormalize ImageNet
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            image = image * std + mean
            image = np.clip(image, 0, 1)

            axes[0, i].imshow(image)
            axes[0, i].set_title(f"Episode {ep_id}", fontsize=10)
        else:
            axes[0, i].axis('off')
        axes[0, i].set_xticks([])
        axes[0, i].set_yticks([])

    # Bottom row: Random episodes
    for i in range(n_samples):
        if i < len(random_sample):
            ep_id = random_sample[i]
            first_frame_idx = episode_info[str(ep_id)][0]
            sample = dataset[first_frame_idx]
            image = sample["image"].permute(1, 2, 0).numpy()

            # Denormalize ImageNet
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            image = image * std + mean
            image = np.clip(image, 0, 1)

            axes[1, i].imshow(image)
            axes[1, i].set_title(f"Episode {ep_id}", fontsize=10)
        else:
            axes[1, i].axis('off')
        axes[1, i].set_xticks([])
        axes[1, i].set_yticks([])

    # Row labels
    fig.text(0.01, 0.75, 'Selected\n(Coreset)', va='center', fontsize=12,
             fontweight='bold', rotation=90)
    fig.text(0.01, 0.25, 'Random\n(Non-selected)', va='center', fontsize=12,
             fontweight='bold', rotation=90)

    plt.suptitle("Sample Episodes: First Frame Comparison", fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0.02, 0, 1, 0.96])
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved sample episodes to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Phase 4: Visualize episode coreset"
    )
    parser.add_argument(
        "--coreset-dir",
        type=str,
        default="outputs/libero_episode_coreset/selected",
        help="Directory containing coreset results from Phase 2-3",
    )
    parser.add_argument(
        "--embeddings-dir",
        type=str,
        default="outputs/libero_episode_coreset/clip_embeddings",
        help="Directory containing embeddings from Phase 1",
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
        default="outputs/libero_episode_coreset/visualizations",
        help="Directory to save visualizations",
    )
    parser.add_argument(
        "--max-samples-viz",
        type=int,
        default=10,
        help="Maximum number of sample episodes to visualize",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="euclidean",
        choices=["euclidean", "cosine"],
        help="Distance metric (should match Phase 2-3)",
    )

    args = parser.parse_args()

    print("="*80)
    print("Phase 4: Episode Coreset Visualization")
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

    selected_episodes = np.load(coreset_dir / "selected_episode_indices.npy")
    episode_embeddings = np.load(coreset_dir / "episode_embeddings.npy")

    with open(coreset_dir / "episode_info.json") as f:
        episode_info = json.load(f)

    with open(coreset_dir / "statistics.json") as f:
        stats = json.load(f)

    print(f"Loaded {len(selected_episodes)} selected episodes")
    print(f"Episode embeddings shape: {episode_embeddings.shape}\n")

    # Map episode IDs to positions in embeddings array
    all_episode_ids = sorted([int(k) for k in episode_info.keys()])
    episode_id_to_pos = {ep_id: pos for pos, ep_id in enumerate(all_episode_ids)}
    selected_positions = np.array([episode_id_to_pos[ep_id] for ep_id in selected_episodes])

    # Generate visualizations
    print("Generating visualizations...")
    print()

    # 1. t-SNE
    visualize_tsne(
        embeddings=episode_embeddings,
        selected_indices=selected_positions,
        output_path=output_dir / "tsne_plot.png",
    )

    # 2. PCA
    visualize_pca(
        embeddings=episode_embeddings,
        selected_indices=selected_positions,
        output_path=output_dir / "pca_plot.png",
    )

    # 3. Distance histograms
    visualize_distance_distribution(
        embeddings=episode_embeddings,
        selected_indices=selected_positions,
        output_path=output_dir / "distance_histograms.png",
        metric=args.metric,
    )

    # 4. Coverage analysis
    visualize_coverage_analysis(
        embeddings=episode_embeddings,
        selected_indices=selected_positions,
        output_path=output_dir / "coverage_analysis.png",
        metric=args.metric,
    )

    # 5. Sample episodes
    print("Loading dataset for sample episode visualization...")
    # Skip action normalization (we only need images, not actions)
    dataset = load_lerobot_dataset(
        dataset_name=args.dataset,
        normalize_actions=False,  # Skip expensive action statistics computation
    )

    visualize_sample_episodes(
        dataset=dataset,
        episode_info=episode_info,
        selected_episodes=selected_episodes,
        output_path=output_dir / "sample_episodes.png",
        n_samples=args.max_samples_viz,
    )

    # Summary
    print("\n" + "="*80)
    print("Phase 4 Complete!")
    print("="*80)
    print(f"Generated {5} visualizations:")
    print(f"  1. tsne_plot.png - t-SNE 2D projection")
    print(f"  2. pca_plot.png - PCA 2D projection")
    print(f"  3. distance_histograms.png - Distance distributions")
    print(f"  4. coverage_analysis.png - Coverage metrics vs random")
    print(f"  5. sample_episodes.png - Sample episode frames")
    print(f"\nAll saved to: {args.output_dir}")
    print("="*80)


if __name__ == "__main__":
    main()
