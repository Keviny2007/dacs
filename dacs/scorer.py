"""
Action Scorer for DACS Phase 2.

Computes "Dynamics Surprise" scores for each training sample using the
trained proxy model. High scores indicate "hard" samples that should be
included in the coreset.
"""

import os
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm
import json

from dacs.model import ProxyModel, ProxyModelDiscrete


class ActionScorer:
    """
    Scores training samples by action prediction error.

    After the proxy model is trained, this class runs inference over the
    entire dataset and computes a "surprise score" for each sample.

    Supported scoring metrics:
    1. Action Error (L2): How much the proxy's prediction differs from ground truth
    2. Action Entropy: How uncertain the proxy is about the action (discrete model only)
    3. Temporal Surprise: Action change + visual reconstruction error
    """

    def __init__(
        self,
        model: ProxyModel,
        device: str = "cuda",
        metric: str = "action_error",
        lambda_recon: float = 1.0,
    ):
        """
        Args:
            model: Trained proxy model
            device: Device to run scoring on
            metric: Scoring metric ("action_error", "action_entropy", or "temporal_surprise")
            lambda_recon: Weight for reconstruction error in temporal_surprise metric
        """
        self.model = model
        self.device = device
        self.metric = metric
        self.lambda_recon = lambda_recon

        self.model.eval()
        self.model.to(device)

    def score_dataset(
        self,
        dataloader: DataLoader,
        show_progress: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Score all samples in the dataset.

        Args:
            dataloader: DataLoader for the dataset to score
            show_progress: Whether to show a progress bar

        Returns:
            Tuple of:
                - indices: Sample indices [N]
                - scores: Surprise scores [N]
        """
        all_indices = []
        all_scores = []

        iterator = tqdm(dataloader, desc="Scoring samples") if show_progress else dataloader

        with torch.no_grad():
            for batch in iterator:
                images = batch["image"].to(self.device)
                target_actions = batch["action"].to(self.device)
                indices = batch["index"]

                # Compute scores based on metric
                if self.metric == "action_error":
                    scores = self._compute_action_error(images, target_actions)
                elif self.metric == "action_entropy":
                    if isinstance(self.model, ProxyModelDiscrete):
                        scores = self.model.compute_entropy(images)
                    else:
                        raise ValueError(
                            "action_entropy metric requires ProxyModelDiscrete"
                        )
                elif self.metric == "temporal_surprise":
                    # Need temporal context
                    if "prev_image" not in batch or "next_image" not in batch:
                        raise ValueError(
                            "temporal_surprise metric requires dataset with temporal context. "
                            "Set return_temporal=True in dataset."
                        )
                    prev_images = batch["prev_image"].to(self.device)
                    next_images = batch["next_image"].to(self.device)
                    prev_actions = batch["prev_action"].to(self.device)
                    scores = self._compute_temporal_surprise(
                        images, target_actions, prev_images, next_images, prev_actions
                    )
                else:
                    raise ValueError(f"Unknown metric: {self.metric}")

                all_indices.extend(indices.cpu().numpy())
                all_scores.extend(scores.cpu().numpy())

        return np.array(all_indices), np.array(all_scores)

    def _compute_action_error(
        self,
        images: torch.Tensor,
        target_actions: torch.Tensor,
    ) -> torch.Tensor:
        """Compute L2 action prediction error."""
        predicted_actions = self.model(images)
        error = torch.norm(predicted_actions - target_actions, p=2, dim=1)
        return error

    def _compute_temporal_surprise(
        self,
        images: torch.Tensor,
        actions: torch.Tensor,
        prev_images: torch.Tensor,
        next_images: torch.Tensor,
        prev_actions: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute temporal surprise score.

        S(x_t) = ||a_t - a_{t-1}|| + λ * ||x_t - Interp(x_{t-1}, x_{t+1})||

        Args:
            images: Current observations [B, C, H, W]
            actions: Current actions [B, action_dim]
            prev_images: Previous observations [B, C, H, W]
            next_images: Next observations [B, C, H, W]
            prev_actions: Previous actions [B, action_dim]

        Returns:
            Surprise scores [B]
        """
        # 1. Action change: ||a_t - a_{t-1}||
        action_change = torch.norm(actions - prev_actions, p=2, dim=1)

        # 2. Reconstruction error: ||x_t - Interp(x_{t-1}, x_{t+1})||
        # Simple linear interpolation in pixel space
        interpolated = 0.5 * (prev_images + next_images)
        reconstruction_error = torch.norm(
            (images - interpolated).flatten(1), p=2, dim=1
        )

        # Combined score
        surprise_score = action_change + self.lambda_recon * reconstruction_error

        return surprise_score

    def select_coreset(
        self,
        indices: np.ndarray,
        scores: np.ndarray,
        top_k_percent: float = 30.0,
    ) -> np.ndarray:
        """
        Select the top-k% "hardest" samples.

        Args:
            indices: Sample indices
            scores: Surprise scores for each sample
            top_k_percent: Percentage of samples to keep (0-100)

        Returns:
            Indices of selected "hard" samples
        """
        k = int(len(indices) * (top_k_percent / 100.0))

        # Get indices of top-k highest scores
        top_k_positions = np.argsort(scores)[-k:]

        selected_indices = indices[top_k_positions]

        print(f"Selected {len(selected_indices)} samples ({top_k_percent}% of {len(indices)})")
        print(f"Score threshold: {scores[top_k_positions[0]]:.4f}")
        print(f"Score range in coreset: [{scores[top_k_positions].min():.4f}, "
              f"{scores[top_k_positions].max():.4f}]")

        return selected_indices

    def save_scores(
        self,
        indices: np.ndarray,
        scores: np.ndarray,
        output_path: str,
    ):
        """
        Save scores to a file.

        Args:
            indices: Sample indices
            scores: Surprise scores
            output_path: Path to save the scores
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        data = {
            "indices": indices.tolist(),
            "scores": scores.tolist(),
            "metric": self.metric,
        }

        with open(output_path, "w") as f:
            json.dump(data, f)

        print(f"Saved scores to {output_path}")

    @staticmethod
    def load_scores(path: str) -> Tuple[np.ndarray, np.ndarray, str]:
        """
        Load scores from a file.

        Args:
            path: Path to the scores file

        Returns:
            Tuple of (indices, scores, metric)
        """
        with open(path, "r") as f:
            data = json.load(f)

        return (
            np.array(data["indices"]),
            np.array(data["scores"]),
            data["metric"],
        )


class CoresetDataset(Dataset):
    """
    A dataset that wraps another dataset and only returns samples
    from a selected coreset of indices.
    """

    def __init__(
        self,
        base_dataset: Dataset,
        selected_indices: np.ndarray,
    ):
        """
        Args:
            base_dataset: The original full dataset
            selected_indices: Indices of samples to include in the coreset
        """
        self.base_dataset = base_dataset
        self.selected_indices = selected_indices

        # Create mapping from coreset index to base index
        self.index_mapping = {i: idx for i, idx in enumerate(selected_indices)}

    def __len__(self) -> int:
        return len(self.selected_indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        base_idx = self.index_mapping[idx]
        return self.base_dataset[base_idx]


class WeightedDataset(Dataset):
    """
    A dataset that wraps another dataset and adds sample weights based on
    difficulty scores. Hard samples get higher weights during training.

    This allows training on ALL data while focusing more on hard samples,
    rather than discarding easy samples entirely.
    """

    def __init__(
        self,
        base_dataset: Dataset,
        scores: np.ndarray,
        weighting_strategy: str = "power",
        power: float = 2.0,
        temperature: float = 1.0,
    ):
        """
        Args:
            base_dataset: The original full dataset
            scores: Difficulty scores for each sample (higher = harder)
            weighting_strategy: How to convert scores to weights
                - "power": weight = score^power (emphasizes high scores)
                - "softmax": weight = softmax(score/temperature)
                - "rank": weight based on rank (top samples get highest weight)
                - "linear": weight = score (direct proportional)
            power: Exponent for power strategy (higher = more emphasis on hard samples)
            temperature: Temperature for softmax (lower = more emphasis on hard samples)
        """
        self.base_dataset = base_dataset
        self.scores = scores
        self.weighting_strategy = weighting_strategy

        # Compute weights from scores
        self.weights = self._compute_weights(scores, weighting_strategy, power, temperature)

    def _compute_weights(
        self,
        scores: np.ndarray,
        strategy: str,
        power: float,
        temperature: float,
    ) -> np.ndarray:
        """Convert difficulty scores to sample weights."""

        if strategy == "power":
            # Normalize scores to [0, 1] then raise to power
            scores_norm = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
            weights = np.power(scores_norm, power)

        elif strategy == "softmax":
            # Softmax over scores (higher temperature = more uniform)
            scores_scaled = scores / temperature
            exp_scores = np.exp(scores_scaled - scores_scaled.max())  # numerical stability
            weights = exp_scores / exp_scores.sum()
            weights = weights * len(weights)  # scale to mean=1

        elif strategy == "rank":
            # Weight based on rank (highest score = highest weight)
            ranks = np.argsort(np.argsort(scores))  # ranks from 0 to N-1
            weights = ranks / ranks.max()

        elif strategy == "linear":
            # Direct proportional to score
            weights = scores / scores.mean()

        else:
            raise ValueError(f"Unknown weighting strategy: {strategy}")

        # Ensure weights are positive and normalize to mean=1
        weights = np.maximum(weights, 1e-8)
        weights = weights / weights.mean()

        return weights

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.base_dataset[idx]
        # Add weight to the sample
        sample["weight"] = torch.tensor(self.weights[idx], dtype=torch.float32)
        return sample

    def get_statistics(self) -> Dict[str, float]:
        """Get statistics about the weighting."""
        return {
            "weight_mean": float(self.weights.mean()),
            "weight_std": float(self.weights.std()),
            "weight_min": float(self.weights.min()),
            "weight_max": float(self.weights.max()),
            "weight_median": float(np.median(self.weights)),
            "effective_dataset_size": float(len(self.weights) / (1 + np.var(self.weights))),  # Kish's effective sample size approximation
        }


def score_and_select_coreset(
    model: ProxyModel,
    dataset: Dataset,
    config: Dict[str, Any],
    device: str = "cuda",
    output_dir: str = "scored_data",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    High-level function to score a dataset and select the coreset.

    Args:
        model: Trained proxy model
        dataset: Dataset to score
        config: Configuration dictionary
        device: Device to run scoring on
        output_dir: Directory to save results

    Returns:
        Tuple of (all_indices, all_scores, selected_indices)
    """
    scoring_config = config.get("scoring", {})
    metric = scoring_config.get("metric", "action_error")
    top_k = scoring_config.get("top_k_percent", 30)
    lambda_recon = scoring_config.get("lambda_recon", 1.0)

    # Create scorer
    scorer = ActionScorer(model, device=device, metric=metric, lambda_recon=lambda_recon)

    # Create dataloader for scoring (no shuffle, to preserve indices)
    dataloader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    # Score all samples
    print(f"Scoring {len(dataset)} samples using {metric} metric...")
    indices, scores = scorer.score_dataset(dataloader)

    # Select coreset
    print(f"\nSelecting top {top_k}% hardest samples...")
    selected_indices = scorer.select_coreset(indices, scores, top_k)

    # Save results
    os.makedirs(output_dir, exist_ok=True)

    scorer.save_scores(
        indices,
        scores,
        os.path.join(output_dir, "all_scores.json"),
    )

    np.save(
        os.path.join(output_dir, "coreset_indices.npy"),
        selected_indices,
    )

    # Save summary statistics
    stats = {
        "total_samples": len(indices),
        "coreset_size": len(selected_indices),
        "top_k_percent": top_k,
        "metric": metric,
        "score_mean": float(scores.mean()),
        "score_std": float(scores.std()),
        "score_min": float(scores.min()),
        "score_max": float(scores.max()),
        "coreset_score_threshold": float(scores[np.argsort(scores)[-len(selected_indices)]]),
    }

    with open(os.path.join(output_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\nResults saved to {output_dir}/")
    print(f"Score statistics:")
    print(f"  Mean: {stats['score_mean']:.4f}")
    print(f"  Std: {stats['score_std']:.4f}")
    print(f"  Range: [{stats['score_min']:.4f}, {stats['score_max']:.4f}]")

    return indices, scores, selected_indices


def create_weighted_dataset(
    dataset: Dataset,
    scores: np.ndarray,
    weighting_strategy: str = "power",
    power: float = 2.0,
    temperature: float = 1.0,
) -> WeightedDataset:
    """
    Create a weighted dataset from difficulty scores.

    Args:
        dataset: Base dataset
        scores: Difficulty scores for each sample (higher = harder)
        weighting_strategy: How to convert scores to weights
        power: Exponent for power strategy
        temperature: Temperature for softmax strategy

    Returns:
        WeightedDataset with sample weights
    """
    weighted_dataset = WeightedDataset(
        base_dataset=dataset,
        scores=scores,
        weighting_strategy=weighting_strategy,
        power=power,
        temperature=temperature,
    )

    stats = weighted_dataset.get_statistics()
    print(f"\nWeighted dataset created using '{weighting_strategy}' strategy:")
    print(f"  Total samples: {len(weighted_dataset)}")
    print(f"  Weight range: [{stats['weight_min']:.4f}, {stats['weight_max']:.4f}]")
    print(f"  Weight mean: {stats['weight_mean']:.4f}")
    print(f"  Weight median: {stats['weight_median']:.4f}")
    print(f"  Effective dataset size: {stats['effective_dataset_size']:.0f} samples")
    print(f"  (Effective size shows how much the weighting concentrates on hard samples)")

    return weighted_dataset


def visualize_scores(
    scores: np.ndarray,
    selected_indices: np.ndarray,
    output_path: str = "score_distribution.png",
    temporal_output_path: str | None = None,
):
    """
    Visualize the distribution of scores and the selection threshold.

    Args:
        scores: All scores
        selected_indices: Indices of selected samples
        output_path: Path to save the histogram/sorted view
        temporal_output_path: Optional separate path for scores-over-time plot
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MaxNLocator

        threshold = np.sort(scores)[-len(selected_indices)]

        # Distribution and sorted plots (side-by-side)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # Histogram of scores
        axes[0].hist(scores, bins=50, alpha=0.7, edgecolor="black")
        axes[0].axvline(threshold, color="red", linestyle="--", label=f"Threshold: {threshold:.4f}")
        axes[0].set_xlabel("Surprise Score")
        axes[0].set_ylabel("Count")
        axes[0].set_title("Score Distribution")
        axes[0].legend()

        # Sorted scores
        sorted_scores = np.sort(scores)
        axes[1].plot(sorted_scores, alpha=0.7)
        threshold_idx = len(scores) - len(selected_indices)
        axes[1].axhline(threshold, color="red", linestyle="--", label="Threshold")
        axes[1].axvline(threshold_idx, color="green", linestyle="--", label=f"Coreset Start ({threshold_idx})")
        axes[1].fill_between(
            range(threshold_idx, len(scores)),
            sorted_scores[threshold_idx:],
            alpha=0.3,
            color="green",
            label="Selected Coreset",
        )
        axes[1].set_xlabel("Sample Rank")
        axes[1].set_ylabel("Surprise Score")
        axes[1].set_title("Sorted Scores with Coreset Selection")
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        print(f"Saved visualization to {output_path}")

        # Optional separate temporal plot
        if temporal_output_path:
            fig2, ax2 = plt.subplots(1, 1, figsize=(12, 4))

            frame_indices = np.arange(len(scores))
            ax2.scatter(frame_indices, scores, alpha=0.3, s=2, color='blue', label='All samples')

            selected_mask = scores >= threshold
            ax2.scatter(frame_indices[selected_mask], scores[selected_mask],
                       alpha=0.6, s=4, color='red', label='Selected (coreset)')

            ax2.axhline(threshold, color="red", linestyle="--", linewidth=1, alpha=0.5)
            ax2.set_xlabel("Frame Index")
            ax2.set_ylabel("Surprise Score")
            ax2.set_title("Scores Over Time")
            ax2.legend()
            ax2.grid(True, alpha=0.3)

            # Limit x-axis ticks to keep the temporal view legible
            ax2.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True, prune="both"))

            plt.tight_layout()
            plt.savefig(temporal_output_path, dpi=150)
            plt.close()
            print(f"Saved temporal visualization to {temporal_output_path}")

    except ImportError:
        print("matplotlib not installed, skipping visualization")


if __name__ == "__main__":
    # Test scoring with synthetic data
    from dacs.dataset import SyntheticDataset, create_dataloader
    from dacs.model import ProxyModel

    print("Testing ActionScorer with synthetic data...")

    # Create synthetic dataset and model
    dataset = SyntheticDataset(num_samples=1000, action_dim=7)
    model = ProxyModel(action_dim=7)

    # Score dataset
    scorer = ActionScorer(model, device="cpu", metric="action_error")

    dataloader = create_dataloader(dataset, batch_size=32, shuffle=False)
    indices, scores = scorer.score_dataset(dataloader)

    print(f"\nScoring complete:")
    print(f"  Total samples: {len(indices)}")
    print(f"  Score mean: {scores.mean():.4f}")
    print(f"  Score std: {scores.std():.4f}")

    # Select coreset
    selected = scorer.select_coreset(indices, scores, top_k_percent=30)
    print(f"\nCoreset selected: {len(selected)} samples")

    # Visualize
    visualize_scores(scores, selected, "test_scores.png")
