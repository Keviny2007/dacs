"""
Action Scorer for DACS.

Provides multiple scoring methods:
1. TSS (Temporal Surprise Scoring) - Model-free, based on action dynamics
2. Action Error - Based on proxy model prediction error
3. Action Entropy - Based on proxy model uncertainty
"""

import os
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm
import json

from dacs.model import ProxyModel, ProxyModelDiscrete


# =============================================================================
# Standalone TSS (Temporal Surprise Scoring) - No model needed
# =============================================================================

def compute_tss_scores(
    dataset: Dataset,
    gamma_gripper: float = 1.0,
    gripper_idx: int = -1,
    stationary_threshold: float = 1e-6,
    show_progress: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Temporal Surprise Scores for all samples in a dataset.

    This is a MODEL-FREE scoring method that only uses action vectors.
    No training or neural network inference required.

    Formula:
        S(x_t) = D_cos(m_t, m_{t-1}) + γ * |g_t - g_{t-1}|

    Where:
        - m_t = motion components (position + orientation)
        - g_t = gripper state
        - D_cos = cosine distance (1 - cosine_similarity)

    Args:
        dataset: Dataset with 'action' field (and 'prev_action' if return_temporal=True)
        gamma_gripper: Weight for gripper change component
        gripper_idx: Index of gripper dimension (-1 for last)
        stationary_threshold: Threshold for considering robot stationary
        show_progress: Whether to show progress bar

    Returns:
        Tuple of (indices, scores) arrays
    """
    print(f"Computing TSS scores (model-free)...")
    print(f"  Gamma (gripper weight): {gamma_gripper}")
    print(f"  Gripper index: {gripper_idx}")

    n_samples = len(dataset)

    # Try to get actions directly from underlying LeRobot dataset (FAST path)
    # This avoids loading images which is the bottleneck
    actions = None
    episode_indices = None

    if hasattr(dataset, 'lerobot_dataset'):
        lerobot_ds = dataset.lerobot_dataset
        try:
            # LeRobot datasets store data in a HuggingFace dataset
            # We can access the underlying data directly
            if hasattr(lerobot_ds, 'hf_dataset'):
                hf_ds = lerobot_ds.hf_dataset
                print("  Fast path: extracting actions directly from HuggingFace dataset...")

                # Get all actions at once (very fast - no image loading)
                if 'action' in hf_ds.column_names:
                    actions = np.array(hf_ds['action'][:n_samples])
                    print(f"  Loaded {len(actions)} actions directly")

                # Get episode indices if available
                if 'episode_index' in hf_ds.column_names:
                    episode_indices = np.array(hf_ds['episode_index'][:n_samples])
                    print(f"  Loaded episode indices ({len(np.unique(episode_indices))} episodes)")

        except Exception as e:
            print(f"  Fast path failed ({e}), falling back to slow iteration...")

    # Fallback: iterate through dataset (SLOW - loads images)
    if actions is None:
        print("  Slow path: iterating through dataset...")
        actions = []
        episode_indices = []

        iterator = tqdm(range(n_samples), desc="Loading actions") if show_progress else range(n_samples)
        for idx in iterator:
            sample = dataset[idx]
            action = sample["action"]
            if isinstance(action, torch.Tensor):
                action = action.numpy()
            actions.append(action)

            # Try to get episode index
            if hasattr(dataset, 'lerobot_dataset'):
                try:
                    lerobot_sample = dataset.lerobot_dataset[idx]
                    if 'episode_index' in lerobot_sample:
                        ep_idx = lerobot_sample['episode_index']
                        episode_indices.append(ep_idx.item() if hasattr(ep_idx, 'item') else ep_idx)
                except:
                    pass

        actions = np.array(actions)
        episode_indices = np.array(episode_indices) if episode_indices else None

    # Now compute TSS scores (vectorized where possible)
    print("  Computing TSS scores...")
    has_episode_info = episode_indices is not None and len(episode_indices) == len(actions)

    scores = np.zeros(n_samples)
    boundary_count = 0

    # Handle gripper index
    if gripper_idx < 0:
        gripper_idx = actions.shape[1] + gripper_idx

    iterator = tqdm(range(n_samples), desc="Scoring") if show_progress else range(n_samples)

    for idx in iterator:
        # Check for episode boundary
        is_boundary = (idx == 0)
        if has_episode_info and idx > 0:
            is_boundary = is_boundary or (episode_indices[idx] != episode_indices[idx - 1])

        if is_boundary:
            scores[idx] = 0.0
            boundary_count += 1
        else:
            scores[idx] = _compute_single_tss(
                actions[idx],
                actions[idx - 1],
                gamma_gripper,
                gripper_idx,
                stationary_threshold,
            )

    indices = np.arange(n_samples)

    print(f"\nTSS scoring complete:")
    print(f"  Samples scored: {len(scores)}")
    print(f"  Episode boundaries (score=0): {boundary_count}")
    print(f"  Score mean: {scores.mean():.4f}")
    print(f"  Score std: {scores.std():.4f}")
    print(f"  Score range: [{scores.min():.4f}, {scores.max():.4f}]")

    return indices, scores


def _compute_single_tss(
    action: np.ndarray,
    prev_action: np.ndarray,
    gamma_gripper: float,
    gripper_idx: int,
    stationary_threshold: float,
) -> float:
    """Compute TSS score for a single frame."""
    # Handle gripper index
    if gripper_idx < 0:
        gripper_idx = len(action) + gripper_idx

    # Split into motion and gripper
    motion = action[:gripper_idx]
    motion_prev = prev_action[:gripper_idx]
    gripper = action[gripper_idx]
    gripper_prev = prev_action[gripper_idx]

    # Compute direction change (cosine distance)
    motion_norm = np.linalg.norm(motion)
    motion_prev_norm = np.linalg.norm(motion_prev)

    t_stationary = motion_norm < stationary_threshold
    prev_stationary = motion_prev_norm < stationary_threshold

    if t_stationary and prev_stationary:
        # Both stationary - no direction change
        direction_change = 0.0
    elif t_stationary or prev_stationary:
        # One stationary - transition to/from motion
        direction_change = 1.0
    else:
        # Normal case - compute cosine distance
        cos_sim = np.dot(motion, motion_prev) / (motion_norm * motion_prev_norm + 1e-8)
        cos_sim = np.clip(cos_sim, -1.0, 1.0)
        direction_change = 1.0 - cos_sim

    # Compute gripper change
    gripper_change = abs(gripper - gripper_prev)

    # Combined score
    score = direction_change + gamma_gripper * gripper_change

    return float(score)


def score_dataset_tss(
    dataset: Dataset,
    config: Dict[str, Any],
    output_dir: str = "scored_data",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    High-level function to score a dataset using TSS and select coreset.

    This is a MODEL-FREE alternative to score_and_select_coreset().

    Args:
        dataset: Dataset to score
        config: Configuration dictionary
        output_dir: Directory to save results

    Returns:
        Tuple of (all_indices, all_scores, selected_indices)
    """
    scoring_config = config.get("scoring", {})
    top_k = scoring_config.get("top_k_percent", 30)
    gamma_gripper = scoring_config.get("gamma_gripper", 1.0)
    normalize_by_episode = scoring_config.get("normalize_by_episode", False)

    # Compute TSS scores (no model needed!)
    indices, scores = compute_tss_scores(
        dataset=dataset,
        gamma_gripper=gamma_gripper,
    )

    # Store original scores
    original_scores = scores.copy()

    # Normalize by episode if requested
    normalization_stats = None
    if normalize_by_episode:
        print("\n" + "=" * 60)
        scores, normalization_stats = normalize_scores_by_episode(scores, dataset, indices)
        print("=" * 60 + "\n")

    # Select coreset (top-k% highest scores)
    k = int(len(indices) * (top_k / 100.0))
    top_k_positions = np.argsort(scores)[-k:]
    selected_indices = indices[top_k_positions]

    print(f"\nSelected {len(selected_indices)} samples ({top_k}% of {len(indices)})")
    print(f"Score threshold: {scores[top_k_positions[0]]:.4f}")

    # Save results
    os.makedirs(output_dir, exist_ok=True)

    score_data = {
        "indices": indices.tolist(),
        "scores": scores.tolist(),
        "metric": "temporal_surprise",
        "gamma_gripper": gamma_gripper,
    }
    if normalize_by_episode:
        score_data["original_scores"] = original_scores.tolist()
        score_data["normalization"] = "z-score within episode"
        score_data["normalization_stats"] = normalization_stats

    with open(os.path.join(output_dir, "all_scores.json"), "w") as f:
        json.dump(score_data, f)

    np.save(os.path.join(output_dir, "coreset_indices.npy"), selected_indices)

    # Save summary statistics
    stats = {
        "total_samples": len(indices),
        "coreset_size": len(selected_indices),
        "top_k_percent": top_k,
        "metric": "temporal_surprise",
        "gamma_gripper": gamma_gripper,
        "normalize_by_episode": normalize_by_episode,
        "score_mean": float(scores.mean()),
        "score_std": float(scores.std()),
        "score_min": float(scores.min()),
        "score_max": float(scores.max()),
        "coreset_score_threshold": float(scores[top_k_positions[0]]),
    }

    with open(os.path.join(output_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\nResults saved to {output_dir}/")

    return indices, scores, selected_indices


# =============================================================================
# Model-based scoring (Action Error, Action Entropy)
# =============================================================================

class ActionScorer:
    """
    Scores training samples by action prediction error or temporal surprise.

    After the proxy model is trained, this class runs inference over the
    entire dataset and computes a "surprise score" for each sample.

    Supported scoring metrics:
    1. Action Error (L2): How much the proxy's prediction differs from ground truth
    2. Action Entropy: How uncertain the proxy is about the action (discrete model only)
    3. Temporal Surprise: Direction change (cosine) + gripper change
       S(x_t) = D_cos(m_t, m_{t-1}) + γ * |g_t - g_{t-1}|
    """

    def __init__(
        self,
        model: ProxyModel,
        device: str = "cuda",
        metric: str = "action_error",
        gamma_gripper: float = 1.0,
        gripper_idx: int = -1,
        stationary_threshold: float = 1e-6,
    ):
        """
        Args:
            model: Trained proxy model
            device: Device to run scoring on
            metric: Scoring metric ("action_error", "action_entropy", or "temporal_surprise")
            gamma_gripper: Weight for gripper change in temporal_surprise metric
            gripper_idx: Index of gripper dimension in action vector (-1 for last)
            stationary_threshold: Threshold for considering robot stationary (for cosine edge case)
        """
        self.model = model
        self.device = device
        self.metric = metric
        self.gamma_gripper = gamma_gripper
        self.gripper_idx = gripper_idx
        self.stationary_threshold = stationary_threshold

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
                    # Need previous action for temporal context
                    if "prev_action" not in batch:
                        raise ValueError(
                            "temporal_surprise metric requires dataset with temporal context. "
                            "Set return_temporal=True in dataset."
                        )
                    prev_actions = batch["prev_action"].to(self.device)
                    scores = self._compute_temporal_surprise(
                        target_actions, prev_actions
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
        actions: torch.Tensor,
        prev_actions: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute temporal surprise score.

        S(x_t) = D_cos(m_t, m_{t-1}) + γ * |g_t - g_{t-1}|

        Where:
            - m_t = a_t[0:-1] (motion components: position + orientation)
            - g_t = a_t[-1] (gripper state)
            - D_cos(a, b) = 1 - cos(a, b) (cosine distance)

        Args:
            actions: Current actions [B, action_dim]
            prev_actions: Previous actions [B, action_dim]

        Returns:
            Surprise scores [B]
        """
        # Split action into motion and gripper components
        gripper_idx = self.gripper_idx if self.gripper_idx >= 0 else actions.shape[1] + self.gripper_idx

        motion_t = actions[:, :gripper_idx]
        motion_prev = prev_actions[:, :gripper_idx]
        gripper_t = actions[:, gripper_idx]
        gripper_prev = prev_actions[:, gripper_idx]

        # 1. Direction change: cosine distance for motion
        # Handle stationary robot edge case
        motion_t_norm = torch.norm(motion_t, p=2, dim=1, keepdim=True)
        motion_prev_norm = torch.norm(motion_prev, p=2, dim=1, keepdim=True)

        # Check if either is stationary
        t_stationary = (motion_t_norm.squeeze() < self.stationary_threshold)
        prev_stationary = (motion_prev_norm.squeeze() < self.stationary_threshold)
        both_stationary = t_stationary & prev_stationary
        one_stationary = t_stationary ^ prev_stationary  # XOR

        # Compute cosine similarity (with epsilon for numerical stability)
        cos_sim = torch.nn.functional.cosine_similarity(motion_t, motion_prev, dim=1, eps=1e-8)
        direction_change = 1.0 - cos_sim

        # Handle edge cases:
        # - Both stationary: direction_change = 0 (no movement to compare)
        # - One stationary: direction_change = 1 (transition to/from motion)
        direction_change = torch.where(both_stationary, torch.zeros_like(direction_change), direction_change)
        direction_change = torch.where(one_stationary, torch.ones_like(direction_change), direction_change)

        # 2. Gripper change: absolute difference
        gripper_change = torch.abs(gripper_t - gripper_prev)

        # Combined score
        surprise_score = direction_change + self.gamma_gripper * gripper_change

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


def normalize_scores_by_episode(
    scores: np.ndarray,
    dataset: Dataset,
    indices: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Z-score normalize scores within each episode.

    Converts absolute magnitude scores into relative surprise scores.
    This ensures that the "hardest" moment in a fine-motor task gets the same
    weight as the hardest moment in a gross-motor task.

    Args:
        scores: Raw scores [N]
        dataset: Dataset (must have episode information)
        indices: Sample indices [N]

    Returns:
        Tuple of:
            - normalized_scores: Z-score normalized within episodes [N]
            - stats: Dictionary with normalization statistics
    """
    print("Normalizing scores by episode (z-score within each episode)...")

    # Extract episode IDs from dataset
    episode_ids = []
    for idx in indices:
        try:
            sample = dataset.lerobot_dataset[int(idx)]
            if hasattr(sample, 'episode_index'):
                episode_id = sample.episode_index.item()
            elif 'episode_index' in sample:
                episode_id = sample['episode_index'].item()
            else:
                # Fallback: use frame_index to estimate episode
                episode_id = sample.get('frame_index', idx).item() // 100
        except Exception:
            # If all else fails, treat each sample as its own episode
            episode_id = idx

        episode_ids.append(episode_id)

    episode_ids = np.array(episode_ids)
    unique_episodes = np.unique(episode_ids)

    print(f"  Found {len(unique_episodes)} unique episodes")

    # Normalize within each episode
    normalized_scores = np.zeros_like(scores)
    episode_lengths = []
    zero_std_episodes = 0

    for episode_id in unique_episodes:
        episode_mask = episode_ids == episode_id
        episode_scores = scores[episode_mask]

        episode_lengths.append(len(episode_scores))

        # Z-score: (x - μ) / σ
        mean = episode_scores.mean()
        std = episode_scores.std()

        if std > 1e-8:
            normalized_scores[episode_mask] = (episode_scores - mean) / std
        else:
            # All scores same in episode, set to 0
            normalized_scores[episode_mask] = 0.0
            zero_std_episodes += 1

    stats = {
        "num_episodes": len(unique_episodes),
        "mean_episode_length": float(np.mean(episode_lengths)),
        "zero_std_episodes": zero_std_episodes,
        "normalized_mean": float(normalized_scores.mean()),
        "normalized_std": float(normalized_scores.std()),
    }

    print(f"  Mean episode length: {stats['mean_episode_length']:.1f} frames")
    print(f"  Zero-variance episodes: {zero_std_episodes}")
    print(f"  Normalized score range: [{normalized_scores.min():.4f}, {normalized_scores.max():.4f}]")

    return normalized_scores, stats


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
    gamma_gripper = scoring_config.get("gamma_gripper", 1.0)
    normalize_by_episode = scoring_config.get("normalize_by_episode", False)

    # Create scorer
    scorer = ActionScorer(model, device=device, metric=metric, gamma_gripper=gamma_gripper)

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

    # Store original scores
    original_scores = scores.copy()

    # Normalize by episode if requested
    normalization_stats = None
    if normalize_by_episode:
        print("\n" + "=" * 60)
        scores, normalization_stats = normalize_scores_by_episode(scores, dataset, indices)
        print("=" * 60 + "\n")

    # Select coreset
    print(f"\nSelecting top {top_k}% hardest samples...")
    selected_indices = scorer.select_coreset(indices, scores, top_k)

    # Save results
    os.makedirs(output_dir, exist_ok=True)

    # Save scores (with both original and normalized if applicable)
    score_data = {
        "indices": indices.tolist(),
        "scores": scores.tolist(),
        "metric": metric,
    }
    if normalize_by_episode:
        score_data["original_scores"] = original_scores.tolist()
        score_data["normalization"] = "z-score within episode"
        score_data["normalization_stats"] = normalization_stats

    with open(os.path.join(output_dir, "all_scores.json"), "w") as f:
        json.dump(score_data, f)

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
        "normalize_by_episode": normalize_by_episode,
        "score_mean": float(scores.mean()),
        "score_std": float(scores.std()),
        "score_min": float(scores.min()),
        "score_max": float(scores.max()),
        "coreset_score_threshold": float(scores[np.argsort(scores)[-len(selected_indices)]]),
    }

    if normalize_by_episode:
        stats["original_score_mean"] = float(original_scores.mean())
        stats["original_score_std"] = float(original_scores.std())
        stats["original_score_range"] = [float(original_scores.min()), float(original_scores.max())]

    with open(os.path.join(output_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\nResults saved to {output_dir}/")
    print(f"Score statistics:")
    if normalize_by_episode:
        print(f"  Original - Mean: {stats['original_score_mean']:.4f}, Std: {stats['original_score_std']:.4f}")
        print(f"  Normalized - Mean: {stats['score_mean']:.4f}, Std: {stats['score_std']:.4f}")
    else:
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
