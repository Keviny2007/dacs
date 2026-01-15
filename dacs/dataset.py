"""
Data loading utilities using LeRobot for Open X-Embodiment datasets.

LeRobot provides standardized access to robot manipulation datasets
with proper PyTorch integration.

References:
- https://github.com/huggingface/lerobot
- https://huggingface.co/collections/lerobot/open-x-embodiment
"""

from typing import Optional, Dict, List
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T


# Available Open X-Embodiment datasets in LeRobot format
LEROBOT_OXE_DATASETS = {
    # ALOHA Mobile
    "aloha_mobile_cabinet": "lerobot/aloha_mobile_cabinet",
    "aloha_mobile_chair": "lerobot/aloha_mobile_chair",
    "aloha_mobile_elevator": "lerobot/aloha_mobile_elevator",
    "aloha_mobile_shrimp": "lerobot/aloha_mobile_shrimp",
    "aloha_mobile_wash_pan": "lerobot/aloha_mobile_wash_pan",
    "aloha_mobile_wipe_wine": "lerobot/aloha_mobile_wipe_wine",

    # ALOHA Static
    "aloha_static_battery": "lerobot/aloha_static_battery",
    "aloha_static_candy": "lerobot/aloha_static_candy",
    "aloha_static_coffee": "lerobot/aloha_static_coffee",
    "aloha_static_cups_open": "lerobot/aloha_static_cups_open",
    "aloha_static_tape": "lerobot/aloha_static_tape",
    "aloha_static_towel": "lerobot/aloha_static_towel",
    "aloha_static_vinh_cup": "lerobot/aloha_static_vinh_cup",

    # Berkeley
    "berkeley_autolab_ur5": "lerobot/berkeley_autolab_ur5",
    "berkeley_fanuc_manipulation": "lerobot/berkeley_fanuc_manipulation",

    # Stanford
    "stanford_hydra_dataset": "lerobot/stanford_hydra_dataset",
    "stanford_kuka_multimodal_dataset": "lerobot/stanford_kuka_multimodal_dataset",

    # CMU
    "cmu_play_fusion": "lerobot/cmu_play_fusion",
    "cmu_stretch": "lerobot/cmu_stretch",

    # UCSD
    "ucsd_pick_and_place_dataset": "lerobot/ucsd_pick_and_place_dataset",

    # DROID (large-scale)
    "droid": "lerobot/droid_1.0.1",
}


class LeRobotDatasetWrapper(Dataset):
    """
    Wrapper around LeRobotDataset that provides a consistent interface
    for DACS training and scoring.

    Extracts observation images and actions, providing them in a format
    suitable for the proxy model.
    """

    def __init__(
        self,
        repo_id: str,
        image_key: Optional[str] = None,
        image_size: int = 224,
        max_samples: Optional[int] = None,
        normalize_actions: bool = True,
        return_temporal: bool = False,
    ):
        """
        Args:
            repo_id: HuggingFace repo ID (e.g., "lerobot/aloha_static_coffee")
            image_key: Key for image observation (auto-detected if None)
            image_size: Size to resize images to
            max_samples: Maximum number of samples to use (None for all)
            normalize_actions: Whether to normalize actions
            return_temporal: Whether to return temporal context (prev/next frames)
        """
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
        except ImportError:
            raise ImportError(
                "lerobot is required. Install with:\n"
                "  pip install lerobot\n"
                "or for latest:\n"
                "  pip install git+https://github.com/huggingface/lerobot.git"
            )

        print(f"Loading LeRobot dataset: {repo_id}")
        self.lerobot_dataset = LeRobotDataset(repo_id)
        self.repo_id = repo_id
        self.image_size = image_size
        self.normalize_actions = normalize_actions
        self.return_temporal = return_temporal

        # Determine actual length
        self.total_samples = len(self.lerobot_dataset)
        if max_samples is not None:
            self.num_samples = min(max_samples, self.total_samples)
        else:
            self.num_samples = self.total_samples

        print(f"Dataset loaded: {self.num_samples} samples (total: {self.total_samples})")

        # Auto-detect image key from dataset features
        self.image_key = image_key or self._detect_image_key()
        print(f"Using image key: {self.image_key}")

        # Image transforms (resize + ImageNet normalization)
        self.transform = T.Compose([
            T.Resize((image_size, image_size)),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

        # Compute action statistics for normalization
        self.action_mean: Optional[np.ndarray] = None
        self.action_std: Optional[np.ndarray] = None
        if normalize_actions:
            self._compute_action_stats()

    def _detect_image_key(self) -> str:
        """Auto-detect the image observation key from dataset."""
        sample = self.lerobot_dataset[0]

        # Look for image keys (observation.images.*)
        image_keys = [k for k in sample.keys() if "image" in k.lower()]

        if not image_keys:
            raise ValueError(
                f"No image keys found in dataset. Available keys: {list(sample.keys())}"
            )

        # Prefer common patterns
        preferred = [
            "observation.images.top",
            "observation.images.front",
            "observation.images.wrist",
            "observation.image",
        ]

        for key in preferred:
            if key in image_keys:
                return key

        # Return first image key found
        return image_keys[0]

    def _compute_action_stats(self, sample_size: int = 10000):
        """Compute action mean and std for normalization."""
        print("Computing action statistics...")

        # Sample actions (don't load all for large datasets)
        n_samples = min(sample_size, self.num_samples)
        indices = np.random.choice(self.num_samples, n_samples, replace=False)

        actions = []
        for idx in indices:
            sample = self.lerobot_dataset[int(idx)]
            action = sample["action"]
            if action.dim() > 1:
                action = action[0]  # Take first timestep if temporal
            actions.append(action.numpy())

        actions = np.stack(actions)
        self.action_mean = actions.mean(axis=0)
        self.action_std = actions.std(axis=0) + 1e-8

        print(f"  Action dim: {len(self.action_mean)}")

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single observation-action pair."""
        sample = self.lerobot_dataset[idx]

        # Get image [C, H, W] or [T, C, H, W]
        image = sample[self.image_key]
        if image.dim() == 4:  # Temporal stack
            image = image[0]

        # Ensure float in [0, 1]
        if image.dtype == torch.uint8:
            image = image.float() / 255.0
        elif image.max() > 1.0:
            image = image / 255.0

        # Apply transforms
        image = self.transform(image)

        # Get action
        action = sample["action"]
        if action.dim() > 1:
            action = action[0]

        # Normalize action
        if self.normalize_actions and self.action_mean is not None:
            action = (action - torch.from_numpy(self.action_mean).float()) / \
                     torch.from_numpy(self.action_std).float()

        result = {
            "image": image,
            "action": action,
            "index": torch.tensor(idx),
        }

        # Add temporal context if requested
        if self.return_temporal:
            # Get previous frame (handle boundary)
            prev_idx = max(0, idx - 1)
            prev_sample = self.lerobot_dataset[prev_idx]
            prev_image = prev_sample[self.image_key]
            if prev_image.dim() == 4:
                prev_image = prev_image[0]
            if prev_image.dtype == torch.uint8:
                prev_image = prev_image.float() / 255.0
            elif prev_image.max() > 1.0:
                prev_image = prev_image / 255.0
            prev_image = self.transform(prev_image)

            prev_action = prev_sample["action"]
            if prev_action.dim() > 1:
                prev_action = prev_action[0]
            if self.normalize_actions and self.action_mean is not None:
                prev_action = (prev_action - torch.from_numpy(self.action_mean).float()) / \
                             torch.from_numpy(self.action_std).float()

            # Get next frame (handle boundary)
            next_idx = min(self.num_samples - 1, idx + 1)
            next_sample = self.lerobot_dataset[next_idx]
            next_image = next_sample[self.image_key]
            if next_image.dim() == 4:
                next_image = next_image[0]
            if next_image.dtype == torch.uint8:
                next_image = next_image.float() / 255.0
            elif next_image.max() > 1.0:
                next_image = next_image / 255.0
            next_image = self.transform(next_image)

            result["prev_image"] = prev_image
            result["next_image"] = next_image
            result["prev_action"] = prev_action

        return result

    def get_action_dim(self) -> int:
        """Return the dimensionality of the action space."""
        sample = self.lerobot_dataset[0]
        action = sample["action"]
        return action.shape[-1] if action.dim() > 1 else action.shape[0]


def load_lerobot_dataset(
    dataset_name: str,
    image_size: int = 224,
    max_samples: Optional[int] = None,
    normalize_actions: bool = True,
    return_temporal: bool = False,
) -> LeRobotDatasetWrapper:
    """
    Load a dataset using LeRobot.

    Args:
        dataset_name: Short name from LEROBOT_OXE_DATASETS or full repo_id
        image_size: Size to resize images to
        max_samples: Maximum samples to load
        normalize_actions: Whether to normalize actions
        return_temporal: Whether to return temporal context (prev/next frames)

    Returns:
        LeRobotDatasetWrapper instance
    """
    # Check if it's a short name
    if dataset_name in LEROBOT_OXE_DATASETS:
        repo_id = LEROBOT_OXE_DATASETS[dataset_name]
    else:
        repo_id = dataset_name

    return LeRobotDatasetWrapper(
        repo_id=repo_id,
        image_size=image_size,
        max_samples=max_samples,
        normalize_actions=normalize_actions,
        return_temporal=return_temporal,
    )


class SyntheticDataset(Dataset):
    """
    Synthetic dataset for testing the pipeline without downloading real data.
    """

    def __init__(
        self,
        num_samples: int = 10000,
        image_size: int = 224,
        action_dim: int = 7,
    ):
        self.num_samples = num_samples
        self.image_size = image_size
        self.action_dim = action_dim

        self.transform = T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

        print(f"Generating {num_samples} synthetic samples...")

        # Pre-generate synthetic data
        self.images = torch.rand(num_samples, 3, image_size, image_size)
        self.actions = torch.randn(num_samples, action_dim)

        # Normalize actions
        self.action_mean = self.actions.mean(dim=0).numpy()
        self.action_std = (self.actions.std(dim=0) + 1e-8).numpy()

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        image = self.transform(self.images[idx])
        action = (self.actions[idx] - torch.from_numpy(self.action_mean)) / \
                 torch.from_numpy(self.action_std)

        return {
            "image": image,
            "action": action.float(),
            "index": torch.tensor(idx),
        }

    def get_action_dim(self) -> int:
        return self.action_dim


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 64,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = True,
) -> DataLoader:
    """Create a DataLoader for training."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )


def list_available_datasets() -> Dict[str, str]:
    """List available Open X-Embodiment datasets."""
    return LEROBOT_OXE_DATASETS.copy()


if __name__ == "__main__":
    print("Available LeRobot Open X-Embodiment datasets:")
    for name, repo_id in LEROBOT_OXE_DATASETS.items():
        print(f"  {name}: {repo_id}")

    print("\n--- Testing SyntheticDataset ---")
    dataset = SyntheticDataset(num_samples=100)
    loader = create_dataloader(dataset, batch_size=16)

    batch = next(iter(loader))
    print(f"Batch image shape: {batch['image'].shape}")
    print(f"Batch action shape: {batch['action'].shape}")
