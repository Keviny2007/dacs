"""
DACS: Dynamics-Aware Coreset Selection for Efficient VLA Pre-training

Phase 1: Proxy Model ("The Scout")
- Train a lightweight model to predict robot actions from observations
- Use this to score the "difficulty" of each training sample
"""

from dacs.model import ProxyModel
from dacs.dataset import LeRobotDatasetWrapper, SyntheticDataset, load_lerobot_dataset
from dacs.trainer import ProxyTrainer
from dacs.scorer import ActionScorer, CoresetDataset
from dacs.utils import set_seed, get_device

__version__ = "0.1.0"
__all__ = [
    "ProxyModel",
    "LeRobotDatasetWrapper",
    "SyntheticDataset",
    "load_lerobot_dataset",
    "ProxyTrainer",
    "ActionScorer",
    "CoresetDataset",
    "set_seed",
    "get_device",
]
