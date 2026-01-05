#!/usr/bin/env python3
"""
DACS Phase 1: Train the Proxy Model

This script trains a lightweight ResNet-18 behavioral cloning model
on the Open X-Embodiment dataset for 1 epoch.

Usage:
    python scripts/train_proxy.py --config configs/default.yaml

    # Use synthetic data for testing
    python scripts/train_proxy.py --synthetic --num-samples 5000

    # Limit episodes for faster experimentation
    python scripts/train_proxy.py --max-episodes 100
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

from dacs.dataset import load_lerobot_dataset, SyntheticDataset, create_dataloader, list_available_datasets
from dacs.model import ProxyModel
from dacs.trainer import ProxyTrainer


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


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
    parser = argparse.ArgumentParser(description="Train DACS Proxy Model")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/proxy_model",
        help="Output directory for checkpoints",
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
        "--dataset",
        type=str,
        default=None,
        help="Override dataset name from config",
    )
    args = parser.parse_args()

    # Load config
    config_path = project_root / args.config
    if config_path.exists():
        config = load_config(str(config_path))
        print(f"Loaded config from {config_path}")
    else:
        print(f"Config not found at {config_path}, using defaults")
        config = {}

    # Override dataset if specified
    if args.dataset:
        if "data" not in config:
            config["data"] = {}
        config["data"]["dataset_name"] = args.dataset

    # Get device
    device = get_device(config)
    print(f"Using device: {device}")

    # Create output directory
    output_dir = project_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    data_config = config.get("data", {})

    if args.synthetic:
        print(f"\nUsing synthetic dataset with {args.num_samples} samples")
        train_dataset = SyntheticDataset(
            num_samples=args.num_samples,
            image_size=data_config.get("image_size", 224),
            action_dim=config.get("model", {}).get("action_dim", 7),
        )
        val_dataset = None
    else:
        dataset_name = data_config.get("dataset_name", "aloha_static_coffee")
        print(f"\nLoading dataset: {dataset_name}")
        print("Available datasets:", list(list_available_datasets().keys()))

        train_dataset = load_lerobot_dataset(
            dataset_name=dataset_name,
            image_size=data_config.get("image_size", 224),
            max_samples=args.max_episodes,  # Use max_episodes as max_samples
            normalize_actions=data_config.get("normalize_actions", True),
        )
        val_dataset = None

    # Get action dimension from dataset
    action_dim = train_dataset.get_action_dim()
    print(f"Action dimension: {action_dim}")

    # Update config with action dimension
    if "model" not in config:
        config["model"] = {}
    config["model"]["action_dim"] = action_dim

    # Create dataloaders
    train_loader = create_dataloader(
        train_dataset,
        batch_size=data_config.get("batch_size", 64),
        shuffle=True,
        num_workers=data_config.get("num_workers", 4),
        pin_memory=data_config.get("pin_memory", True),
    )

    val_loader = None
    if val_dataset:
        val_loader = create_dataloader(
            val_dataset,
            batch_size=data_config.get("batch_size", 64),
            shuffle=False,
            num_workers=data_config.get("num_workers", 4),
            pin_memory=data_config.get("pin_memory", True),
        )

    # Create model
    model_config = config.get("model", {})
    model = ProxyModel(
        action_dim=action_dim,
        hidden_dim=model_config.get("hidden_dim", 512),
        pretrained=model_config.get("pretrained_backbone", True),
    )

    num_params = sum(p.numel() for p in model.parameters())
    print(f"\nProxy model created with {num_params:,} parameters")

    # Create trainer
    trainer = ProxyTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
        output_dir=str(output_dir),
    )

    # Train
    print("\n" + "=" * 60)
    print("Starting Phase 1: Proxy Model Training")
    print("=" * 60 + "\n")

    metrics = trainer.train()

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Final metrics: {metrics}")
    print(f"Checkpoint saved to: {output_dir}/final_model.pt")

    # Save config for reproducibility
    config_save_path = output_dir / "config.yaml"
    with open(config_save_path, "w") as f:
        yaml.dump(config, f)
    print(f"Config saved to: {config_save_path}")


if __name__ == "__main__":
    main()
