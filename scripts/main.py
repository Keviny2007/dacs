#!/usr/bin/env python3
"""
DACS Phase 1: Complete Pipeline

This script runs the complete Phase 1 pipeline:
1. Train the proxy model (1 epoch)
2. Score all samples in the dataset
3. Select the hard coreset (top-k% by action error)

Usage:
    # Full pipeline with real data
    python scripts/run_phase1.py

    # Quick test with synthetic data
    python scripts/run_phase1.py --synthetic --num-samples 5000

    # Custom settings
    python scripts/run_phase1.py --top-k 20 --max-samples 500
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

from dacs.dataset import load_lerobot_dataset, SyntheticDataset, create_dataloader
from dacs.model import ProxyModel, ProxyModelDiscrete
from dacs.trainer import ProxyTrainer
from dacs.scorer import (
    ActionScorer,
    score_and_select_coreset,
    visualize_scores,
    score_dataset_tss,  # Model-free TSS scoring
)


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
    parser = argparse.ArgumentParser(description="Run DACS Phase 1 Pipeline")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Base output directory",
    )
    parser.add_argument(
        "--top-k",
        type=float,
        default=30.0,
        help="Percentage of hardest samples to select (0-100)",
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
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of samples to load",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Override dataset name from config",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip training, only run scoring (requires existing checkpoint)",
    )
    parser.add_argument(
        "--metric",
        type=str,
        choices=["error", "entropy", "temporal"],
        default=None,
        help="Scoring metric: 'error' (L2), 'entropy' (requires discrete model), or 'temporal' (temporal surprise)",
    )
    args = parser.parse_args()

    # Load config
    config_path = project_root / args.config
    if config_path.exists():
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        print(f"Loaded config from {config_path}")
    else:
        print(f"Config not found at {config_path}, using defaults")
        config = {}

    # Override settings
    if args.dataset:
        if "data" not in config:
            config["data"] = {}
        config["data"]["dataset_name"] = args.dataset

    if "scoring" not in config:
        config["scoring"] = {}
    config["scoring"]["top_k_percent"] = args.top_k

    # Map CLI metric to scorer config (if provided)
    if args.metric is not None:
        metric_map = {
            "error": "action_error",
            "entropy": "action_entropy",
            "temporal": "temporal_surprise"
        }
        config["scoring"]["metric"] = metric_map[args.metric]

    # Get device
    device = get_device(config)
    print(f"Using device: {device}")

    # Setup directories
    output_dir = project_root / args.output_dir
    proxy_dir = output_dir / "proxy_model"
    scores_dir = output_dir / "scored_data"

    proxy_dir.mkdir(parents=True, exist_ok=True)
    scores_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # Step 1: Load Dataset
    # =========================================================================
    print("\n" + "=" * 60)
    print("Step 1: Loading Dataset")
    print("=" * 60 + "\n")

    data_config = config.get("data", {})
    scoring_config = config.get("scoring", {})

    # Check which metric we're using
    metric = scoring_config.get("metric", "action_error")
    use_tss = (metric == "temporal_surprise")

    # TSS doesn't need temporal context from dataset - it computes from consecutive frames
    return_temporal = False

    if args.synthetic:
        print(f"Using synthetic dataset with {args.num_samples} samples")
        dataset = SyntheticDataset(
            num_samples=args.num_samples,
            image_size=data_config.get("image_size", 224),
            action_dim=config.get("model", {}).get("action_dim", 7),
        )
    else:
        dataset_name = data_config.get("dataset_name", "aloha_sim_transfer_cube_scripted")
        print(f"Loading dataset: {dataset_name}")
        if use_tss:
            print("  Using TSS (model-free scoring) - no images needed for scoring")

        dataset = load_lerobot_dataset(
            dataset_name=dataset_name,
            image_size=data_config.get("image_size", 224),
            max_samples=args.max_samples,
            normalize_actions=data_config.get("normalize_actions", True),
            return_temporal=return_temporal,
        )

    action_dim = dataset.get_action_dim()
    print(f"Dataset loaded: {len(dataset)} samples, action_dim={action_dim}")

    # Update config with action dimension
    if "model" not in config:
        config["model"] = {}
    config["model"]["action_dim"] = action_dim

    # Create dataloaders
    # Use smaller batch size if dataset is tiny
    batch_size = data_config.get("batch_size", 64)
    if len(dataset) < batch_size:
        batch_size = max(1, len(dataset) // 2)
        print(f"Warning: Dataset too small, reducing batch_size to {batch_size}")
    
    train_loader = create_dataloader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=data_config.get("num_workers", 4),
        pin_memory=data_config.get("pin_memory", True),
    )

    # =========================================================================
    # Step 2: Train Proxy Model (SKIP for TSS - model-free)
    # =========================================================================

    if use_tss:
        # TSS is model-free - skip training entirely!
        print("\n" + "=" * 60)
        print("Step 2: SKIPPED (TSS is model-free)")
        print("=" * 60 + "\n")
        print("TSS scoring uses only action vectors - no model training needed.")
        model = None

    else:
        # Model-based metrics (action_error, action_entropy) need training
        checkpoint_path = proxy_dir / "final_model.pt"

        if args.skip_training and checkpoint_path.exists():
            print("\n" + "=" * 60)
            print("Step 2: Loading Existing Proxy Model")
            print("=" * 60 + "\n")

            checkpoint = torch.load(checkpoint_path, map_location=device)
            model_config = config.get("model", {})

            if args.metric == "entropy":
                model = ProxyModelDiscrete(
                    action_dim=model_config.get("action_dim", 7),
                    num_bins=model_config.get("num_bins", 256),
                    hidden_dim=model_config.get("hidden_dim", 768),
                    pretrained=False,
                )
            else:
                model = ProxyModel(
                    action_dim=model_config.get("action_dim", 7),
                    hidden_dim=model_config.get("hidden_dim", 768),
                    pretrained=False,
                )
            model.load_state_dict(checkpoint["model_state_dict"])
            print(f"Loaded proxy model from {checkpoint_path}")

        else:
            print("\n" + "=" * 60)
            print("Step 2: Training Proxy Model (1 Epoch)")
            print("=" * 60 + "\n")

            # Create model
            model_config = config.get("model", {})
            if args.metric == "entropy":
                model = ProxyModelDiscrete(
                    action_dim=action_dim,
                    num_bins=model_config.get("num_bins", 256),
                    hidden_dim=model_config.get("hidden_dim", 768),
                    pretrained=model_config.get("pretrained_backbone", True),
                )
            else:
                model = ProxyModel(
                    action_dim=action_dim,
                    hidden_dim=model_config.get("hidden_dim", 768),
                    pretrained=model_config.get("pretrained_backbone", True),
                )

            num_params = sum(p.numel() for p in model.parameters())
            print(f"Proxy model: {num_params:,} parameters")

            # Train
            trainer = ProxyTrainer(
                model=model,
                train_loader=train_loader,
                val_loader=None,
                config=config,
                device=device,
                output_dir=str(proxy_dir),
            )

            metrics = trainer.train()
            print(f"Training complete. Final loss: {metrics['final_train_loss']:.4f}")

    # =========================================================================
    # Step 3: Score Dataset and Select Coreset
    # =========================================================================
    print("\n" + "=" * 60)
    print("Step 3: Scoring Dataset and Selecting Coreset")
    print("=" * 60 + "\n")

    if use_tss:
        # Model-free TSS scoring
        indices, scores, selected_indices = score_dataset_tss(
            dataset=dataset,
            config=config,
            output_dir=str(scores_dir),
        )
    else:
        # Model-based scoring
        model = model.to(device)
        model.eval()

        indices, scores, selected_indices = score_and_select_coreset(
            model=model,
            dataset=dataset,
            config=config,
            device=device,
            output_dir=str(scores_dir),
        )

    # Generate visualization
    print("\nGenerating visualization...")
    visualize_scores(scores, selected_indices, str(scores_dir / "score_distribution.png"))

    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 60)
    print("DACS Phase 1 Complete!")
    print("=" * 60 + "\n")

    print("Summary:")
    print(f"  Scoring method: {'TSS (model-free)' if use_tss else 'Model-based'}")
    print(f"  Total samples: {len(dataset)}")
    print(f"  Coreset size: {len(selected_indices)} ({args.top_k}%)")
    print(f"  Training compute reduction: {100/args.top_k:.1f}x")
    print()
    print("Output files:")
    if not use_tss:
        print(f"  Proxy model: {proxy_dir}/final_model.pt")
    print(f"  All scores: {scores_dir}/all_scores.json")
    print(f"  Coreset indices: {scores_dir}/coreset_indices.npy")
    print(f"  Score distribution: {scores_dir}/score_distribution.png")
    print()
    print("Next steps:")
    print("  1. Inspect score_distribution.png to verify the coreset selection")
    print("  2. Visualize high-score samples to check they correspond to 'interactions'")
    print("  3. Use coreset_indices.npy to create the training subset for VLA training")

    # Save final config
    final_config_path = output_dir / "final_config.yaml"
    with open(final_config_path, "w") as f:
        yaml.dump(config, f)


if __name__ == "__main__":
    main()
