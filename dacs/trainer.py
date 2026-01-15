"""
Trainer for the Proxy Model.

Handles the training loop, optimization, logging, and checkpointing
for Phase 1 of DACS.
"""

import os
from typing import Optional, Dict, Any
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm import tqdm
import numpy as np

from dacs.model import ProxyModel, ProxyModelDiscrete


class ProxyTrainer:
    """
    Trainer for the DACS proxy model.

    Trains the ResNet-50 behavioral cloning model on robot trajectories
    for 1 epoch to create the "scout" model for scoring samples.
    """

    def __init__(
        self,
        model: ProxyModel,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        config: Optional[Dict[str, Any]] = None,
        device: str = "cuda",
        output_dir: str = "outputs",
    ):
        """
        Args:
            model: The proxy model to train
            train_loader: Training data loader
            val_loader: Optional validation data loader
            config: Training configuration
            device: Device to train on
            output_dir: Directory for saving checkpoints and logs
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config or {}
        self.device = device
        self.output_dir = output_dir

        os.makedirs(output_dir, exist_ok=True)

        # Extract training config
        train_config = self.config.get("training", {})

        self.epochs = train_config.get("epochs", 1)
        self.lr = train_config.get("learning_rate", 1e-4)
        self.weight_decay = train_config.get("weight_decay", 1e-5)
        self.warmup_steps = train_config.get("warmup_steps", 500)
        self.gradient_clip = train_config.get("gradient_clip", 1.0)

        # Logging config
        log_config = self.config.get("logging", {})
        self.log_interval = log_config.get("log_interval", 100)
        self.save_interval = log_config.get("save_interval", 1000)
        self.use_wandb = log_config.get("use_wandb", False)

        # Setup optimizer and scheduler
        self.optimizer = self._setup_optimizer()
        self.scheduler = self._setup_scheduler()

        # Training state
        self.global_step = 0
        self.best_val_loss = float("inf")

        # Initialize wandb if enabled
        if self.use_wandb:
            self._init_wandb()

    def _setup_optimizer(self) -> AdamW:
        """Setup AdamW optimizer."""
        return AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

    def _setup_scheduler(self):
        """Setup learning rate scheduler with warmup."""
        total_steps = len(self.train_loader) * self.epochs

        # Linear warmup
        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=self.warmup_steps,
        )

        # Cosine annealing after warmup
        cosine_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps - self.warmup_steps,
            eta_min=self.lr * 0.01,
        )

        # Combine schedulers
        scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[self.warmup_steps],
        )

        return scheduler

    def _init_wandb(self):
        """Initialize Weights & Biases logging."""
        try:
            import wandb

            log_config = self.config.get("logging", {})
            wandb.init(
                project=log_config.get("project_name", "dacs-phase1"),
                config=self.config,
            )
            wandb.watch(self.model)
        except ImportError:
            print("wandb not installed, disabling wandb logging")
            self.use_wandb = False

    def train(self) -> Dict[str, float]:
        """
        Run the training loop.

        Returns:
            Dictionary of final training metrics
        """
        print(f"Starting training for {self.epochs} epoch(s)")
        print(f"Total batches per epoch: {len(self.train_loader)}")
        print(f"Device: {self.device}")

        self.model.train()
        self.model.to(self.device)

        epoch_losses = []

        for epoch in range(self.epochs):
            epoch_loss = self._train_epoch(epoch)
            epoch_losses.append(epoch_loss)

            # Validation
            if self.val_loader is not None:
                val_loss = self._validate()
                print(f"Epoch {epoch + 1}/{self.epochs} - "
                      f"Train Loss: {epoch_loss:.4f}, Val Loss: {val_loss:.4f}")

                # Save best model
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint("best_model.pt")
            else:
                print(f"Epoch {epoch + 1}/{self.epochs} - Train Loss: {epoch_loss:.4f}")

        # Save final checkpoint
        self.save_checkpoint("final_model.pt")

        return {
            "final_train_loss": epoch_losses[-1],
            "best_val_loss": self.best_val_loss if self.val_loader else None,
            "total_steps": self.global_step,
        }

    def _train_epoch(self, epoch: int) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch + 1}")

        for batch in pbar:
            loss = self._train_step(batch)
            total_loss += loss
            num_batches += 1

            # Update progress bar
            pbar.set_postfix({
                "loss": f"{loss:.4f}",
                "lr": f"{self.scheduler.get_last_lr()[0]:.2e}",
            })

            # Logging
            if self.global_step % self.log_interval == 0:
                self._log_metrics({
                    "train/loss": loss,
                    "train/lr": self.scheduler.get_last_lr()[0],
                    "train/step": self.global_step,
                })

            # Save checkpoint periodically
            if self.global_step % self.save_interval == 0 and self.global_step > 0:
                self.save_checkpoint(f"checkpoint_step_{self.global_step}.pt")

            self.global_step += 1

        return total_loss / num_batches

    def _train_step(self, batch: Dict[str, torch.Tensor]) -> float:
        """Execute a single training step."""
        images = batch["image"].to(self.device)
        target_actions = batch["action"].to(self.device)

        # Forward pass
        self.optimizer.zero_grad()
        if isinstance(self.model, ProxyModelDiscrete):
            logits, _ = self.model(images)
            loss = self.model.compute_loss(logits, target_actions)
        else:
            predicted_actions = self.model(images)
            loss = self.model.compute_loss(predicted_actions, target_actions)

        # Backward pass
        loss.backward()

        # Gradient clipping
        if self.gradient_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.gradient_clip,
            )

        # Optimizer step
        self.optimizer.step()
        self.scheduler.step()

        return loss.item()

    def _validate(self) -> float:
        """Run validation loop."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                images = batch["image"].to(self.device)
                target_actions = batch["action"].to(self.device)

                if isinstance(self.model, ProxyModelDiscrete):
                    logits, _ = self.model(images)
                    loss = self.model.compute_loss(logits, target_actions)
                else:
                    predicted_actions = self.model(images)
                    loss = self.model.compute_loss(predicted_actions, target_actions)

                total_loss += loss.item()
                num_batches += 1

        val_loss = total_loss / num_batches

        self._log_metrics({"val/loss": val_loss})

        return val_loss

    def _log_metrics(self, metrics: Dict[str, float]):
        """Log metrics to wandb if enabled."""
        if self.use_wandb:
            try:
                import wandb
                wandb.log(metrics, step=self.global_step)
            except:
                pass

    def save_checkpoint(self, filename: str):
        """Save a model checkpoint."""
        checkpoint_path = os.path.join(self.output_dir, filename)

        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "global_step": self.global_step,
            "config": self.config,
        }

        torch.save(checkpoint, checkpoint_path)
        print(f"Saved checkpoint: {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path: str):
        """Load a model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.global_step = checkpoint["global_step"]

        print(f"Loaded checkpoint from {checkpoint_path}")


def train_proxy_model(
    config: Dict[str, Any],
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    device: str = "cuda",
    output_dir: str = "outputs",
) -> ProxyModel:
    """
    High-level function to train the proxy model.

    Args:
        config: Training configuration
        train_loader: Training data loader
        val_loader: Optional validation data loader
        device: Device to train on
        output_dir: Output directory

    Returns:
        Trained ProxyModel
    """
    from dacs.model import create_proxy_model

    # Determine action dimension from data
    sample_batch = next(iter(train_loader))
    action_dim = sample_batch["action"].shape[1]

    # Update config with action dimension
    if "model" not in config:
        config["model"] = {}
    config["model"]["action_dim"] = action_dim

    # Create model
    model = create_proxy_model(config, device)
    print(f"Created proxy model with {sum(p.numel() for p in model.parameters()):,} parameters")

    # Create trainer and train
    trainer = ProxyTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
        output_dir=output_dir,
    )

    metrics = trainer.train()
    print(f"Training complete. Final metrics: {metrics}")

    return model


if __name__ == "__main__":
    # Test training with synthetic data
    from dacs.dataset import SyntheticDataset, create_dataloader
    from dacs.model import ProxyModel

    print("Testing ProxyTrainer with synthetic data...")

    # Create synthetic dataset
    dataset = SyntheticDataset(num_samples=1000, action_dim=7)
    train_loader = create_dataloader(dataset, batch_size=32)

    # Create model
    model = ProxyModel(action_dim=7)

    # Test training for a few steps
    device = "cpu"  # Use CPU for testing
    trainer = ProxyTrainer(
        model=model,
        train_loader=train_loader,
        config={"training": {"epochs": 1}},
        device=device,
        output_dir="test_outputs",
    )

    # Train
    metrics = trainer.train()
    print(f"Test training complete: {metrics}")
