"""
Proxy Model for DACS Phase 1.

A lightweight model (DinoV2 backbone) trained to predict robot actions
from visual observations. This "scout" model is used to score the difficulty
of training samples based on action prediction error.
"""

from typing import Optional, Dict, Any, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialSoftmax(nn.Module):
    """
    Spatial Softmax layer for converting spatial feature maps to coordinates.

    Commonly used in visuomotor policies to extract "where" information from
    visual features. Each feature channel produces an (x, y) coordinate via
    softmax-weighted average of spatial locations.

    Reference: Levine et al. "End-to-End Training of Deep Visuomotor Policies"
    """

    def __init__(self, height: int, width: int, channel: int):
        """
        Args:
            height: Spatial height of input feature map
            width: Spatial width of input feature map
            channel: Number of feature channels
        """
        super().__init__()
        self.height = height
        self.width = width
        self.channel = channel

        # Create coordinate grid [0, 1] normalized
        pos_x, pos_y = torch.meshgrid(
            torch.linspace(0, 1, width),
            torch.linspace(0, 1, height),
            indexing='xy'
        )
        # Register as buffer (not a parameter, but part of state_dict)
        self.register_buffer('pos_x', pos_x.reshape(height * width))
        self.register_buffer('pos_y', pos_y.reshape(height * width))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Apply spatial softmax.

        Args:
            features: Input features [B, C, H, W]

        Returns:
            Coordinates [B, C*2] where each channel produces (x, y)
        """
        B, C, H, W = features.shape
        assert C == self.channel and H == self.height and W == self.width

        # Flatten spatial dimensions: [B, C, H*W]
        features_flat = features.view(B, C, H * W)

        # Apply softmax over spatial dimension: [B, C, H*W]
        softmax_attention = F.softmax(features_flat, dim=2)

        # Compute expected x and y coordinates
        # Expected x: [B, C]
        expected_x = torch.sum(self.pos_x * softmax_attention, dim=2)
        # Expected y: [B, C]
        expected_y = torch.sum(self.pos_y * softmax_attention, dim=2)

        # Concatenate coordinates: [B, C*2]
        coords = torch.cat([expected_x, expected_y], dim=1)

        return coords


class ProxyModel(nn.Module):
    """
    Proxy model for scoring training samples.

    Architecture:
        - Visual encoder: DinoV2-base (pretrained)
        - Spatial Softmax: Extract spatial coordinates from patch tokens
        - Action head: 2-layer MLP
        - Output: Predicted continuous action

    The model is trained with MSE loss to predict expert actions.
    After training, the prediction error indicates sample "difficulty".
    """

    def __init__(
        self,
        action_dim: int = 7,
        hidden_dim: int = 768,
        pretrained: bool = True,
        dropout: float = 0.1,
        image_size: int = 224,
    ):
        """
        Args:
            action_dim: Dimensionality of the action space
            hidden_dim: Hidden dimension for the MLP head (default 768 to match DinoV2-base)
            pretrained: Whether to use pretrained DinoV2 weights
            dropout: Dropout probability
            image_size: Input image size (default 224)
        """
        super().__init__()

        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.image_size = image_size

        # Visual encoder: DinoV2-base
        try:
            from transformers import AutoModel
            if pretrained:
                self.encoder = AutoModel.from_pretrained('facebook/dinov2-base')
                # Freeze the encoder during initial training (optional - can be unfrozen later)
                for param in self.encoder.parameters():
                    param.requires_grad = False
            else:
                # Load without pretrained weights
                from transformers import Dinov2Config
                config = Dinov2Config()
                self.encoder = AutoModel.from_config(config)
        except ImportError:
            # Fallback to torch.hub if transformers not available
            if pretrained:
                self.encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
                for param in self.encoder.parameters():
                    param.requires_grad = False
            else:
                self.encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14', pretrained=False)

        self.encoder_dim = 768  # DinoV2-base output dimension
        self.patch_size = 14    # DinoV2 patch size
        self.num_patches = image_size // self.patch_size  # 224 // 14 = 16

        # Spatial Softmax to extract coordinates from patch tokens
        self.spatial_softmax = SpatialSoftmax(
            height=self.num_patches,
            width=self.num_patches,
            channel=self.encoder_dim
        )

        # Spatial softmax outputs (x, y) for each of 768 channels = 1536 features
        spatial_features_dim = self.encoder_dim * 2

        # Action prediction head (2-layer MLP)
        self.action_head = nn.Sequential(
            nn.Linear(spatial_features_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, action_dim),
        )

        # Initialize action head
        self._init_weights()

    def _init_weights(self):
        """Initialize the action head weights."""
        for module in self.action_head.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            images: Batch of images [B, C, H, W]

        Returns:
            Predicted actions [B, action_dim]
        """
        # Encode images with DinoV2 - returns patch tokens
        # DinoV2 outputs: [B, num_patches^2 + 1, encoder_dim]
        # First token is CLS, rest are spatial patches

        # Handle both transformers and torch.hub APIs
        if hasattr(self.encoder, 'forward_features'):
            # torch.hub API
            features = self.encoder.forward_features(images)  # [B, 257, 768]
        else:
            # transformers API
            outputs = self.encoder(images)
            features = outputs.last_hidden_state  # [B, 257, 768]

        # Extract patch tokens (exclude CLS token at index 0)
        patch_tokens = features[:, 1:, :]  # [B, 256, 768]

        # Reshape to spatial grid: [B, 768, 16, 16]
        B = patch_tokens.shape[0]
        patch_tokens = patch_tokens.transpose(1, 2).reshape(
            B, self.encoder_dim, self.num_patches, self.num_patches
        )

        # Apply spatial softmax to get coordinates
        spatial_features = self.spatial_softmax(patch_tokens)  # [B, 1536]

        # Predict actions
        actions = self.action_head(spatial_features)  # [B, action_dim]

        return actions

    def get_features(self, images: torch.Tensor) -> torch.Tensor:
        """
        Get visual features without action prediction.

        Args:
            images: Batch of images [B, C, H, W]

        Returns:
            Spatial features [B, encoder_dim * 2]
        """
        # Handle both transformers and torch.hub APIs
        if hasattr(self.encoder, 'forward_features'):
            features = self.encoder.forward_features(images)
        else:
            outputs = self.encoder(images)
            features = outputs.last_hidden_state

        patch_tokens = features[:, 1:, :]
        B = patch_tokens.shape[0]
        patch_tokens = patch_tokens.transpose(1, 2).reshape(
            B, self.encoder_dim, self.num_patches, self.num_patches
        )
        spatial_features = self.spatial_softmax(patch_tokens)
        return spatial_features

    def compute_loss(
        self,
        predicted: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute MSE loss between predicted and target actions.

        Args:
            predicted: Predicted actions [B, action_dim]
            target: Ground truth actions [B, action_dim]

        Returns:
            MSE loss scalar
        """
        return F.mse_loss(predicted, target)

    def compute_action_error(
        self,
        images: torch.Tensor,
        target_actions: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute per-sample L2 action error (used for scoring).

        Args:
            images: Batch of images [B, C, H, W]
            target_actions: Ground truth actions [B, action_dim]

        Returns:
            Per-sample L2 error [B]
        """
        with torch.no_grad():
            predicted = self.forward(images)
            # L2 error per sample
            error = torch.norm(predicted - target_actions, p=2, dim=1)
        return error


class ProxyModelDiscrete(nn.Module):
    """
    Proxy model with discretized action space for entropy-based scoring.

    This variant outputs a categorical distribution over discretized actions,
    allowing for entropy-based difficulty scoring (Action Entropy metric).
    """

    def __init__(
        self,
        action_dim: int = 7,
        num_bins: int = 256,
        hidden_dim: int = 768,
        pretrained: bool = True,
        dropout: float = 0.1,
        image_size: int = 224,
    ):
        """
        Args:
            action_dim: Dimensionality of the action space
            num_bins: Number of discrete bins per action dimension
            hidden_dim: Hidden dimension for the MLP head (default 768 to match DinoV2-base)
            pretrained: Whether to use pretrained DinoV2 weights
            dropout: Dropout probability
            image_size: Input image size (default 224)
        """
        super().__init__()

        self.action_dim = action_dim
        self.num_bins = num_bins
        self.hidden_dim = hidden_dim
        self.image_size = image_size

        # Visual encoder: DinoV2-base
        try:
            from transformers import AutoModel
            if pretrained:
                self.encoder = AutoModel.from_pretrained('facebook/dinov2-base')
                # Freeze the encoder during initial training
                for param in self.encoder.parameters():
                    param.requires_grad = False
            else:
                from transformers import Dinov2Config
                config = Dinov2Config()
                self.encoder = AutoModel.from_config(config)
        except ImportError:
            # Fallback to torch.hub if transformers not available
            if pretrained:
                self.encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
                for param in self.encoder.parameters():
                    param.requires_grad = False
            else:
                self.encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14', pretrained=False)

        self.encoder_dim = 768  # DinoV2-base output dimension
        self.patch_size = 14    # DinoV2 patch size
        self.num_patches = image_size // self.patch_size  # 224 // 14 = 16

        # Spatial Softmax to extract coordinates from patch tokens
        self.spatial_softmax = SpatialSoftmax(
            height=self.num_patches,
            width=self.num_patches,
            channel=self.encoder_dim
        )

        # Spatial softmax outputs (x, y) for each of 768 channels = 1536 features
        spatial_features_dim = self.encoder_dim * 2

        # Action prediction heads (one per action dimension)
        self.action_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(spatial_features_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_bins),
            )
            for _ in range(action_dim)
        ])

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            images: Batch of images [B, C, H, W]

        Returns:
            Tuple of:
                - logits: [B, action_dim, num_bins]
                - predicted_actions: [B, action_dim] (continuous, from argmax)
        """
        # Encode images with DinoV2 and apply spatial softmax
        # Handle both transformers and torch.hub APIs
        if hasattr(self.encoder, 'forward_features'):
            features = self.encoder.forward_features(images)
        else:
            outputs = self.encoder(images)
            features = outputs.last_hidden_state

        patch_tokens = features[:, 1:, :]
        B = patch_tokens.shape[0]
        patch_tokens = patch_tokens.transpose(1, 2).reshape(
            B, self.encoder_dim, self.num_patches, self.num_patches
        )
        spatial_features = self.spatial_softmax(patch_tokens)  # [B, 1536]

        logits_list = []
        for head in self.action_heads:
            logits_list.append(head(spatial_features))

        logits = torch.stack(logits_list, dim=1)  # [B, action_dim, num_bins]

        # Convert to continuous actions via argmax
        bin_indices = logits.argmax(dim=-1)  # [B, action_dim]
        # Map bins to [-1, 1] range
        predicted_actions = (bin_indices.float() / (self.num_bins - 1)) * 2 - 1

        return logits, predicted_actions

    def compute_entropy(self, images: torch.Tensor) -> torch.Tensor:
        """
        Compute per-sample action entropy (used for scoring).

        High entropy = high uncertainty = "hard" sample

        Args:
            images: Batch of images [B, C, H, W]

        Returns:
            Per-sample mean entropy [B]
        """
        with torch.no_grad():
            logits, _ = self.forward(images)  # [B, action_dim, num_bins]

            # Compute softmax probabilities
            probs = F.softmax(logits, dim=-1)  # [B, action_dim, num_bins]

            # Compute entropy per action dimension
            log_probs = F.log_softmax(logits, dim=-1)
            entropy = -torch.sum(probs * log_probs, dim=-1)  # [B, action_dim]

            # Mean entropy across action dimensions
            mean_entropy = entropy.mean(dim=1)  # [B]

        return mean_entropy

    def compute_loss(
        self,
        logits: torch.Tensor,
        target_actions: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute cross-entropy loss per action dimension after discretizing targets.

        Args:
            logits: [B, action_dim, num_bins]
            target_actions: continuous actions [B, action_dim] assumed in [-1, 1]

        Returns:
            Scalar loss (mean over batch and action dims)
        """
        # Map continuous targets in [-1, 1] to bin indices
        bins = ((target_actions + 1) * 0.5 * (self.num_bins - 1)).round()
        bins = bins.clamp(0, self.num_bins - 1).long()

        logits_flat = logits.view(-1, self.num_bins)
        targets_flat = bins.view(-1)

        loss = F.cross_entropy(logits_flat, targets_flat)
        return loss


def create_proxy_model(
    config: Dict[str, Any],
    device: str = "cuda",
) -> ProxyModel:
    """
    Factory function to create a proxy model from config.

    Args:
        config: Configuration dictionary
        device: Device to place model on

    Returns:
        ProxyModel instance
    """
    model_config = config.get("model", {})

    model = ProxyModel(
        action_dim=model_config.get("action_dim", 7),
        hidden_dim=model_config.get("hidden_dim", 768),
        pretrained=model_config.get("pretrained_backbone", True),
    )

    return model.to(device)


if __name__ == "__main__":
    # Test the proxy model
    print("Testing ProxyModel...")

    model = ProxyModel(action_dim=7)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test forward pass
    batch_size = 4
    dummy_images = torch.randn(batch_size, 3, 224, 224)
    dummy_actions = torch.randn(batch_size, 7)

    predicted = model(dummy_images)
    print(f"Predicted actions shape: {predicted.shape}")

    loss = model.compute_loss(predicted, dummy_actions)
    print(f"Loss: {loss.item():.4f}")

    error = model.compute_action_error(dummy_images, dummy_actions)
    print(f"Per-sample errors: {error}")

    print("\nTesting ProxyModelDiscrete...")
    model_discrete = ProxyModelDiscrete(action_dim=7, num_bins=256)

    logits, pred_actions = model_discrete(dummy_images)
    print(f"Logits shape: {logits.shape}")
    print(f"Predicted actions shape: {pred_actions.shape}")

    entropy = model_discrete.compute_entropy(dummy_images)
    print(f"Entropy per sample: {entropy}")
