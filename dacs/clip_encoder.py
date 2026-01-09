"""
CLIP encoder for semantic visual feature extraction.

Wraps OpenAI's CLIP (ViT-B/32) model for extracting semantic embeddings
from images for coreset selection.

References:
- Radford et al. (2021): Learning Transferable Visual Models From Natural Language Supervision
- https://github.com/openai/CLIP
"""

from typing import Optional, Dict, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import h5py


class CLIPEncoder:
    """
    Wrapper for OpenAI CLIP (ViT-B/32) for extracting semantic visual features.

    Features:
    - Batch processing with GPU acceleration
    - Mixed precision (fp16) support for faster inference
    - Progress tracking
    - Automatic denormalization from ImageNet to CLIP preprocessing

    Note: The input images are expected to be normalized with ImageNet stats
    (as done by LeRobotDatasetWrapper). This class handles denormalization
    and applies CLIP's preprocessing.
    """

    def __init__(
        self,
        model_name: str = "ViT-B/32",
        device: str = "cuda",
        batch_size: int = 128,
        use_fp16: bool = True,
    ):
        """
        Args:
            model_name: CLIP model variant (default: "ViT-B/32")
            device: Device for inference ("cuda", "mps", or "cpu")
            batch_size: Batch size for encoding
            use_fp16: Use mixed precision for faster inference
        """
        try:
            import clip
        except ImportError:
            raise ImportError(
                "CLIP is required. Install with:\n"
                "  pip install ftfy regex tqdm\n"
                "  pip install git+https://github.com/openai/CLIP.git"
            )

        self.device = device
        self.batch_size = batch_size
        self.use_fp16 = use_fp16
        self.model_name = model_name

        print(f"Loading CLIP model: {model_name}")
        self.model, self.preprocess = clip.load(model_name, device=device)
        self.model.eval()

        # Enable fp16 for faster inference
        if use_fp16 and device == "cuda":
            self.model = self.model.half()

        # CLIP ViT-B/32 output dimension
        self.embedding_dim = 512

        # ImageNet normalization stats (for denormalization)
        self.imagenet_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.imagenet_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

        # CLIP normalization stats
        self.clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
        self.clip_std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)

        print(f"CLIP model loaded on {device}")
        print(f"Embedding dimension: {self.embedding_dim}")
        print(f"Using fp16: {use_fp16}")

    def encode_dataset(
        self,
        dataloader: DataLoader,
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        Encode all images in a dataset.

        Args:
            dataloader: DataLoader for the dataset (should have shuffle=False)
            show_progress: Show progress bar

        Returns:
            embeddings: (N, 512) array of CLIP embeddings
        """
        all_embeddings = []

        iterator = tqdm(dataloader, desc="Encoding with CLIP") if show_progress else dataloader

        with torch.no_grad():
            for batch in iterator:
                # Get images from batch
                images = batch["image"]  # (B, 3, H, W), ImageNet normalized

                # Encode batch
                embeddings = self.encode_batch(images)

                # Store as numpy
                all_embeddings.append(embeddings.cpu().numpy())

        # Concatenate all batches
        all_embeddings = np.concatenate(all_embeddings, axis=0)

        print(f"Encoded {len(all_embeddings)} images")
        print(f"Embedding shape: {all_embeddings.shape}")

        return all_embeddings

    def encode_batch(
        self,
        images: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode a single batch of images.

        Args:
            images: (B, 3, H, W) tensor with ImageNet normalization

        Returns:
            features: (B, 512) tensor of CLIP embeddings
        """
        # Move to device
        images = images.to(self.device)

        # Step 1: Denormalize from ImageNet
        imagenet_mean = self.imagenet_mean.to(images.device)
        imagenet_std = self.imagenet_std.to(images.device)
        images = images * imagenet_std + imagenet_mean

        # Step 2: Apply CLIP normalization
        clip_mean = self.clip_mean.to(images.device)
        clip_std = self.clip_std.to(images.device)
        images = (images - clip_mean) / clip_std

        # Step 3: Resize to CLIP input size (224x224)
        # Images should already be 224x224 from dataset, but ensure correct size
        if images.shape[-2:] != (224, 224):
            images = F.interpolate(images, size=(224, 224), mode='bilinear', align_corners=False)

        # Step 4: Extract features with fp16 if enabled
        if self.use_fp16 and self.device == "cuda":
            with torch.cuda.amp.autocast():
                features = self.model.encode_image(images)
        else:
            features = self.model.encode_image(images)

        # Normalize embeddings to unit vectors (standard for CLIP)
        features = F.normalize(features.float(), p=2, dim=1)

        return features


def save_embeddings(
    embeddings: np.ndarray,
    indices: np.ndarray,
    output_path: str,
    metadata: Optional[Dict] = None,
):
    """
    Save embeddings to disk with metadata using HDF5.

    HDF5 provides efficient storage and loading for large arrays.

    Args:
        embeddings: (N, d) array of embeddings
        indices: (N,) array of sample indices
        output_path: Path to save (should end with .h5)
        metadata: Optional metadata dict (e.g., {"model": "ViT-B/32", "n_samples": 273000})
    """
    # Convert Path object to string if needed
    output_path = str(output_path)

    if not output_path.endswith('.h5'):
        output_path += '.h5'

    print(f"Saving embeddings to {output_path}")

    with h5py.File(output_path, 'w') as f:
        # Save embeddings with compression
        # Use dynamic chunk size (don't exceed data size)
        chunk_size = min(1000, embeddings.shape[0])
        f.create_dataset(
            'embeddings',
            data=embeddings,
            compression='gzip',
            compression_opts=4,
            chunks=(chunk_size, embeddings.shape[1]),
        )

        # Save indices
        f.create_dataset('indices', data=indices)

        # Save metadata
        if metadata is not None:
            for key, value in metadata.items():
                f.attrs[key] = value

    print(f"Saved {len(embeddings)} embeddings")
    print(f"File size: {_get_file_size_mb(output_path):.2f} MB")


def load_embeddings(
    input_path: str,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Load embeddings from disk.

    Args:
        input_path: Path to HDF5 file

    Returns:
        embeddings: (N, d) array
        indices: (N,) array
        metadata: Dict of metadata
    """
    print(f"Loading embeddings from {input_path}")

    with h5py.File(input_path, 'r') as f:
        embeddings = f['embeddings'][:]
        indices = f['indices'][:]

        # Load metadata
        metadata = dict(f.attrs)

    print(f"Loaded {len(embeddings)} embeddings")
    print(f"Embedding shape: {embeddings.shape}")

    return embeddings, indices, metadata


def _get_file_size_mb(path: str) -> float:
    """Get file size in megabytes."""
    import os
    size_bytes = os.path.getsize(path)
    size_mb = size_bytes / (1024 * 1024)
    return size_mb


if __name__ == "__main__":
    # Test CLIP encoder on synthetic data
    print("Testing CLIPEncoder...")

    from dacs.dataset import SyntheticDataset, create_dataloader

    # Create small synthetic dataset
    dataset = SyntheticDataset(num_samples=100)
    dataloader = create_dataloader(dataset, batch_size=16, shuffle=False)

    # Test encoder
    encoder = CLIPEncoder(device="cuda" if torch.cuda.is_available() else "cpu")
    embeddings = encoder.encode_dataset(dataloader, show_progress=True)

    print(f"Embeddings shape: {embeddings.shape}")
    print(f"Embeddings dtype: {embeddings.dtype}")
    print(f"Embeddings range: [{embeddings.min():.4f}, {embeddings.max():.4f}]")

    # Test save/load
    import tempfile
    import os

    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = os.path.join(tmpdir, "test_embeddings.h5")

        # Save
        save_embeddings(
            embeddings=embeddings,
            indices=np.arange(len(embeddings)),
            output_path=save_path,
            metadata={"model": "ViT-B/32", "n_samples": len(embeddings)},
        )

        # Load
        loaded_embeddings, loaded_indices, loaded_metadata = load_embeddings(save_path)

        # Verify
        assert np.allclose(embeddings, loaded_embeddings), "Embeddings don't match"
        assert np.array_equal(loaded_indices, np.arange(len(embeddings))), "Indices don't match"
        assert loaded_metadata["model"] == "ViT-B/32", "Metadata doesn't match"

        print("Save/load test passed!")
