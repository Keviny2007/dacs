#!/usr/bin/env python3
"""
Phase 1: Extract CLIP embeddings from all frames.

This script loads a dataset and extracts CLIP (ViT-B/32) semantic embeddings
for all frames. The embeddings are saved to disk along with episode metadata
for use in Phase 2 (episode aggregation and coreset selection).

Usage:
    python scripts/extract_clip_embeddings.py \\
        --dataset /path/to/libero/dataset \\
        --output-dir outputs/libero_episode_coreset/clip_embeddings \\
        --batch-size 128 \\
        --use-fp16 \\
        --device cuda

Output files:
    - {output_dir}/frame_embeddings.h5: CLIP embeddings (N_frames, 512)
    - {output_dir}/frame_metadata.json: Episode/frame indices for each frame
"""

import argparse
from pathlib import Path
import json
import numpy as np
import torch
import ssl

# Fix SSL certificate verification for macOS
ssl._create_default_https_context = ssl._create_unverified_context

from dacs.dataset import load_lerobot_dataset, create_dataloader
from dacs.clip_encoder import CLIPEncoder, save_embeddings
from dacs.episode_coreset import extract_episode_metadata


def main():
    parser = argparse.ArgumentParser(
        description="Phase 1: Extract CLIP embeddings from all frames"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Dataset name or path (e.g., 'aloha_static_coffee' or '/path/to/libero')",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/libero_episode_coreset/clip_embeddings",
        help="Directory to save embeddings and metadata",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Batch size for CLIP encoding",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of samples to process (for testing)",
    )
    parser.add_argument(
        "--use-fp16",
        action="store_true",
        help="Use fp16 for faster inference (requires CUDA)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for inference (cuda, mps, or cpu)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of dataloader workers",
    )

    args = parser.parse_args()

    print("="*80)
    print("Phase 1: CLIP Embedding Extraction")
    print("="*80)
    print(f"Dataset: {args.dataset}")
    print(f"Output directory: {args.output_dir}")
    print(f"Batch size: {args.batch_size}")
    print(f"Device: {args.device}")
    print(f"Use fp16: {args.use_fp16}")
    print("="*80 + "\n")

    # Step 1: Load dataset
    print("Step 1: Loading dataset...")
    dataset = load_lerobot_dataset(
        dataset_name=args.dataset,
        max_samples=args.max_samples,
    )
    print(f"Loaded {len(dataset)} samples\n")

    # Step 2: Extract episode metadata
    print("Step 2: Extracting episode metadata...")
    metadata = extract_episode_metadata(dataset, show_progress=True)
    print()

    # Step 3: Create CLIP encoder
    print("Step 3: Creating CLIP encoder...")
    encoder = CLIPEncoder(
        model_name="ViT-B/32",
        device=args.device,
        batch_size=args.batch_size,
        use_fp16=args.use_fp16,
    )
    print()

    # Step 4: Create dataloader
    print("Step 4: Creating dataloader...")
    dataloader = create_dataloader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,  # Important: preserve order for metadata alignment
        num_workers=args.num_workers,
        pin_memory=(args.device == "cuda"),
        drop_last=False,  # Important: process all samples, don't drop last batch
    )
    print(f"Created dataloader with {len(dataloader)} batches\n")

    # Step 5: Encode all frames
    print("Step 5: Encoding frames with CLIP...")
    embeddings = encoder.encode_dataset(dataloader, show_progress=True)
    indices = np.arange(len(embeddings))
    print()

    # Step 6: Save embeddings and metadata
    print("Step 6: Saving results...")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save embeddings
    save_embeddings(
        embeddings=embeddings,
        indices=indices,
        output_path=output_dir / "frame_embeddings.h5",
        metadata={
            "dataset": args.dataset,
            "model": "ViT-B/32",
            "n_samples": len(embeddings),
            "embedding_dim": 512,
        }
    )

    # Save metadata
    metadata_path = output_dir / "frame_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata to {metadata_path}")

    # Print summary
    print("\n" + "="*80)
    print("Phase 1 Complete!")
    print("="*80)
    print(f"Encoded {len(embeddings)} frames")
    print(f"Output directory: {args.output_dir}")
    print(f"  - frame_embeddings.h5 ({embeddings.shape})")
    print(f"  - frame_metadata.json ({len(metadata)} entries)")
    print("\nNext step: Run Phase 2-3 with scripts/select_episode_coreset.py")
    print("="*80)


if __name__ == "__main__":
    main()
