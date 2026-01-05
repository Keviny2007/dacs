#!/usr/bin/env python3
"""
Play back a robot episode as a video.
"""

import argparse
from pathlib import Path
import sys

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from dacs.dataset import load_lerobot_dataset
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(description="Play back a robot episode")
    parser.add_argument(
        "--episode",
        type=int,
        default=0,
        help="Episode index to play (0-based)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="aloha_static_coffee",
        help="Dataset name",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Max samples to load (default: all)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output video file (optional, e.g. episode_0.mp4)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Playback FPS",
    )
    args = parser.parse_args()

    # Load dataset
    print(f"Loading dataset...")
    dataset = load_lerobot_dataset(
        dataset_name=args.dataset,
        image_size=224,
        max_samples=args.max_samples,
        normalize_actions=False,  # Don't need actions for visualization
    )
    
    # Access raw lerobot dataset to get episode info
    raw_dataset = dataset.lerobot_dataset
    
    # First pass: Find all indices belonging to the episode (fast)
    print(f"Finding samples from episode {args.episode}...")

    # Access episode indices efficiently using the underlying dataset
    # LeRobot stores this in a column, so we can get it all at once
    try:
        # Try to get episode_data_index if available (faster)
        if hasattr(raw_dataset, 'episode_data_index'):
            episode_data = raw_dataset.episode_data_index
            if args.episode in episode_data['episode_index']:
                ep_start = episode_data[episode_data['episode_index'] == args.episode]['from'].iloc[0]
                ep_end = episode_data[episode_data['episode_index'] == args.episode]['to'].iloc[0]
                episode_indices = list(range(ep_start, ep_end))
        else:
            raise AttributeError("episode_data_index not available")
    except (AttributeError, KeyError):
        # Fallback: scan through samples (slower)
        episode_indices = []
        found_episode = False
        for idx in tqdm(range(len(dataset)), desc="Scanning episodes"):
            sample = raw_dataset[idx]
            ep_idx = int(sample["episode_index"].item())
            if ep_idx == args.episode:
                episode_indices.append(idx)
                found_episode = True
            elif found_episode:
                # We've moved past the episode, stop scanning
                break

    if not episode_indices:
        if args.max_samples:
            print(f"Error: Episode {args.episode} not found in the first {args.max_samples} samples.")
            print(f"Try a different episode index or increase --max-samples.")
        else:
            print(f"Error: Episode {args.episode} not found in dataset.")
            print(f"Try a different episode index.")
        return

    print(f"Found {len(episode_indices)} frames for episode {args.episode}")
    print(f"Sample indices: {episode_indices[0]} to {episode_indices[-1]}")

    # Second pass: Load and process only the images for this episode
    print("Loading images...")
    episode_samples = []
    for idx in tqdm(episode_indices, desc="Loading frames"):
        # Get and denormalize image
        processed_sample = dataset[idx]
        image = processed_sample["image"]

        mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
        std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
        image = image.numpy() * std + mean
        image = np.clip(image, 0, 1)
        image = np.transpose(image, (1, 2, 0))

        episode_samples.append(image)
    
    # Create animation
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.axis('off')
    
    im = ax.imshow(episode_samples[0])
    title = ax.set_title(f"Episode {args.episode} - Frame 0/{len(episode_samples)}")
    
    def update(frame):
        im.set_array(episode_samples[frame])
        title.set_text(f"Episode {args.episode} - Frame {frame+1}/{len(episode_samples)}")
        return [im, title]
    
    anim = animation.FuncAnimation(
        fig, update, frames=len(episode_samples),
        interval=1000//args.fps, blit=True, repeat=True
    )
    
    if args.output:
        print(f"Saving video to {args.output}...")
        Writer = animation.writers['ffmpeg']
        writer = Writer(fps=args.fps, metadata=dict(artist='DACS'), bitrate=1800)
        anim.save(args.output, writer=writer)
        print(f"Saved!")
    else:
        print(f"Playing episode {args.episode}... (close window to exit)")
        plt.show()


if __name__ == "__main__":
    main()
