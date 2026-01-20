#!/usr/bin/env python3
"""
DINOv3 Embedding Visualization Debug Script

Similar to debug_yolo.py, this script visualizes DINOv3 embeddings on frames
to explore whether DINOv3 can be used for object detection/segmentation.

Usage:
    # Visualize single frame from parquet
    python debug_dino.py --frame 34 --parquet path/to/episode.parquet --camera wrist
    
    # Process entire video with stride
    python debug_dino.py --parquet path/to/episode.parquet --camera wrist --stride 10
    
    # Use different model size
    python debug_dino.py --frame 0 --parquet path/to/episode.parquet --camera wrist --model-size base
    
    # Visualize from video file
    python debug_dino.py --video path/to/video.mp4 --stride 5
"""

import argparse
import numpy as np
import cv2
from pathlib import Path
from typing import List, Optional
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data_inpainting.dino_embeddings import DINOv3Embedder


def load_frames_from_parquet(parquet_path: Path, camera: str) -> List[np.ndarray]:
    """
    Load frames from parquet file.
    
    Args:
        parquet_path: Path to parquet file
        camera: Camera name ("wrist" for wrist_image, "third" for 3pov_1)
    
    Returns:
        List of frames as RGB numpy arrays
    """
    import pandas as pd
    
    # Load parquet
    df = pd.read_parquet(parquet_path)
    
    # Determine column name
    if camera == "wrist":
        column_name = "wrist_image"
    elif camera == "third":
        column_name = "3pov_1"
    else:
        raise ValueError(f"Unknown camera: {camera}. Use 'wrist' or 'third'")
    
    if column_name not in df.columns:
        raise ValueError(f"Column '{column_name}' not found in parquet file. Available: {df.columns.tolist()}")
    
    print(f"  Loading {len(df)} frames from {column_name}...")
    
    frames = []
    for idx, image_entry in enumerate(df[column_name]):
        # Decode the image
        img_bytes = image_entry['bytes']
        if isinstance(img_bytes, bytes):
            np_arr = np.frombuffer(img_bytes, np.uint8)
            img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)  # BGR image
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)  # Convert to RGB
            frames.append(img_rgb)
        else:
            raise ValueError(f"Image data at index {idx} is not in byte format")
    
    return frames


def load_frames_from_video(video_path: Path) -> List[np.ndarray]:
    """Load frames from video file."""
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)
    
    cap.release()
    return frames


def load_frames_from_images(image_dir: Path) -> List[np.ndarray]:
    """Load frames from directory of images."""
    image_files = sorted(image_dir.glob("*.png")) + sorted(image_dir.glob("*.jpg"))
    frames = []
    
    for img_path in image_files:
        img = cv2.imread(str(img_path))
        frame_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)
    
    return frames


def create_visualization_grid(original: np.ndarray,
                              cluster_vis: np.ndarray,
                              overlay: np.ndarray,
                              n_clusters: int) -> np.ndarray:
    """
    Create a 3-panel visualization grid.
    
    Args:
        original: Original RGB frame
        cluster_vis: Clustering visualization
        overlay: Clustering overlay on original
        n_clusters: Number of clusters used
        
    Returns:
        grid: 3-panel grid image
    """
    # Ensure all images have same height
    h = original.shape[0]
    cluster_vis = cv2.resize(cluster_vis, (cluster_vis.shape[1], h))
    overlay = cv2.resize(overlay, (overlay.shape[1], h))
    
    # Add labels
    def add_label(img, text):
        img_copy = img.copy()
        cv2.putText(img_copy, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.8, (255, 255, 0), 2)
        return img_copy
    
    original_labeled = add_label(original, "Original")
    cluster_labeled = add_label(cluster_vis, f"Clusters (K={n_clusters})")
    overlay_labeled = add_label(overlay, "Overlay")
    
    # Concatenate horizontally
    grid = np.concatenate([original_labeled, cluster_labeled, overlay_labeled], axis=1)
    
    return grid


def process_frame(frame: np.ndarray, 
                 embedder: DINOv3Embedder,
                 n_clusters: int = 8,
                 output_dir: Optional[Path] = None,
                 frame_idx: Optional[int] = None,
                 verbose: bool = False) -> np.ndarray:
    """
    Process a single frame and create visualization.
    
    Args:
        frame: RGB frame
        embedder: DINOv3Embedder instance
        n_clusters: Number of clusters for K-means
        output_dir: Directory to save outputs
        frame_idx: Frame index for filename
        verbose: Print detailed info
        
    Returns:
        grid: Visualization grid
    """
    if verbose:
        print(f"\nProcessing frame {frame_idx}...")
        print(f"  Frame shape: {frame.shape}")
    
    # Extract clustering visualization
    cluster_vis = embedder.visualize_clustering(frame, n_clusters=n_clusters, resize_to_input=True)
    
    # Create overlay (blend clustering with original)
    overlay = cv2.addWeighted(frame, 0.5, cluster_vis, 0.5, 0)
    
    # Create visualization grid
    grid = create_visualization_grid(frame, cluster_vis, overlay, n_clusters)
    
    if verbose:
        print(f"  Clustering visualization shape: {cluster_vis.shape}")
        print(f"  Number of clusters: {n_clusters}")
        print(f"  Output grid shape: {grid.shape}")
    
    # Save outputs
    if output_dir and frame_idx is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save individual outputs
        frame_name = f"frame_{frame_idx:05d}"
        
        # Original
        original_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_dir / f"{frame_name}_original.png"), original_bgr)
        
        # Clustering
        cluster_bgr = cv2.cvtColor(cluster_vis, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_dir / f"{frame_name}_clusters_k{n_clusters}.png"), cluster_bgr)
        
        # Overlay
        overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_dir / f"{frame_name}_overlay.png"), overlay_bgr)
        
        # Grid
        grid_bgr = cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_dir / f"{frame_name}_grid.png"), grid_bgr)
        
        if verbose:
            print(f"  Saved to: {output_dir}/{frame_name}_*.png")
    
    return grid


def main():
    parser = argparse.ArgumentParser(description="Visualize DINOv3 embeddings on frames using K-means clustering")
    
    # Input source (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--parquet", type=Path, help="Path to parquet file")
    input_group.add_argument("--video", type=Path, help="Path to video file")
    input_group.add_argument("--image-dir", type=Path, help="Directory of images")
    
    # Frame selection
    parser.add_argument("--frame", type=int, help="Specific frame index to visualize (if not set, process all)")
    parser.add_argument("--stride", type=int, default=1, help="Process every Nth frame (default: 1)")
    
    # Parquet-specific
    parser.add_argument("--camera", type=str, choices=["wrist", "third"], 
                       help="Camera view (required for parquet)")
    
    # Model settings
    parser.add_argument("--model-size", type=str, default="large",
                       choices=["small", "small_plus", "base", "large", "huge_plus", "giant"],
                       help="DINOv3 model size (default: large)")
    
    # Clustering settings
    parser.add_argument("--n-clusters", type=int, default=8,
                       help="Number of clusters for K-means segmentation (default: 8)")
    
    # Output settings
    parser.add_argument("--output-dir", type=Path, default=Path("./logs/debug_output"),
                       help="Output directory for visualizations")
    parser.add_argument("--verbose", action="store_true", help="Print detailed information")
    
    args = parser.parse_args()
    
    # Validate parquet requirements
    if args.parquet and not args.camera:
        parser.error("--camera is required when using --parquet")
    
    # Load frames
    print("Loading frames...")
    if args.parquet:
        frames = load_frames_from_parquet(args.parquet, args.camera)
        source_name = f"{args.parquet.stem}_{args.camera}"
    elif args.video:
        frames = load_frames_from_video(args.video)
        source_name = args.video.stem
    else:  # image_dir
        frames = load_frames_from_images(args.image_dir)
        source_name = args.image_dir.name
    
    print(f"Total frames loaded: {len(frames)}")
    
    # Initialize DINOv3 embedder
    print(f"\nInitializing DINOv3 embedder (model_size={args.model_size})...")
    embedder = DINOv3Embedder(model_size=args.model_size)
    
    # Create output directory
    output_dir = args.output_dir / source_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Determine which frames to process
    if args.frame is not None:
        # Single frame
        if args.frame >= len(frames):
            print(f"Error: Frame {args.frame} out of range (max: {len(frames)-1})")
            return
        frame_indices = [args.frame]
    else:
        # All frames with stride
        frame_indices = list(range(0, len(frames), args.stride))
    
    print(f"\nProcessing {len(frame_indices)} frames...")
    
    # Process frames
    for idx, frame_idx in enumerate(frame_indices):
        frame = frames[frame_idx]
        
        # Process and visualize
        grid = process_frame(
            frame, 
            embedder,
            n_clusters=args.n_clusters,
            output_dir=output_dir,
            frame_idx=frame_idx,
            verbose=args.verbose
        )
        
        # Progress
        if not args.verbose:
            print(f"  Processed frame {frame_idx} ({idx+1}/{len(frame_indices)})")
    
    print(f"\n✓ Done! Visualizations saved to: {output_dir}")
    print(f"\nOutput files:")
    print(f"  - frame_XXXXX_original.png           : Original frame")
    print(f"  - frame_XXXXX_clusters_k{args.n_clusters}.png : K-means clustering (K={args.n_clusters})")
    print(f"  - frame_XXXXX_overlay.png            : Clustering overlay on original")
    print(f"  - frame_XXXXX_grid.png               : 3-panel comparison grid")
    
    print(f"\n💡 Interpretation tips:")
    print(f"  - Same color = same semantic cluster (similar features)")
    print(f"  - Each cluster should ideally correspond to one object/region")
    print(f"  - Clean boundaries between colors = good segmentation")
    print(f"  - Try different --n-clusters values (5-15) to see what works best")


if __name__ == "__main__":
    main()

