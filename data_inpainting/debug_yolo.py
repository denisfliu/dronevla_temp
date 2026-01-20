#!/usr/bin/env python3
"""
Debug script to visualize ALL YOLO detections across entire video.

Usage:
    # From parquet file (most common):
    python debug_yolo.py --parquet dronevla_inpaint_test_4/data/episode_0.parquet --camera wrist
    
    # Process every 5th frame (faster):
    python debug_yolo.py --parquet dronevla_inpaint_test_4/data/episode_0.parquet --camera wrist --stride 5
    
    # Change confidence threshold:
    python debug_yolo.py --parquet dronevla_inpaint_test_4/data/episode_0.parquet --confidence 0.5
    
    # From video file:
    python debug_yolo.py --input video.mp4
    
    # From directory:
    python debug_yolo.py --input frames_directory/
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from ultralytics import YOLO
import pandas as pd


def load_all_frames_from_parquet(parquet_path: Path, camera: str = "wrist"):
    """
    Load all frames from a parquet file.
    
    Args:
        parquet_path: Path to parquet file
        camera: Camera name ("wrist" for wrist_image, "third" for 3pov_1)
    
    Returns:
        List of frames as RGB numpy arrays
    """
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
        raise ValueError(f"Column '{column_name}' not found in parquet file")
    
    print(f"Loading {len(df)} frames from {column_name}...")
    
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


def load_all_frames_from_video(video_path: Path):
    """Load all frames from a video file."""
    cap = cv2.VideoCapture(str(video_path))
    
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Loading {frame_count} frames from video...")
    
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Convert BGR to RGB
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    cap.release()
    
    if not frames:
        raise ValueError(f"Could not read any frames from {video_path}")
    
    return frames


def load_all_frames_from_directory(directory: Path):
    """Load all frames from a directory of images."""
    # Find all image files
    image_files = []
    for ext in ['*.png', '*.jpg', '*.jpeg']:
        image_files.extend(sorted(directory.glob(ext)))
    
    if not image_files:
        raise ValueError(f"No image files found in {directory}")
    
    print(f"Loading {len(image_files)} frames from directory...")
    
    frames = []
    for img_path in sorted(image_files):
        img = Image.open(img_path).convert('RGB')
        frames.append(np.array(img))
    
    return frames


def detect_all_yolo(frame: np.ndarray, yolo_model: YOLO, confidence: float = 0.25):
    """
    Run YOLO detection and return ALL detections above confidence threshold.
    
    Returns:
        List of detections, each containing:
        - bbox: (x1, y1, x2, y2)
        - confidence: detection confidence
        - class: class ID
        - class_name: class name
    """
    results = yolo_model(frame, verbose=False)
    detections = []
    
    for result in results:
        if result.boxes is not None:
            for box in result.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                class_name = yolo_model.names[cls]
                
                # Include ALL detections above confidence threshold
                if conf >= confidence:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    detections.append({
                        'bbox': (int(x1), int(y1), int(x2), int(y2)),
                        'confidence': conf,
                        'class': cls,
                        'class_name': class_name
                    })
    
    return detections


def visualize_detections(frame: np.ndarray, detections: list, output_path: Path = None, verbose: bool = False):
    """
    Draw all detections on the frame with bounding boxes and labels.
    
    Args:
        frame: RGB image as numpy array
        detections: List of detection dictionaries
        output_path: Optional path to save the visualization
        verbose: If True, print detailed detection info
    """
    vis = frame.copy()
    
    # Define colors for common classes
    colors = {
        0: (0, 255, 0),       # person - green
        16: (255, 0, 255),    # dog - magenta  
        17: (255, 0, 255),    # cat - magenta
        39: (255, 165, 0),    # bottle - orange
        64: (0, 255, 255),    # mouse - cyan
        73: (128, 0, 128),    # laptop - purple
        'default': (255, 0, 0)  # others - red
    }
    
    # Sort detections by confidence
    detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
    
    h, w = frame.shape[:2]
    
    for idx, det in enumerate(detections):
        x1, y1, x2, y2 = det['bbox']
        conf = det['confidence']
        cls = det['class']
        class_name = det['class_name']
        
        # Get color
        color = colors.get(cls, colors['default'])
        
        # Draw bounding box
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        
        # Create label
        label = f"{class_name} {conf:.2f}"
        
        # Get label dimensions
        (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        
        # Determine label position with boundary checking
        # Try to place above box first
        label_bg_y1 = y1 - label_h - 8
        label_bg_y2 = y1
        label_text_y = y1 - 4
        
        # If label goes above top boundary, place it below the box
        if label_bg_y1 < 0:
            label_bg_y1 = y2
            label_bg_y2 = y2 + label_h + 8
            label_text_y = y2 + label_h + 4
        
        # If label still goes below bottom boundary, place it inside the box at top
        if label_bg_y2 > h:
            label_bg_y1 = y1
            label_bg_y2 = y1 + label_h + 8
            label_text_y = y1 + label_h + 4
        
        # Handle left boundary
        label_bg_x1 = max(0, x1)
        label_bg_x2 = label_bg_x1 + label_w
        label_text_x = label_bg_x1
        
        # If label goes past right boundary, align to right edge
        if label_bg_x2 > w:
            label_bg_x2 = min(w, x2)
            label_bg_x1 = label_bg_x2 - label_w
            label_text_x = label_bg_x1
            # If still doesn't fit, align to left of bbox
            if label_bg_x1 < 0:
                label_bg_x1 = 0
                label_text_x = 0
        
        # Draw label background
        cv2.rectangle(vis, (label_bg_x1, label_bg_y1), (label_bg_x2, label_bg_y2), color, -1)
        
        # Draw label text
        cv2.putText(vis, label, (label_text_x, label_text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Print detection info if verbose
        if verbose:
            bbox_w = x2 - x1
            bbox_h = y2 - y1
            bbox_area = bbox_w * bbox_h
            print(f"Detection {idx+1}:")
            print(f"  Class: {class_name} (ID: {cls})")
            print(f"  Confidence: {conf:.3f}")
            print(f"  BBox: ({x1}, {y1}) -> ({x2}, {y2})")
            print(f"  Size: {bbox_w}x{bbox_h} (area: {bbox_area:,} pixels)")
            print()
    
    # Add summary text to image
    summary_text = f"Detections: {len(detections)}"
    cv2.putText(vis, summary_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    
    # Save if output path provided
    if output_path:
        # Convert RGB to BGR for cv2.imwrite
        vis_bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_path), vis_bgr)
    
    return vis


def main():
    parser = argparse.ArgumentParser(description='Debug YOLO detections across entire video')
    parser.add_argument('--parquet', type=str, default=None, help='Input parquet file')
    parser.add_argument('--camera', type=str, default='wrist', help='Camera name for parquet (wrist or third)')
    parser.add_argument('--input', type=str, default=None, help='Input video file or directory (alternative to --parquet)')
    parser.add_argument('--yolo', type=str, default='yolov8x.pt', help='YOLO model (default: yolov8x.pt)')
    parser.add_argument('--confidence', type=float, default=0.25, help='Confidence threshold (default: 0.25)')
    parser.add_argument('--stride', type=int, default=1, help='Process every Nth frame (default: 1 = all frames)')
    parser.add_argument('--output-dir', type=str, default=None, help='Output directory for visualizations')
    
    args = parser.parse_args()
    
    # Validate input arguments
    if not args.parquet and not args.input:
        print("Error: Must provide either --parquet or --input")
        return 1
    
    if args.parquet and args.input:
        print("Error: Cannot use both --parquet and --input. Choose one.")
        return 1
    
    # Load all frames
    try:
        if args.parquet:
            parquet_path = Path(args.parquet)
            if not parquet_path.exists():
                print(f"Error: Parquet file does not exist: {parquet_path}")
                return 1
            
            print(f"Loading frames from parquet: {parquet_path}")
            print(f"Camera: {args.camera}")
            frames = load_all_frames_from_parquet(parquet_path, args.camera)
            source_prefix = args.camera
            
        else:  # args.input
            input_path = Path(args.input)
            if not input_path.exists():
                print(f"Error: Input path does not exist: {input_path}")
                return 1
            
            if input_path.is_file():
                # Assume it's a video file
                frames = load_all_frames_from_video(input_path)
                source_prefix = input_path.stem
            else:
                # Assume it's a directory
                frames = load_all_frames_from_directory(input_path)
                source_prefix = input_path.name
            
    except Exception as e:
        print(f"Error loading frames: {e}")
        return 1
    
    print(f"Loaded {len(frames)} frames")
    print(f"Frame shape: {frames[0].shape} (H={frames[0].shape[0]}, W={frames[0].shape[1]})")
    
    # Determine output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path("./logs/debug_output") / source_prefix
    
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    # Load YOLO model
    print(f"Loading YOLO model: {args.yolo}...")
    yolo = YOLO(args.yolo)
    
    # Process frames
    frames_to_process = range(0, len(frames), args.stride)
    print(f"Processing {len(frames_to_process)} frames (stride={args.stride})...")
    print(f"Confidence threshold: {args.confidence}")
    print()
    
    total_detections = 0
    frames_to_process_list = list(frames_to_process)
    for i, frame_idx in enumerate(frames_to_process_list):
        frame = frames[frame_idx]
        
        # Run detection
        detections = detect_all_yolo(frame, yolo, args.confidence)
        total_detections += len(detections)
        
        # Save visualization
        output_path = output_dir / f"frame_{frame_idx:05d}_yolo.png"
        visualize_detections(frame, detections, output_path)
        
        # Print progress
        if (i + 1) % 10 == 0 or i == len(frames_to_process_list) - 1:
            print(f"Processed {i + 1}/{len(frames_to_process_list)} frames (frame {frame_idx}/{len(frames)-1})...")
    
    print()
    print(f"{'='*60}")
    print(f"Processing complete!")
    print(f"{'='*60}")
    print(f"Total frames processed: {len(frames_to_process_list)}")
    print(f"Total detections: {total_detections}")
    print(f"Average detections per frame: {total_detections / len(frames_to_process_list):.2f}")
    print(f"Visualizations saved to: {output_dir}")
    print(f"{'='*60}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

