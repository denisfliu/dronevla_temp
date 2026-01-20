"""
Load parquet files from dronevla_inpaint_test folders, perform inpainting on videos,
and output new parquet files with inpainted frames.
"""
import os
import json
import shutil
from pathlib import Path
from typing import List, Optional
import pandas as pd
import numpy as np
from PIL import Image
import cv2
from tqdm import tqdm

from inpainting_model import InpaintingModel


def load_parquet_data(file_path: str) -> pd.DataFrame:
    """Load a parquet file and return as DataFrame."""
    return pd.read_parquet(file_path)


def decode_image_column(images_column: pd.Series) -> List[Image.Image]:
    """
    Decode compressed image byte arrays using OpenCV, return as PIL Images.
    
    Args:
        images_column: Pandas Series containing image data as dictionaries with 'bytes' key
        
    Returns:
        List of PIL Image objects
    """
    frames = []
    for entry in images_column:
        img_bytes = entry['bytes']
        if isinstance(img_bytes, bytes):
            np_arr = np.frombuffer(img_bytes, np.uint8)
            img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)  # BGR image
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)  # Convert to RGB
            frame = Image.fromarray(img_rgb)
            frames.append(frame)
        else:
            raise ValueError("Image data is not in byte format.")
    return frames


def encode_image_column(frames: List[Image.Image]) -> List[dict]:
    """
    Encode PIL Images back to compressed byte arrays.
    
    Args:
        frames: List of PIL Image objects
        
    Returns:
        List of dictionaries with 'bytes' key containing encoded image data
    """
    encoded_data = []
    for frame in frames:
        # Convert PIL Image to numpy array
        img_rgb = np.array(frame)
        # Convert RGB to BGR for OpenCV
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        # Encode as PNG
        success, encoded_img = cv2.imencode('.png', img_bgr)
        if not success:
            raise ValueError("Failed to encode image")
        # Store as bytes in dictionary format
        encoded_data.append({'bytes': encoded_img.tobytes()})
    return encoded_data


def process_parquet_file(
    input_path: str,
    output_path: str,
    inpainting_model: InpaintingModel,
    process_wrist: bool = True,
    process_third: bool = True
) -> None:
    """
    Process a single parquet file with inpainting.
    
    Args:
        input_path: Path to input parquet file
        output_path: Path to output parquet file
        inpainting_model: InpaintingModel instance
        process_wrist: Whether to process wrist camera images
        process_third: Whether to process third-person camera images
    """
    # Load parquet data
    df = load_parquet_data(input_path)
    
    # Process wrist camera images if they exist and processing is enabled
    if process_wrist and 'wrist_image' in df.columns:
        print(f"  Processing wrist_image column...")
        wrist_frames = decode_image_column(df['wrist_image'])
        inpainted_wrist = inpainting_model.fix_wrist(wrist_frames)
        df['wrist_image'] = encode_image_column(inpainted_wrist)
    
    # Process third-person camera images if they exist and processing is enabled
    if process_third and '3pov_1' in df.columns:
        print(f"  Processing 3pov_1 column...")
        third_frames = decode_image_column(df['3pov_1'])
        inpainted_third = inpainting_model.fix_third(third_frames)
        df['3pov_1'] = encode_image_column(inpainted_third)
    
    # Save the modified parquet file
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_parquet(output_path)


def process_dataset_folder(
    input_folder: str,
    output_folder: str,
    inpainting_model: InpaintingModel,
    process_wrist: bool = True,
    process_third: bool = True
) -> None:
    """
    Process an entire dataset folder with inpainting.
    
    Args:
        input_folder: Path to input dataset folder (e.g., dronevla_inpaint_test_3)
        output_folder: Path to output dataset folder
        inpainting_model: InpaintingModel instance
        process_wrist: Whether to process wrist camera images
        process_third: Whether to process third-person camera images
    """
    input_path = Path(input_folder)
    output_path = Path(output_folder)
    
    print(f"\nProcessing dataset: {input_folder}")
    print(f"Output folder: {output_folder}")
    
    # Create output folder structure
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Copy metadata files
    meta_src = input_path / "meta"
    meta_dst = output_path / "meta"
    if meta_src.exists():
        print("  Copying metadata...")
        shutil.copytree(meta_src, meta_dst, dirs_exist_ok=True)
    
    # Process all parquet files
    data_dir = input_path / "data"
    if not data_dir.exists():
        print(f"  Warning: No data directory found in {input_folder}")
        return
    
    # Find all parquet files
    parquet_files = list(data_dir.rglob("*.parquet"))
    print(f"  Found {len(parquet_files)} parquet files")
    
    # Process each parquet file
    for parquet_file in tqdm(parquet_files, desc="Processing episodes"):
        # Get relative path from data directory
        rel_path = parquet_file.relative_to(data_dir)
        output_parquet = output_path / "data" / rel_path
        
        print(f"  Processing: {parquet_file.name}")
        process_parquet_file(
            str(parquet_file),
            str(output_parquet),
            inpainting_model,
            process_wrist=process_wrist,
            process_third=process_third
        )
    
    print(f"  ✓ Completed processing {input_folder}")


def process_multiple_datasets(
    base_folders: List[str],
    output_base: str,
    inpainting_model: InpaintingModel,
    process_wrist: bool = True,
    process_third: bool = True,
    output_suffix: str = "_inpainted"
) -> None:
    """
    Process multiple dataset folders with inpainting.
    
    Args:
        base_folders: List of dataset folder paths (e.g., ['dronevla_inpaint_test_3', 'dronevla_inpaint_test_4'])
        output_base: Base directory for output folders
        inpainting_model: InpaintingModel instance
        process_wrist: Whether to process wrist camera images
        process_third: Whether to process third-person camera images
        output_suffix: Suffix to add to output folder names
    """
    print("=" * 80)
    print("Starting inpainting processing pipeline")
    print("=" * 80)
    
    for folder in base_folders:
        folder_path = Path(folder)
        folder_name = folder_path.name
        output_folder = Path(output_base) / f"{folder_name}{output_suffix}"
        
        process_dataset_folder(
            str(folder_path),
            str(output_folder),
            inpainting_model,
            process_wrist=process_wrist,
            process_third=process_third
        )
    
    print("\n" + "=" * 80)
    print("✓ All datasets processed successfully!")
    print("=" * 80)


def main():
    """
    Main function demonstrating usage.
    """
    # Example usage with automatic human removal
    from inpainting_model import HumanRemovalInpainter
    
    # Initialize human removal inpainting model
    print("Initializing HumanRemovalInpainter...")
    inpainting_model = HumanRemovalInpainter(
        inpaint_anything_path="../Inpaint-Anything",
        sam_model_type="vit_h",  # Use "vit_b" for faster processing
        detection_method="yolo",
        yolo_model="yolov8n.pt",
        confidence_threshold=0.3,
        dilate_kernel_size=15,
        fps=10
    )
    
    # Define dataset folders to process
    workspace_dir = Path(__file__).parent.parent  # DroneVLA2.0 directory
    base_folders = [
        str(workspace_dir / "dronevla_inpaint_test_3"),
        str(workspace_dir / "dronevla_inpaint_test_4")
    ]
    
    # Define output base directory
    output_base = str(workspace_dir / "inpainted_datasets")
    
    # Process all datasets
    print("\nStarting human removal inpainting pipeline...")
    print(f"Input folders: {base_folders}")
    print(f"Output folder: {output_base}")
    print("\nThis may take a while depending on your hardware...")
    
    process_multiple_datasets(
        base_folders=base_folders,
        output_base=output_base,
        inpainting_model=inpainting_model,
        process_wrist=True,
        process_third=True,
        output_suffix="_inpainted"
    )


if __name__ == "__main__":
    main()

