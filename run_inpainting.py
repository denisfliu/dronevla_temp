#!/usr/bin/env python3
"""
Run inpainting pipeline on DroneVLA datasets.

This script processes specified datasets to remove humans from wrist and third-person
camera videos using the HumanRemovalInpainter.

Usage:
    python run_inpainting.py
"""

import sys
from pathlib import Path

# Add data_inpainting to path
sys.path.insert(0, str(Path(__file__).parent / "data_inpainting"))

from data_inpainting.inpainting_model import HumanRemovalInpainter, E2FGVIInpainter
from data_inpainting.load_parquets import process_dataset_folder


# ============================================================================
# CONFIGURATION - Edit this section to specify what to process
# ============================================================================

# List of datasets to process (folder names in workspace)
DATASETS_TO_PROCESS = [
    # "dronevla_inpaint_test_4",
    # "dronevla_inpaint_test_3",  # Uncomment to process test_3 as well
    "dronevla_inpaint_test_0",  # Uncomment to process test_3 as well
    # Add more datasets here as needed
]

# Output folder suffix (e.g., "test_4" -> "test_4_clean")
OUTPUT_SUFFIX = "_clean"

# ============================================================================
# INPAINTING METHOD SELECTION
# ============================================================================
# Choose which inpainting method to use: "inpaint_anything" or "e2fgvi"
INPAINTING_METHOD = "e2fgvi"  # Options: "inpaint_anything", "e2fgvi"

# ============================================================================
# INPAINT-ANYTHING CONFIGURATION (only used if INPAINTING_METHOD = "inpaint_anything")
# ============================================================================
INPAINT_ANYTHING_CONFIG = {
    "sam_model_type": "vit_h",          # Model quality: "vit_h" (best), "vit_b" (faster), "vit_t" (fastest)
    "yolo_model": "yolov8n.pt",         # Detection: "yolov8n.pt" (fast), "yolov8m.pt" (better accuracy)
    "confidence_threshold": 0.3,        # Lower = more detections (0.2-0.5)
    "dilate_kernel_size": 15,           # Larger = more aggressive removal (10-30)
    "fps": 10,                          # Match your video FPS
    "detection_method": "yolo",         # Detection method: "yolo" or "manual"
}

# Path to Inpaint-Anything repository
INPAINT_ANYTHING_PATH = "../Inpaint-Anything"

# ============================================================================
# E2FGVI CONFIGURATION (only used if INPAINTING_METHOD = "e2fgvi")
# ============================================================================
E2FGVI_CONFIG = {
    "model_type": "e2fgvi_hq",          # Model type: "e2fgvi" or "e2fgvi_hq" (HQ supports arbitrary resolution)
    "yolo_model": "yolov8x.pt",         # Detection: yolov8n/s/m/l/x (n=fastest, x=most accurate)
    "confidence_threshold": 0.25,       # Lower = more detections (catches partial views like legs)
    "mask_dilate_iterations": 2,        # Mask dilation iterations (0-12, 2-4 recommended with SAM, 0 = no dilation)
    "fps": 10,                          # Match your video FPS
    "neighbor_stride": 5,               # Neighbor stride for temporal consistency
    "step": 10,                         # Reference frame step
    "use_sam_for_masks": True,          # Use SAM for precise segmentation (recommended!)
    "sam_model_type": "vit_h",          # SAM model: "vit_h" (best), "vit_l", "vit_b" (fastest)
    "bbox_expand_pixels": 30,           # Pixels to expand bbox uniformly (helps catch shoes/edges)
    "chunk_size": 100,                  # Process videos in chunks to avoid OOM (frames per chunk)
    "debug_masks": True,                # Save debug visualizations of masks
    "debug_output_dir": "./logs" # Directory to save debug visualizations
}

# Path to E2FGVI repository
E2FGVI_PATH = "../E2FGVI"

# ============================================================================
# CAMERA PROCESSING OPTIONS
# ============================================================================
# Camera processing options
PROCESS_WRIST = True                    # Set False to skip wrist camera
PROCESS_THIRD = True                    # Set False to skip third-person camera

# ============================================================================


def main():
    print("=" * 80)
    print("DroneVLA Inpainting Pipeline")
    print("=" * 80)
    
    # Setup paths
    workspace_dir = Path(__file__).parent
    
    # Validate datasets exist
    print("\n📋 Validating datasets...")
    valid_datasets = []
    for dataset_name in DATASETS_TO_PROCESS:
        dataset_path = workspace_dir / dataset_name
        if dataset_path.exists():
            print(f"  ✓ Found: {dataset_name}")
            valid_datasets.append((dataset_name, dataset_path))
        else:
            print(f"  ⚠️  Not found: {dataset_name} (skipping)")
    
    if not valid_datasets:
        print("\n❌ Error: No valid datasets found!")
        print(f"\nSearched for: {DATASETS_TO_PROCESS}")
        print(f"In directory: {workspace_dir}")
        sys.exit(1)
    
    print(f"\n✓ Will process {len(valid_datasets)} dataset(s)")
    
    # Show configuration
    print("\n⚙️  Configuration:")
    print(f"  Inpainting Method: {INPAINTING_METHOD}")
    
    if INPAINTING_METHOD == "inpaint_anything":
        print(f"  SAM Model: {INPAINT_ANYTHING_CONFIG['sam_model_type']}")
        print(f"  YOLO Model: {INPAINT_ANYTHING_CONFIG['yolo_model']}")
        print(f"  Confidence Threshold: {INPAINT_ANYTHING_CONFIG['confidence_threshold']}")
        print(f"  Dilation Kernel: {INPAINT_ANYTHING_CONFIG['dilate_kernel_size']}")
    elif INPAINTING_METHOD == "e2fgvi":
        print(f"  Model Type: {E2FGVI_CONFIG['model_type']}")
        print(f"  YOLO Model: {E2FGVI_CONFIG['yolo_model']}")
        print(f"  Confidence Threshold: {E2FGVI_CONFIG['confidence_threshold']}")
        print(f"  Use SAM for masks: {E2FGVI_CONFIG['use_sam_for_masks']}")
        print(f"  Mask Dilation Iterations: {E2FGVI_CONFIG['mask_dilate_iterations']}")
    
    print(f"  Process Wrist Camera: {PROCESS_WRIST}")
    print(f"  Process Third-Person Camera: {PROCESS_THIRD}")
    
    # Initialize the inpainter based on selected method
    print(f"\n🔧 Initializing {INPAINTING_METHOD} inpainter...")
    try:
        if INPAINTING_METHOD == "inpaint_anything":
            inpainter = HumanRemovalInpainter(
                inpaint_anything_path=str(workspace_dir / INPAINT_ANYTHING_PATH),
                **INPAINT_ANYTHING_CONFIG
            )
        elif INPAINTING_METHOD == "e2fgvi":
            inpainter = E2FGVIInpainter(
                e2fgvi_path=str(workspace_dir / E2FGVI_PATH),
                **E2FGVI_CONFIG
            )
        else:
            print(f"\n❌ Error: Unknown inpainting method '{INPAINTING_METHOD}'")
            print("Valid options: 'inpaint_anything', 'e2fgvi'")
            sys.exit(1)
        
        print("✓ Inpainter initialized successfully")
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("\nTroubleshooting:")
        if INPAINTING_METHOD == "inpaint_anything":
            print(f"1. Check that Inpaint-Anything repo exists at {INPAINT_ANYTHING_PATH}")
            print("2. Ensure all models are downloaded (see data_inpainting/SETUP.md)")
        elif INPAINTING_METHOD == "e2fgvi":
            print(f"1. Check that E2FGVI repo exists at {E2FGVI_PATH}")
            print("2. Ensure E2FGVI-HQ-CVPR22.pth is in release_model/ directory")
            print("3. Download from: https://drive.google.com/file/d/10wGdKSUOie0XmCr8SQ2A2FeDe-mfn5w3/view")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error initializing inpainter: {e}")
        print("\nTroubleshooting:")
        print("1. Install dependencies: pip install ultralytics torch opencv-python pandas tqdm")
        print("2. Check CUDA availability if using GPU")
        print("3. Review data_inpainting/SETUP.md for setup instructions")
        sys.exit(1)
    
    # Process each dataset
    print("\n🚀 Starting processing...")
    print("This may take 5-30 minutes per dataset depending on your hardware.")
    print("Progress will be shown below:\n")
    
    successful = []
    failed = []
    
    for i, (dataset_name, dataset_path) in enumerate(valid_datasets, 1):
        print("\n" + "=" * 80)
        print(f"Processing [{i}/{len(valid_datasets)}]: {dataset_name}")
        print("=" * 80)
        
        output_folder = workspace_dir / f"{dataset_name}{OUTPUT_SUFFIX}"
        print(f"📂 Input:  {dataset_path}")
        print(f"📂 Output: {output_folder}\n")
        
        try:
            process_dataset_folder(
                input_folder=str(dataset_path),
                output_folder=str(output_folder),
                inpainting_model=inpainter,
                process_wrist=PROCESS_WRIST,
                process_third=PROCESS_THIRD
            )
            print(f"\n✓ Successfully processed: {dataset_name}")
            successful.append(dataset_name)
            
        except KeyboardInterrupt:
            print("\n\n⚠️  Processing interrupted by user")
            print("Partial results may be saved in output folder.")
            sys.exit(130)
            
        except Exception as e:
            print(f"\n❌ Error processing {dataset_name}: {e}")
            failed.append((dataset_name, str(e)))
            print("Continuing to next dataset...\n")
    
    # Final summary
    print("\n" + "=" * 80)
    print("PROCESSING COMPLETE")
    print("=" * 80)
    
    if successful:
        print(f"\n✅ Successfully processed ({len(successful)}):")
        for name in successful:
            output_path = workspace_dir / f"{name}{OUTPUT_SUFFIX}"
            print(f"  ✓ {name}")
            print(f"    → {output_path}")
    
    if failed:
        print(f"\n❌ Failed to process ({len(failed)}):")
        for name, error in failed:
            print(f"  ✗ {name}")
            print(f"    Error: {error}")
    
    print("\n📝 Next steps:")
    print("1. Review the inpainted videos to verify quality")
    print("2. Compare with original datasets")
    print("3. Adjust parameters in this script if needed")
    print("4. See data_inpainting/README.md for more information")
    
    if failed:
        print("\n⚠️  Some datasets failed - see errors above")
        sys.exit(1)
    else:
        print("\n🎉 All datasets processed successfully!")


if __name__ == "__main__":
    main()

