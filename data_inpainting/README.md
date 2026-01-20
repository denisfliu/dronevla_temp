# Parquet Inpainting Pipeline - Human Removal

This module provides tools for loading parquet files from DroneVLA datasets, automatically detecting and removing humans from video frames, and outputting new parquet files with clean frames.

## Overview

This pipeline uses state-of-the-art computer vision models to automatically remove humans (bodies, arms, hands, feet) from both wrist camera and third-person camera videos:

- **YOLOv8**: Automatic human detection
- **SAM (Segment Anything)**: Precise segmentation
- **STTN**: Spatio-temporal video inpainting
- **OSTrack**: Object tracking across frames

## Quick Start

### 1. Setup

First, follow the [SETUP.md](./SETUP.md) guide to install dependencies and download models.

### 2. Run the Pipeline

```bash
cd /home/dfliu/code/DroneVLA2.0/data_inpainting
python load_parquets.py
```

This will process all test datasets and output cleaned versions.

### 3. Review Results

Check the output in `inpainted_datasets/` and compare with original data.

## Files

- **`inpainting_model.py`**: Model implementations
  - `HumanRemovalInpainter`: Automatic human detection and removal
  - `ManualInpainter`: Custom bash script-based processing
  - `InpaintingModel`: Base class for custom implementations

- **`load_parquets.py`**: Main processing pipeline
  - Loads parquet files
  - Extracts video frames
  - Applies inpainting
  - Saves processed parquets

- **`example_usage.py`**: Usage examples with different configurations

- **`SETUP.md`**: Installation and setup guide

- **`METHODOLOGIES.md`**: Detailed discussion of approaches and best practices

## Usage Examples

### Example 1: Automatic Human Removal (Recommended)

```python
from pathlib import Path
from inpainting_model import HumanRemovalInpainter
from load_parquets import process_multiple_datasets

# Initialize the inpainter
inpainter = HumanRemovalInpainter(
    inpaint_anything_path="../Inpaint-Anything",
    detection_method="yolo",
    confidence_threshold=0.3
)

# Define datasets to process
base_folders = [
    "/home/dfliu/code/DroneVLA2.0/dronevla_inpaint_test_3",
    "/home/dfliu/code/DroneVLA2.0/dronevla_inpaint_test_4"
]

# Process all datasets
process_multiple_datasets(
    base_folders=base_folders,
    output_base="/home/dfliu/code/DroneVLA2.0/inpainted_datasets",
    inpainting_model=inpainter
)
```

### Example 2: Fast Processing with Smaller Models

```python
inpainter = HumanRemovalInpainter(
    inpaint_anything_path="../Inpaint-Anything",
    sam_model_type="vit_b",  # Smaller, faster
    yolo_model="yolov8n.pt"  # Nano model
)
```

### Example 3: Custom Bash Scripts

```python
from inpainting_model import ManualInpainter

inpainter = ManualInpainter(
    wrist_script="./scripts/process_wrist.sh",
    third_script="./scripts/process_third.sh"
)
```

See [example_usage.py](./example_usage.py) for more examples.

## Dataset Structure

The script expects datasets with the following structure:
```
dronevla_inpaint_test_X/
├── meta/
│   ├── info.json
│   └── episodes.jsonl
└── data/
    └── chunk-000/
        ├── episode_000000.parquet
        └── episode_000001.parquet
```

Each parquet file contains:
- `wrist_image`: Wrist camera frames (compressed byte arrays)
- `3pov_1`: Third-person camera frames (compressed byte arrays)
- Other metadata: `state`, `actions`, `timestamp`, etc.

## Output

The processed datasets will have the same structure as the input, with:
- All metadata copied unchanged
- Parquet files with inpainted `wrist_image` and `3pov_1` columns
- All other columns preserved

## Customization

### Custom Inpainting Model

Subclass `InpaintingModel` and implement:
- `fix_wrist(frames)`: Process wrist camera frames
- `fix_third(frames)`: Process third-person camera frames

Both methods receive and return lists of PIL Image objects.

### Processing Options

- `process_wrist`: Enable/disable wrist camera inpainting
- `process_third`: Enable/disable third-person camera inpainting
- `output_suffix`: Customize output folder naming

## Dependencies

- pandas
- numpy
- pillow
- opencv-python (cv2)
- tqdm

