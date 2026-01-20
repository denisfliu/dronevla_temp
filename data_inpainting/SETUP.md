# Setup Guide for Human Removal Inpainting

This guide walks you through setting up the human removal inpainting pipeline for DroneVLA datasets.

## Prerequisites

- Python >= 3.8
- CUDA-capable GPU (recommended, but CPU mode available)
- ~15GB disk space for models
- ~8GB GPU memory (or ~16GB RAM for CPU mode)

## Step 1: Install Python Dependencies

```bash
cd /home/dfliu/code/DroneVLA2.0/data_inpainting

# Install core dependencies
pip install torch torchvision torchaudio
pip install pandas numpy pillow opencv-python tqdm

# Install YOLO for human detection
pip install ultralytics

# If you have GPU, verify CUDA is available
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Step 2: Setup Inpaint-Anything Repository

```bash
cd /home/dfliu/code/Inpaint-Anything

# Install Segment Anything
pip install -e segment_anything

# Install LaMa requirements
pip install -r lama/requirements.txt

# Install additional dependencies for video processing
pip install jpeg4py lmdb
```

### Troubleshooting Windows

If on Windows, use:
```bash
pip install -r lama_requirements_windows.txt
```

## Step 3: Download Pretrained Models

You have two options:

### Option A: Download All Models (Recommended)

Go to [Google Drive](https://drive.google.com/drive/folders/1ST0aRbDRZGli0r7OVVOQvXwtadMCuWXg?usp=sharing) and download:

1. **pretrained_models** folder → Place in `Inpaint-Anything/pretrained_models/`
   - Contains: SAM, LaMa, STTN checkpoints
   - Size: ~4GB

2. **pretrain** folder → Place in `Inpaint-Anything/pytracking/pretrain/`
   - Contains: OSTrack tracker checkpoint
   - Size: ~400MB

### Option B: Download Individual Models

```bash
cd /home/dfliu/code/Inpaint-Anything
mkdir -p pretrained_models
cd pretrained_models

# 1. Download SAM checkpoint (2.4GB)
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth

# 2. Download LaMa checkpoint (~200MB)
# Visit: https://disk.yandex.ru/d/ouP6l8VJ0HpMZg
# Download big-lama.zip and extract to ./big-lama/

# 3. Download STTN checkpoint (~400MB)
# Visit: https://drive.google.com/file/d/1ZAMV8547wmZylKRt5qR_tC5VlosXD4Wv/view
# Download sttn.pth

# 4. Download OSTrack checkpoint
cd ../
mkdir -p pytracking/pretrain
cd pytracking/pretrain
# Visit: https://drive.google.com/drive/folders/1XJ70dYB6muatZ1LPQGEhyvouX-sU_wnu
# Download vitb_384_mae_ce_32x4_ep300.pth
```

Your directory structure should look like:
```
Inpaint-Anything/
├── pretrained_models/
│   ├── sam_vit_h_4b8939.pth
│   ├── big-lama/
│   │   ├── models/
│   │   └── config.yaml
│   └── sttn.pth
└── pytracking/
    └── pretrain/
        └── vitb_384_mae_ce_32x4_ep300.pth
```

## Step 4: Verify Installation

Test that everything is set up correctly:

```bash
cd /home/dfliu/code/DroneVLA2.0/data_inpainting

python -c "
from inpainting_model import HumanRemovalInpainter
import sys

try:
    inpainter = HumanRemovalInpainter(
        inpaint_anything_path='../Inpaint-Anything'
    )
    print('✓ HumanRemovalInpainter initialized successfully')
except Exception as e:
    print(f'✗ Error: {e}')
    sys.exit(1)
"
```

## Step 5: Test on Sample Data

Create a test script:

```bash
cd /home/dfliu/code/DroneVLA2.0/data_inpainting

cat > test_inpainting.py << 'EOF'
from pathlib import Path
from inpainting_model import HumanRemovalInpainter
from load_parquets import process_dataset_folder

# Initialize inpainter
inpainter = HumanRemovalInpainter(
    inpaint_anything_path="../Inpaint-Anything",
    detection_method="yolo",
    confidence_threshold=0.3
)

# Test on one dataset
workspace_dir = Path(__file__).parent.parent
test_folder = workspace_dir / "dronevla_inpaint_test_3"
output_folder = workspace_dir / "test_output"

print("Testing on first episode only...")
process_dataset_folder(
    str(test_folder),
    str(output_folder),
    inpainter,
    process_wrist=True,
    process_third=True
)

print("\n✓ Test complete! Check output in:", output_folder)
EOF

python test_inpainting.py
```

## Step 6: Run Full Pipeline

Once testing is successful:

```bash
cd /home/dfliu/code/DroneVLA2.0/data_inpainting
python load_parquets.py
```

## Common Issues & Solutions

### Issue 1: CUDA Out of Memory

**Solution:**
```python
# Use smaller models
inpainter = HumanRemovalInpainter(
    sam_model_type="vit_b",  # or "vit_t" for MobileSAM
    yolo_model="yolov8n.pt"
)
```

### Issue 2: No module named 'segment_anything'

**Solution:**
```bash
cd /home/dfliu/code/Inpaint-Anything
pip install -e segment_anything
```

### Issue 3: Can't find pretrained models

**Solution:**
Check paths in the error message and verify files exist:
```bash
ls -lh /home/dfliu/code/Inpaint-Anything/pretrained_models/
```

### Issue 4: YOLOv8 download issues

**Solution:**
Manually download the model:
```python
from ultralytics import YOLO
model = YOLO('yolov8n.pt')  # This will download it
```

### Issue 5: Slow processing

**Solutions:**
- Ensure CUDA is enabled: `torch.cuda.is_available()` should return `True`
- Process fewer frames at once
- Use smaller models
- Process multiple episodes in parallel (separate processes)

## Performance Benchmarks

Expected processing times (on RTX 3090):
- Detection: ~0.01s per frame
- Segmentation (SAM): ~0.1s per frame  
- Inpainting (STTN): ~0.5s per frame for 30-frame batches
- **Total: ~5-10 minutes per episode (~200 frames)**

On CPU (16-core):
- **Total: ~30-60 minutes per episode**

## Next Steps

1. Review [METHODOLOGIES.md](./METHODOLOGIES.md) for different approaches
2. Run `example_usage.py` to see how to customize the pipeline
3. Check [README.md](./README.md) for API documentation
4. Start with small test dataset before processing all data

## Useful Commands

```bash
# Check GPU memory usage
nvidia-smi

# Monitor processing
watch -n 1 nvidia-smi

# Check model sizes
du -sh /home/dfliu/code/Inpaint-Anything/pretrained_models/*

# View processing logs
tail -f processing.log
```

## Getting Help

If you encounter issues:

1. Check the [Inpaint-Anything Issues](https://github.com/geekyutao/Inpaint-Anything/issues)
2. Review YOLO documentation: https://docs.ultralytics.com/
3. Check SAM documentation: https://github.com/facebookresearch/segment-anything

## Optional: Use MobileSAM for Faster Processing

MobileSAM is 5x faster than SAM-ViT-H:

```bash
cd /home/dfliu/code/Inpaint-Anything/weights
wget https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt

# Use in code:
inpainter = HumanRemovalInpainter(
    sam_model_type="vit_t",
    sam_ckpt="../Inpaint-Anything/weights/mobile_sam.pt"
)
```

