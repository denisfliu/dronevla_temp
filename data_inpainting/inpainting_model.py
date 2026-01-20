"""
Generic inpainting class for drone video processing.
This implementation uses the Inpaint-Anything repository to remove humans from videos.
"""
import os
import sys
import subprocess
import tempfile
import shutil
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
from PIL import Image
import cv2


class InpaintingModel:
    """
    Generic inpainting model class that can be extended with specific inpainting implementations.
    
    This class provides a template for inpainting operations. Subclass this and implement
    the actual inpainting logic in fix_wrist() and fix_third() methods.
    """
    
    def __init__(self):
        """
        Initialize the inpainting model.
        Override this method to load model weights, set up configurations, etc.
        """
        pass
    
    def fix_wrist(self, frames: List[Image.Image]) -> List[Image.Image]:
        """
        Perform inpainting on wrist camera frames.
        
        Args:
            frames: List of PIL Image objects representing the wrist camera video frames
            
        Returns:
            List of inpainted PIL Image objects
        """
        # Placeholder implementation - override this in subclass
        print(f"Processing {len(frames)} wrist camera frames...")
        return frames
    
    def fix_third(self, frames: List[Image.Image]) -> List[Image.Image]:
        """
        Perform inpainting on third-person camera frames.
        
        Args:
            frames: List of PIL Image objects representing the third-person camera video frames
            
        Returns:
            List of inpainted PIL Image objects
        """
        # Placeholder implementation - override this in subclass
        print(f"Processing {len(frames)} third-person camera frames...")
        return frames


class HumanRemovalInpainter(InpaintingModel):
    """
    Inpainting model that uses Inpaint-Anything to remove humans from video frames.
    
    This implementation uses:
    - YOLOv8 or similar for automatic human detection
    - SAM for precise segmentation
    - STTN/LaMa for inpainting
    """
    
    def __init__(
        self,
        inpaint_anything_path: str = "../Inpaint-Anything",
        sam_model_type: str = "vit_h",
        sam_ckpt: Optional[str] = None,
        lama_config: Optional[str] = None,
        lama_ckpt: Optional[str] = None,
        sttn_ckpt: Optional[str] = None,
        tracker_ckpt: str = "vitb_384_mae_ce_32x4_ep300",
        dilate_kernel_size: int = 15,
        fps: int = 10,
        detection_method: str = "yolo",  # "yolo", "detectron2", or "manual"
        yolo_model: str = "yolov8n.pt",
        confidence_threshold: float = 0.3
    ):
        """
        Initialize the human removal inpainting model.
        
        Args:
            inpaint_anything_path: Path to Inpaint-Anything repository
            sam_model_type: SAM model type (vit_h, vit_l, vit_b, vit_t)
            sam_ckpt: Path to SAM checkpoint
            lama_config: Path to LaMa config
            lama_ckpt: Path to LaMa checkpoint
            sttn_ckpt: Path to STTN checkpoint (for video inpainting)
            tracker_ckpt: Tracker checkpoint name
            dilate_kernel_size: Kernel size for mask dilation
            fps: Frames per second for video processing
            detection_method: Method for human detection
            yolo_model: YOLO model to use for detection
            confidence_threshold: Confidence threshold for detections
        """
        super().__init__()
        
        self.inpaint_anything_path = Path(inpaint_anything_path).resolve()
        self.sam_model_type = sam_model_type
        self.dilate_kernel_size = dilate_kernel_size
        self.fps = fps
        self.detection_method = detection_method
        self.yolo_model = yolo_model
        self.confidence_threshold = confidence_threshold
        self.tracker_ckpt = tracker_ckpt
        
        # Set default paths if not provided
        if sam_ckpt is None:
            sam_ckpt = str(self.inpaint_anything_path / "pretrained_models" / "sam_vit_h_4b8939.pth")
        if lama_config is None:
            lama_config = str(self.inpaint_anything_path / "lama" / "configs" / "prediction" / "default.yaml")
        if lama_ckpt is None:
            lama_ckpt = str(self.inpaint_anything_path / "pretrained_models" / "big-lama")
        if sttn_ckpt is None:
            sttn_ckpt = str(self.inpaint_anything_path / "pretrained_models" / "sttn.pth")
        
        self.sam_ckpt = sam_ckpt
        self.lama_config = lama_config
        self.lama_ckpt = lama_ckpt
        self.sttn_ckpt = sttn_ckpt
        
        # Verify paths
        if not self.inpaint_anything_path.exists():
            raise FileNotFoundError(f"Inpaint-Anything path not found: {self.inpaint_anything_path}")
        
        print(f"Initialized HumanRemovalInpainter")
        print(f"  Detection method: {detection_method}")
        print(f"  SAM model: {sam_model_type}")
        print(f"  Inpaint-Anything path: {self.inpaint_anything_path}")
        
    def detect_humans_yolo(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect humans in a frame using YOLO.
        
        Args:
            frame: Frame as numpy array (H, W, 3)
            
        Returns:
            List of bounding boxes as (x1, y1, x2, y2)
        """
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("ultralytics not installed. Install with: pip install ultralytics")
        
        # Load YOLO model
        model = YOLO(self.yolo_model)
        
        # Detect objects
        results = model(frame, verbose=False)
        
        # Filter for person class (class 0 in COCO)
        person_boxes = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Check if it's a person (class 0) and meets confidence threshold
                if int(box.cls[0]) == 0 and float(box.conf[0]) >= self.confidence_threshold:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    person_boxes.append((int(x1), int(y1), int(x2), int(y2)))
        
        return person_boxes
    
    def get_human_detection_points(self, frame: Image.Image) -> Optional[Tuple[int, int]]:
        """
        Get a point coordinate for the first detected human in the frame.
        
        Args:
            frame: PIL Image
            
        Returns:
            (x, y) coordinate of detected human center, or None if no human detected
        """
        frame_np = np.array(frame)
        
        if self.detection_method == "yolo":
            boxes = self.detect_humans_yolo(frame_np)
            if boxes:
                # Return center of first detected human
                x1, y1, x2, y2 = boxes[0]
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                return (cx, cy)
        
        return None
    
    def process_frames_with_inpaint_anything(
        self,
        frames: List[Image.Image],
        camera_type: str = "wrist"
    ) -> List[Image.Image]:
        """
        Process frames using Inpaint-Anything's remove_anything_video script.
        
        Args:
            frames: List of PIL Image frames
            camera_type: Type of camera ("wrist" or "third")
            
        Returns:
            List of inpainted PIL Image frames
        """
        # Create temporary directory for processing
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Save frames as temporary video
            input_video = temp_path / "input_video.mp4"
            self._frames_to_video(frames, str(input_video), self.fps)
            
            # Detect human in first frame
            point_coords = self.get_human_detection_points(frames[0])
            
            if point_coords is None:
                print(f"  No human detected in {camera_type} camera, skipping inpainting")
                return frames
            
            print(f"  Detected human at coordinates: {point_coords}")
            
            # Create output directory
            output_dir = temp_path / "output"
            output_dir.mkdir()
            
            # Build command to run remove_anything_video.py
            cmd = [
                sys.executable,
                str(self.inpaint_anything_path / "remove_anything_video.py"),
                "--input_video", str(input_video),
                "--coords_type", "key_in",
                "--point_coords", str(point_coords[0]), str(point_coords[1]),
                "--point_labels", "1",
                "--dilate_kernel_size", str(self.dilate_kernel_size),
                "--output_dir", str(output_dir),
                "--sam_model_type", self.sam_model_type,
                "--sam_ckpt", self.sam_ckpt,
                "--lama_config", self.lama_config,
                "--lama_ckpt", self.lama_ckpt,
                "--tracker_ckpt", self.tracker_ckpt,
                "--vi_ckpt", self.sttn_ckpt,
                "--mask_idx", "2",
                "--fps", str(self.fps)
            ]
            
            print(f"  Running Inpaint-Anything for {camera_type} camera...")
            
            # Run the command
            try:
                result = subprocess.run(
                    cmd,
                    cwd=str(self.inpaint_anything_path),
                    capture_output=True,
                    text=True,
                    timeout=600  # 10 minute timeout
                )
                
                if result.returncode != 0:
                    print(f"  Warning: Inpaint-Anything failed with return code {result.returncode}")
                    print(f"  STDOUT: {result.stdout}")
                    print(f"  STDERR: {result.stderr}")
                    return frames
                
            except subprocess.TimeoutExpired:
                print(f"  Warning: Inpaint-Anything timed out")
                return frames
            except Exception as e:
                print(f"  Warning: Error running Inpaint-Anything: {e}")
                return frames
            
            # Load processed video
            # Inpaint-Anything creates: removed_w_mask_{dilate_kernel_size}.mp4
            output_video = output_dir / f"removed_w_mask_{self.dilate_kernel_size}.mp4"
            
            if not output_video.exists():
                print(f"  Warning: Expected output not found: {output_video.name}")
                # Try alternative output names
                possible_outputs = list(output_dir.glob("removed_*.mp4"))
                if not possible_outputs:
                    possible_outputs = list(output_dir.glob("*.mp4"))
                    # Filter out visualization files (we want the inpainted video, not w_box/w_mask)
                    possible_outputs = [p for p in possible_outputs 
                                       if not any(x in p.name for x in ['w_box', 'w_mask', 'mask_'])]
                
                if possible_outputs:
                    output_video = possible_outputs[0]
                    print(f"  Using alternative output: {output_video.name}")
                else:
                    print(f"  Warning: No inpainted video found in {output_dir}")
                    all_files = list(output_dir.glob("*"))
                    print(f"  Found files: {[f.name for f in all_files]}")
                    return frames
            
            # Convert video back to frames
            processed_frames = self._video_to_frames(str(output_video))
            
            if len(processed_frames) != len(frames):
                print(f"  Warning: Frame count mismatch ({len(processed_frames)} vs {len(frames)})")
                return frames
            
            return processed_frames
    
    def _frames_to_video(self, frames: List[Image.Image], output_path: str, fps: int):
        """Convert list of PIL Images to video file."""
        if not frames:
            return
        
        # Get frame dimensions
        width, height = frames[0].size
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        for frame in frames:
            # Convert PIL to OpenCV format (RGB -> BGR)
            frame_np = np.array(frame)
            frame_bgr = cv2.cvtColor(frame_np, cv2.COLOR_RGB2BGR)
            out.write(frame_bgr)
        
        out.release()
    
    def _video_to_frames(self, video_path: str) -> List[Image.Image]:
        """Convert video file to list of PIL Images."""
        frames = []
        cap = cv2.VideoCapture(video_path)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame_rgb))
        
        cap.release()
        return frames
    
    def fix_wrist(self, frames: List[Image.Image]) -> List[Image.Image]:
        """
        Remove humans from wrist camera frames.
        """
        return self.process_frames_with_inpaint_anything(frames, camera_type="wrist")
    
    def fix_third(self, frames: List[Image.Image]) -> List[Image.Image]:
        """
        Remove humans from third-person camera frames.
        """
        return self.process_frames_with_inpaint_anything(frames, camera_type="third")


class E2FGVIInpainter(InpaintingModel):
    """
    Inpainting model that uses E2FGVI for video inpainting.
    
    This implementation uses:
    - YOLOv8 for automatic human detection
    - E2FGVI-HQ for high-quality video inpainting at arbitrary resolutions
    """
    
    def __init__(
        self,
        e2fgvi_path: str = "../E2FGVI",
        model_type: str = "e2fgvi_hq",
        checkpoint_path: Optional[str] = None,
        yolo_model: str = "yolov8n.pt",
        confidence_threshold: float = 0.3,
        mask_dilate_iterations: int = 8,
        fps: int = 10,
        neighbor_stride: int = 5,
        step: int = 10,
        chunk_size: int = 100,
        use_sam_for_masks: bool = True,
        sam_checkpoint: Optional[str] = None,
        sam_model_type: str = "vit_h",
        debug_masks: bool = False,
        debug_output_dir: Optional[str] = None,
        bbox_expand_pixels: int = 30
    ):
        """
        Initialize the E2FGVI inpainting model.
        
        Args:
            e2fgvi_path: Path to E2FGVI repository
            model_type: E2FGVI model type ("e2fgvi" or "e2fgvi_hq")
            checkpoint_path: Path to E2FGVI checkpoint (default: HQ model)
            detection_method: Default method for human detection ("yolo", "static_region", "detect_and_track")
            detection_method_wrist: Override detection method for wrist camera (None = use default)
            detection_method_third: Override detection method for third camera (None = use default)
            yolo_model: YOLO model to use for detection
            confidence_threshold: Confidence threshold for detections
            mask_dilate_iterations: Number of dilation iterations for masks
            fps: Frames per second for video processing
            neighbor_stride: Neighbor stride for E2FGVI
            step: Reference frame step for E2FGVI
            track_detection_frames: Number of initial frames to detect in for "detect_and_track" method
            use_sam_for_masks: If True, use SAM for precise segmentation (recommended)
            sam_checkpoint: Path to SAM checkpoint (default: from Inpaint-Anything)
            sam_model_type: SAM model type ("vit_h", "vit_l", "vit_b")
            debug_masks: If True, save debug visualizations of masks
            debug_output_dir: Directory to save debug visualizations (default: ./debug_masks)
            bbox_expand_pixels: Pixels to expand merged bbox uniformly (helps catch edges YOLO misses)
        """
        super().__init__()
        
        self.e2fgvi_path = Path(e2fgvi_path).resolve()
        self.model_type = model_type
        self.yolo_model = yolo_model
        self.confidence_threshold = confidence_threshold
        self.mask_dilate_iterations = mask_dilate_iterations
        self.fps = fps
        self.neighbor_stride = neighbor_stride
        self.step = step
        self.chunk_size = chunk_size
        self.use_sam_for_masks = use_sam_for_masks
        self.sam_model_type = sam_model_type
        self.debug_masks = debug_masks
        self.bbox_expand_pixels = bbox_expand_pixels
        
        # Setup debug output directory
        if debug_output_dir is None:
            debug_output_dir = "./debug_masks"
        self.debug_output_dir = Path(debug_output_dir)
        if self.debug_masks:
            self.debug_output_dir.mkdir(parents=True, exist_ok=True)
            print(f"  Debug mode enabled - masks will be saved to: {self.debug_output_dir}")
        
        # Set default checkpoint path if not provided
        if checkpoint_path is None:
            checkpoint_path = str(self.e2fgvi_path / "release_model" / "E2FGVI-HQ-CVPR22.pth")
        self.checkpoint_path = checkpoint_path
        
        # Set default SAM checkpoint
        if sam_checkpoint is None and use_sam_for_masks:
            # Try to find SAM in Inpaint-Anything directory
            inpaint_anything = self.e2fgvi_path.parent / "Inpaint-Anything"
            sam_checkpoint = str(inpaint_anything / "pretrained_models" / "sam_vit_h_4b8939.pth")
        self.sam_checkpoint = sam_checkpoint
        
        # Verify paths
        if not self.e2fgvi_path.exists():
            raise FileNotFoundError(f"E2FGVI path not found: {self.e2fgvi_path}")
        
        if not Path(self.checkpoint_path).exists():
            raise FileNotFoundError(f"E2FGVI checkpoint not found: {self.checkpoint_path}")
        
        if use_sam_for_masks and not Path(self.sam_checkpoint).exists():
            raise FileNotFoundError(f"SAM checkpoint not found: {self.sam_checkpoint}")
        
        # Initialize SAM if needed
        self.sam_predictor = None
        if use_sam_for_masks:
            self._initialize_sam()
        
        print(f"Initialized E2FGVIInpainter")
        print(f"  Model type: {model_type}")
        print(f"  Use SAM for masks: {use_sam_for_masks}")
        print(f"  E2FGVI path: {self.e2fgvi_path}")
        print(f"  Checkpoint: {self.checkpoint_path}")
    
    def _initialize_sam(self):
        """Initialize SAM for precise segmentation."""
        try:
            from segment_anything import sam_model_registry, SamPredictor
        except ImportError:
            raise ImportError(
                "segment_anything not installed. Install with: "
                "pip install git+https://github.com/facebookresearch/segment-anything.git"
            )
        
        print(f"  Loading SAM model: {self.sam_model_type}")
        sam = sam_model_registry[self.sam_model_type](checkpoint=self.sam_checkpoint)
        
        # Move to GPU if available
        device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
        sam.to(device=device)
        
        self.sam_predictor = SamPredictor(sam)
        print(f"  SAM loaded on {device}")
    
    def detect_humans_yolo(self, frame: np.ndarray, camera_type: str = "camera") -> List[Tuple[int, int, int, int]]:
        """
        Detect humans and related objects in a frame using YOLO.
        Detects person, frisbee, dog, sports ball, pizza, clock, scissors and merges them.
        If multiple persons, picks the one closest to frame center.
        
        For wrist camera: Filters out detections in upper 40% of frame (likely false positives).
        
        Args:
            frame: Frame as numpy array (H, W, 3)
            camera_type: Camera type ("wrist", "third", or other)
            
        Returns:
            List of bounding boxes as (x1, y1, x2, y2) - typically just one merged box
        """
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("ultralytics not installed. Install with: pip install ultralytics")
        
        # Load YOLO model
        model = YOLO(self.yolo_model)
        
        # Detect objects
        results = model(frame, verbose=False)
        
        # COCO class IDs we care about
        TARGET_CLASSES = {
            0: 'person',       # Person
            16: 'dog',         # Dog (might be with the person)
            32: 'sports ball', # Sports ball (drone racing ball)
            33: 'frisbee',     # Frisbee (person might be throwing/catching)
            52: 'pizza',       # Pizza (person might be holding/eating)
            74: 'clock',       # Clock
            76: 'scissors'     # Scissors
        }
        
        # Collect all detections of interest
        person_detections = []
        other_detections = []  # frisbee, dog, sports ball, pizza, clock, scissors
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                
                if cls in TARGET_CLASSES and conf >= self.confidence_threshold:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    bbox = (int(x1), int(y1), int(x2), int(y2))
                    
                    if cls == 0:  # person
                        person_detections.append({
                            'bbox': bbox,
                            'confidence': conf
                        })
                    else:  # frisbee, dog, sports ball, pizza, clock, scissors
                        other_detections.append(bbox)
        
        # For wrist camera: Filter out detections in upper 40% of frame
        # (person/objects of interest are typically in lower part where arms/hands are)
        if camera_type == "wrist":
            h, w = frame.shape[:2]
            upper_40_threshold = h * 0.4
            
            # Filter person detections
            filtered_person_detections = []
            for det in person_detections:
                x1, y1, x2, y2 = det['bbox']
                bbox_center_y = (y1 + y2) / 2
                if bbox_center_y > upper_40_threshold:  # Keep only if center is in lower 60%
                    filtered_person_detections.append(det)
            person_detections = filtered_person_detections
            
            # Filter other object detections
            filtered_other_detections = []
            for bbox in other_detections:
                x1, y1, x2, y2 = bbox
                bbox_center_y = (y1 + y2) / 2
                if bbox_center_y > upper_40_threshold:  # Keep only if center is in lower 60%
                    filtered_other_detections.append(bbox)
            other_detections = filtered_other_detections
        
        if not person_detections and not other_detections:
            return []
        
        # If there are multiple person detections, pick the one closest to center
        selected_person_boxes = []
        if len(person_detections) > 1:
            h, w = frame.shape[:2]
            frame_center_x = w / 2
            frame_center_y = h / 2
            
            # Calculate distance to center for each person
            for det in person_detections:
                x1, y1, x2, y2 = det['bbox']
                bbox_center_x = (x1 + x2) / 2
                bbox_center_y = (y1 + y2) / 2
                distance = np.sqrt((bbox_center_x - frame_center_x)**2 + 
                                 (bbox_center_y - frame_center_y)**2)
                det['distance_to_center'] = distance
            
            # Pick the person closest to center
            closest_person = min(person_detections, key=lambda d: d['distance_to_center'])
            selected_person_boxes = [closest_person['bbox']]
        elif len(person_detections) == 1:
            selected_person_boxes = [person_detections[0]['bbox']]
        
        # Combine selected person box(es) with other relevant objects
        all_boxes_to_merge = selected_person_boxes + other_detections
        
        if not all_boxes_to_merge:
            return []
        
        # Merge all boxes into one
        if len(all_boxes_to_merge) == 1:
            return all_boxes_to_merge
        
        # Merge all boxes together (person + frisbee + dog + sports ball + pizza + clock + scissors)
        all_x1 = [b[0] for b in all_boxes_to_merge]
        all_y1 = [b[1] for b in all_boxes_to_merge]
        all_x2 = [b[2] for b in all_boxes_to_merge]
        all_y2 = [b[3] for b in all_boxes_to_merge]
        
        merged_box = (min(all_x1), min(all_y1), max(all_x2), max(all_y2))
        
        return [merged_box]
    
    def _merge_nearby_boxes(
        self, 
        boxes: List[Tuple[int, int, int, int]], 
        frame_shape: Tuple[int, int],
        merge_threshold: float = 0.3
    ) -> List[Tuple[int, int, int, int]]:
        """
        Merge bounding boxes that are nearby or overlapping.
        This helps combine detections of person + partial detections (feet, upper body, etc.)
        
        Args:
            boxes: List of bounding boxes as (x1, y1, x2, y2)
            frame_shape: (height, width) of the frame
            merge_threshold: IoU threshold for merging (lower = more aggressive merging)
            
        Returns:
            List of merged bounding boxes
        """
        if not boxes:
            return []
        
        if len(boxes) == 1:
            return boxes
        
        # Convert to numpy for easier manipulation
        boxes_array = np.array(boxes)
        
        # Track which boxes have been merged
        merged = [False] * len(boxes)
        result_boxes = []
        
        for i in range(len(boxes)):
            if merged[i]:
                continue
            
            # Start with current box
            current_box = list(boxes[i])
            merged[i] = True
            
            # Try to merge with other boxes
            changed = True
            while changed:
                changed = False
                for j in range(len(boxes)):
                    if merged[j]:
                        continue
                    
                    # Check if boxes should be merged (overlap or very close)
                    if self._should_merge_boxes(current_box, boxes[j], frame_shape):
                        # Merge by taking the union
                        current_box = self._union_boxes(current_box, boxes[j])
                        merged[j] = True
                        changed = True
            
            result_boxes.append(tuple(current_box))
        
        return result_boxes
    
    def _should_merge_boxes(
        self, 
        box1: Tuple[int, int, int, int], 
        box2: Tuple[int, int, int, int],
        frame_shape: Tuple[int, int],
        distance_threshold: float = 50.0
    ) -> bool:
        """
        Determine if two boxes should be merged based on overlap or proximity.
        
        Args:
            box1, box2: Bounding boxes as (x1, y1, x2, y2)
            frame_shape: (height, width) of the frame
            distance_threshold: Max distance between boxes to consider merging (in pixels)
            
        Returns:
            True if boxes should be merged
        """
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # Calculate IoU (Intersection over Union)
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i > x1_i and y2_i > y1_i:
            # Boxes overlap
            intersection = (x2_i - x1_i) * (y2_i - y1_i)
            area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
            area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
            union = area1 + area2 - intersection
            iou = intersection / union if union > 0 else 0
            
            # Merge if there's any overlap
            if iou > 0:
                return True
        
        # Check if boxes are nearby (even if not overlapping)
        # Calculate minimum distance between boxes
        center1_x = (x1_1 + x2_1) / 2
        center1_y = (y1_1 + y2_1) / 2
        center2_x = (x1_2 + x2_2) / 2
        center2_y = (y1_2 + y2_2) / 2
        
        # Distance between centers
        center_dist = np.sqrt((center1_x - center2_x)**2 + (center1_y - center2_y)**2)
        
        # Also consider edge distances
        # Horizontal distance
        if x2_1 < x1_2:  # box1 is to the left of box2
            h_dist = x1_2 - x2_1
        elif x2_2 < x1_1:  # box2 is to the left of box1
            h_dist = x1_1 - x2_2
        else:  # Boxes overlap horizontally
            h_dist = 0
        
        # Vertical distance
        if y2_1 < y1_2:  # box1 is above box2
            v_dist = y1_2 - y2_1
        elif y2_2 < y1_1:  # box2 is above box1
            v_dist = y1_1 - y2_2
        else:  # Boxes overlap vertically
            v_dist = 0
        
        # Minimum edge distance
        min_dist = np.sqrt(h_dist**2 + v_dist**2)
        
        # Merge if boxes are close enough
        return min_dist < distance_threshold
    
    def _union_boxes(
        self,
        box1: Tuple[int, int, int, int],
        box2: Tuple[int, int, int, int]
    ) -> List[int]:
        """
        Compute the union of two bounding boxes.
        
        Args:
            box1, box2: Bounding boxes as (x1, y1, x2, y2)
            
        Returns:
            Union bounding box as [x1, y1, x2, y2]
        """
        x1 = min(box1[0], box2[0])
        y1 = min(box1[1], box2[1])
        x2 = max(box1[2], box2[2])
        y2 = max(box1[3], box2[3])
        return [x1, y1, x2, y2]
    
    def generate_masks_from_detections(
        self, 
        frames: List[Image.Image],
        mask_dir: Path,
        camera_type: str = "camera"
    ) -> bool:
        """
        Generate frame-wise masks for detected humans.
        
        Args:
            frames: List of PIL Image frames
            mask_dir: Directory to save masks
            camera_type: Camera type for debug naming
            
        Returns:
            True if humans were detected, False otherwise
        """
        mask_dir.mkdir(exist_ok=True)
        humans_detected = False
        
        # Create debug directory for this camera if needed
        if self.debug_masks:
            debug_camera_dir = self.debug_output_dir / camera_type
            debug_camera_dir.mkdir(parents=True, exist_ok=True)
        
        for idx, frame in enumerate(frames):
            frame_np = np.array(frame)
            h, w = frame_np.shape[:2]
            
            # Create empty mask
            mask = np.zeros((h, w), dtype=np.uint8)
            mask_before_dilation = None
            
            # Detect humans with YOLO (pass camera_type for wrist filtering)
            boxes = self.detect_humans_yolo(frame_np, camera_type)
            
            if boxes and self.use_sam_for_masks:
                # Use SAM for precise segmentation
                # Boxes are already merged to include nearby detections (feet, etc.)
                self.sam_predictor.set_image(frame_np)
                
                for box_idx, (x1, y1, x2, y2) in enumerate(boxes):
                    # Expand merged box slightly to catch edges YOLO might miss
                    x1_expanded = max(0, x1 - self.bbox_expand_pixels)
                    y1_expanded = max(0, y1 - self.bbox_expand_pixels)
                    x2_expanded = min(w - 1, x2 + self.bbox_expand_pixels)
                    y2_expanded = min(h - 1, y2 + self.bbox_expand_pixels)
                    
                    # Use expanded bounding box as prompt for SAM
                    box_prompt = np.array([x1_expanded, y1_expanded, x2_expanded, y2_expanded])
                    masks_sam, scores, _ = self.sam_predictor.predict(
                        box=box_prompt,
                        multimask_output=False
                    )
                    # Take the mask and add to combined mask
                    mask = np.logical_or(mask, masks_sam[0]).astype(np.uint8) * 255
                    humans_detected = True
                    
                    # Debug: visualize individual SAM masks
                    if self.debug_masks:
                        self._save_debug_visualization(
                            frame_np, 
                            masks_sam[0].astype(np.uint8) * 255,
                            [x1, y1, x2, y2],  # Merged YOLO box
                            [x1_expanded, y1_expanded, x2_expanded, y2_expanded],  # Expanded box
                            debug_camera_dir / f"frame_{idx:05d}_detection_{box_idx}_sam.png"
                        )
            
            elif boxes:
                # Fall back to bounding box masks if SAM not enabled
                for x1, y1, x2, y2 in boxes:
                    mask[y1:y2, x1:x2] = 255
                    humans_detected = True
            
            # Save mask before dilation for debug comparison
            if self.debug_masks and humans_detected and mask.max() > 0:
                mask_before_dilation = mask.copy()
            
            # Dilate mask for better coverage
            if humans_detected and mask.max() > 0:
                kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
                mask = cv2.dilate(mask, kernel, iterations=self.mask_dilate_iterations)
            
            # Save debug visualization comparing before/after dilation (every 5th frame)
            if self.debug_masks and idx % 5 == 0 and mask_before_dilation is not None:
                self._save_dilation_comparison(
                    frame_np,
                    mask_before_dilation,
                    mask,
                    debug_camera_dir / f"frame_{idx:05d}_dilation_comparison.png"
                )
            
            # Save mask
            mask_path = mask_dir / f"{idx:05d}.png"
            cv2.imwrite(str(mask_path), mask)
        
        if self.debug_masks and humans_detected:
            print(f"    Debug: Saved mask visualizations to {debug_camera_dir}")
        
        return humans_detected
    
    def _save_debug_visualization(
        self, 
        frame: np.ndarray, 
        mask: np.ndarray, 
        bbox_merged: List[int],
        bbox_expanded: List[int],
        output_path: Path
    ):
        """Save debug visualization of frame with mask overlay and bounding boxes."""
        # Create visualization
        vis = frame.copy()
        
        # Draw merged YOLO bounding box (green)
        x1, y1, x2, y2 = bbox_merged
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(vis, "Merged", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Draw expanded bounding box (blue)
        x1e, y1e, x2e, y2e = bbox_expanded
        cv2.rectangle(vis, (x1e, y1e), (x2e, y2e), (255, 0, 0), 2)
        cv2.putText(vis, "Expanded", (x1e, y1e - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        # Overlay mask with transparency
        mask_colored = np.zeros_like(vis)
        mask_colored[:, :, 0] = mask  # Red channel
        vis = cv2.addWeighted(vis, 0.7, mask_colored, 0.3, 0)
        
        # Create side-by-side comparison
        mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
        comparison = np.hstack([vis, mask_3ch])
        
        cv2.imwrite(str(output_path), comparison)
    
    def _save_dilation_comparison(
        self,
        frame: np.ndarray,
        mask_before: np.ndarray,
        mask_after: np.ndarray,
        output_path: Path
    ):
        """Save comparison of mask before and after dilation."""
        # Create overlays
        overlay_before = frame.copy()
        overlay_after = frame.copy()
        
        # Before dilation (green)
        mask_before_colored = np.zeros_like(frame)
        mask_before_colored[:, :, 1] = mask_before
        overlay_before = cv2.addWeighted(overlay_before, 0.7, mask_before_colored, 0.3, 0)
        
        # After dilation (red)
        mask_after_colored = np.zeros_like(frame)
        mask_after_colored[:, :, 0] = mask_after
        overlay_after = cv2.addWeighted(overlay_after, 0.7, mask_after_colored, 0.3, 0)
        
        # Convert masks to 3-channel for display
        mask_before_3ch = cv2.cvtColor(mask_before, cv2.COLOR_GRAY2RGB)
        mask_after_3ch = cv2.cvtColor(mask_after, cv2.COLOR_GRAY2RGB)
        
        # Create 2x2 grid: [frame+before, before] / [frame+after, after]
        top_row = np.hstack([overlay_before, mask_before_3ch])
        bottom_row = np.hstack([overlay_after, mask_after_3ch])
        comparison = np.vstack([top_row, bottom_row])
        
        # Add labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(comparison, "Before Dilation (Green)", (10, 30), font, 0.7, (255, 255, 255), 2)
        cv2.putText(comparison, "After Dilation (Red)", (10, frame.shape[0] + 30), font, 0.7, (255, 255, 255), 2)
        
        cv2.imwrite(str(output_path), comparison)
    
    def _process_frames_chunked(
        self,
        frames: List[Image.Image],
        frames_dir: Path,
        masks_dir: Path,
        results_dir: Path,
        chunk_size: int
    ) -> List[Image.Image]:
        """
        Process frames in chunks to avoid OOM errors.
        
        Args:
            frames: List of PIL Image frames
            frames_dir: Directory with frame images
            masks_dir: Directory with mask images
            results_dir: Directory for output
            chunk_size: Number of frames to process at once
            
        Returns:
            List of inpainted PIL Image frames
        """
        import shutil
        
        num_frames = len(frames)
        processed_frames = []
        
        # Process video in chunks
        for chunk_start in range(0, num_frames, chunk_size):
            chunk_end = min(chunk_start + chunk_size, num_frames)
            print(f"    Processing frames {chunk_start}-{chunk_end-1} ({chunk_end-chunk_start} frames)...")
            
            # Create temporary directories for this chunk
            chunk_frames_dir = frames_dir.parent / f"chunk_{chunk_start}_frames"
            chunk_masks_dir = frames_dir.parent / f"chunk_{chunk_start}_masks"
            chunk_frames_dir.mkdir(exist_ok=True)
            chunk_masks_dir.mkdir(exist_ok=True)
            
            # Copy only the frames and masks for this chunk
            for idx in range(chunk_start, chunk_end):
                src_frame = frames_dir / f"{idx:05d}.png"
                src_mask = masks_dir / f"{idx:05d}.png"
                dst_frame = chunk_frames_dir / f"{idx - chunk_start:05d}.png"
                dst_mask = chunk_masks_dir / f"{idx - chunk_start:05d}.png"
                
                if src_frame.exists():
                    shutil.copy(src_frame, dst_frame)
                if src_mask.exists():
                    shutil.copy(src_mask, dst_mask)
            
            # Build command for this chunk
            cmd = [
                sys.executable,
                str(self.e2fgvi_path / "test.py"),
                "--video", str(chunk_frames_dir),
                "--mask", str(chunk_masks_dir),
                "--ckpt", self.checkpoint_path,
                "--model", self.model_type,
                "--step", str(self.step),
                "--neighbor_stride", str(self.neighbor_stride),
                "--savefps", str(self.fps)
            ]
            
            # Run the command
            try:
                result = subprocess.run(
                    cmd,
                    cwd=str(self.e2fgvi_path),
                    capture_output=True,
                    text=True,
                    timeout=600  # 10 minute timeout per chunk
                )
                
                if result.returncode != 0:
                    print(f"    Warning: E2FGVI chunk {chunk_start} failed")
                    print(f"    STDERR: {result.stderr}")
                    # Use original frames for this chunk
                    processed_frames.extend(frames[chunk_start:chunk_end])
                    continue
                
            except Exception as e:
                print(f"    Warning: Error processing chunk {chunk_start}: {e}")
                processed_frames.extend(frames[chunk_start:chunk_end])
                continue
            
            # Load processed frames from results directory
            results_path = self.e2fgvi_path / "results"
            
            if results_path.exists():
                # Find the output video
                output_files = list(results_path.glob("*_results.mp4"))
                if output_files:
                    # Extract frames from output video
                    import cv2
                    output_video = str(output_files[-1])  # Get latest
                    vidcap = cv2.VideoCapture(output_video)
                    
                    chunk_processed = []
                    while True:
                        success, img = vidcap.read()
                        if not success:
                            break
                        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        chunk_processed.append(Image.fromarray(img_rgb))
                    vidcap.release()
                    
                    processed_frames.extend(chunk_processed)
                    
                    # Clean up result video
                    output_files[-1].unlink()
                else:
                    print(f"    Warning: No output video found for chunk {chunk_start}")
                    processed_frames.extend(frames[chunk_start:chunk_end])
            else:
                print(f"    Warning: Results directory not found for chunk {chunk_start}")
                processed_frames.extend(frames[chunk_start:chunk_end])
            
            # Clean up chunk directories
            shutil.rmtree(chunk_frames_dir, ignore_errors=True)
            shutil.rmtree(chunk_masks_dir, ignore_errors=True)
            
            # Clear GPU memory after each chunk
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        return processed_frames
    
    def process_frames_with_e2fgvi(
        self,
        frames: List[Image.Image],
        camera_type: str = "wrist"
    ) -> List[Image.Image]:
        """
        Process frames using E2FGVI's test script.
        
        Args:
            frames: List of PIL Image frames
            camera_type: Type of camera ("wrist" or "third")
            
        Returns:
            List of inpainted PIL Image frames
        """
        # Create temporary directory for processing
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Create subdirectories
            frames_dir = temp_path / "frames"
            masks_dir = temp_path / "masks"
            results_dir = temp_path / "results"
            frames_dir.mkdir()
            
            # Save frames as individual images
            for idx, frame in enumerate(frames):
                frame.save(frames_dir / f"{idx:05d}.png")
            
            # Generate masks from YOLO detections
            print(f"  Detecting humans in {camera_type} camera...")
            humans_detected = self.generate_masks_from_detections(frames, masks_dir, camera_type)
            
            if not humans_detected:
                print(f"  No humans detected in {camera_type} camera, skipping inpainting")
                return frames
            
            print(f"  Running E2FGVI for {camera_type} camera...")
            
            # Check if we need to process in chunks to avoid OOM
            num_frames = len(frames)
            
            if num_frames > self.chunk_size:
                print(f"  Processing {num_frames} frames in chunks of {self.chunk_size} to avoid OOM...")
                return self._process_frames_chunked(frames, frames_dir, masks_dir, results_dir, self.chunk_size)
            
            # Build command to run E2FGVI test.py
            # Note: Make sure to run the inpainting script in the e2fgvi conda environment
            cmd = [
                sys.executable,
                str(self.e2fgvi_path / "test.py"),
                "--video", str(frames_dir),
                "--mask", str(masks_dir),
                "--ckpt", self.checkpoint_path,
                "--model", self.model_type,
                "--step", str(self.step),
                "--neighbor_stride", str(self.neighbor_stride),
                "--savefps", str(self.fps)
            ]
            
            # Run the command
            try:
                result = subprocess.run(
                    cmd,
                    cwd=str(self.e2fgvi_path),
                    capture_output=True,
                    text=True,
                    timeout=600  # 10 minute timeout
                )
                
                if result.returncode != 0:
                    print(f"  Warning: E2FGVI failed with return code {result.returncode}")
                    print(f"  STDOUT: {result.stdout}")
                    print(f"  STDERR: {result.stderr}")
                    return frames
                
            except subprocess.TimeoutExpired:
                print(f"  Warning: E2FGVI timed out")
                return frames
            except Exception as e:
                print(f"  Warning: Error running E2FGVI: {e}")
                return frames
            
            # Load processed frames from results directory
            # E2FGVI creates results in ./results/ directory by default
            results_path = self.e2fgvi_path / "results"
            
            # Find the output video or frames
            if not results_path.exists():
                print(f"  Warning: Results directory not found: {results_path}")
                return frames
            
            # E2FGVI may output as mp4 or individual frames
            # Try to find the latest output
            output_files = sorted(results_path.glob("*.mp4"))
            
            if output_files:
                # Load from video
                output_video = output_files[-1]  # Use most recent
                print(f"  Loading results from: {output_video.name}")
                processed_frames = self._video_to_frames(str(output_video))
                
                # Clean up the results file
                try:
                    output_video.unlink()
                except:
                    pass
            else:
                # Try to find frame directory
                frame_dirs = [d for d in results_path.iterdir() if d.is_dir()]
                if frame_dirs:
                    frame_dir = sorted(frame_dirs)[-1]
                    frame_files = sorted(frame_dir.glob("*.png"))
                    processed_frames = [Image.open(f) for f in frame_files]
                else:
                    print(f"  Warning: No output found in results directory")
                    return frames
            
            if len(processed_frames) != len(frames):
                print(f"  Warning: Frame count mismatch ({len(processed_frames)} vs {len(frames)})")
                return frames
            
            return processed_frames
    
    def _video_to_frames(self, video_path: str) -> List[Image.Image]:
        """Convert video file to list of PIL Images."""
        frames = []
        cap = cv2.VideoCapture(video_path)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame_rgb))
        
        cap.release()
        return frames
    
    def fix_wrist(self, frames: List[Image.Image]) -> List[Image.Image]:
        """
        Remove humans from wrist camera frames using E2FGVI.
        """
        return self.process_frames_with_e2fgvi(frames, camera_type="wrist")
    
    def fix_third(self, frames: List[Image.Image]) -> List[Image.Image]:
        """
        Remove humans from third-person camera frames using E2FGVI.
        """
        return self.process_frames_with_e2fgvi(frames, camera_type="third")


class ManualInpainter(InpaintingModel):
    """
    Manual inpainting using bash scripts.
    This allows you to provide custom scripts for processing.
    """
    
    def __init__(self, wrist_script: str, third_script: str):
        """
        Initialize with paths to custom bash scripts.
        
        Args:
            wrist_script: Path to script for processing wrist camera
            third_script: Path to script for processing third-person camera
        """
        super().__init__()
        self.wrist_script = wrist_script
        self.third_script = third_script
    
    def _run_script(self, script_path: str, frames: List[Image.Image]) -> List[Image.Image]:
        """
        Run a bash script on frames.
        
        Script should accept frames as individual image files in a temp directory
        and output processed frames to an output directory.
        """
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            input_dir = temp_path / "input"
            output_dir = temp_path / "output"
            input_dir.mkdir()
            output_dir.mkdir()
            
            # Save frames
            for i, frame in enumerate(frames):
                frame.save(input_dir / f"frame_{i:06d}.png")
            
            # Run script
            cmd = ["bash", script_path, str(input_dir), str(output_dir)]
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode != 0:
                print(f"Script failed: {result.stderr}")
                return frames
            
            # Load processed frames
            processed_frames = []
            for i in range(len(frames)):
                frame_path = output_dir / f"frame_{i:06d}.png"
                if frame_path.exists():
                    processed_frames.append(Image.open(frame_path))
                else:
                    processed_frames.append(frames[i])
            
            return processed_frames
    
    def fix_wrist(self, frames: List[Image.Image]) -> List[Image.Image]:
        return self._run_script(self.wrist_script, frames)
    
    def fix_third(self, frames: List[Image.Image]) -> List[Image.Image]:
        return self._run_script(self.third_script, frames)
