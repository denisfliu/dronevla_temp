"""
DINOv3 Embeddings Utility

This module provides utilities for extracting DINOv3 embeddings from images
and visualizing them using PCA for object detection analysis.
"""

import torch
import numpy as np
from typing import Tuple, Optional
from sklearn.decomposition import PCA
import cv2


class DINOv3Embedder:
    """
    Extract and visualize DINOv3 embeddings from images.
    """
    
    def __init__(self, model_size: str = "small", device: Optional[str] = None):
        """
        Initialize DINOv3 embedder.
        
        Args:
            model_size: Model size - "small", "small_plus", "base", "large", "huge_plus", or "giant"
                       (small is fastest, giant is most accurate)
            device: Device to run on (cuda/cpu). Auto-detected if None.
        """
        self.model_size = model_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.model_name = None
        self.patch_size = 16  # DINOv3 uses 16x16 patches
        
        print(f"Initializing DINOv3 ({model_size}) on {self.device}...")
        self._load_model()
    
    def _load_model(self):
        """Load DINOv3 model from torch hub."""
        import os
        
        model_map = {
            "small": "dinov3_vits16",
            "small_plus": "dinov3_vits16plus",
            "base": "dinov3_vitb16",
            "large": "dinov3_vitl16",
            "huge_plus": "dinov3_vith16plus",
            "giant": "dinov3_vit7b16"
        }
        
        # Map to number of layers for each model
        self.layer_map = {
            "dinov3_vits16": 12,
            "dinov3_vits16plus": 12,
            "dinov3_vitb16": 12,
            "dinov3_vitl16": 24,
            "dinov3_vith16plus": 32,
            "dinov3_vit7b16": 40,
        }
        
        if self.model_size not in model_map:
            raise ValueError(f"Invalid model_size: {self.model_size}. "
                           f"Choose from {list(model_map.keys())}")
        
        self.model_name = model_map[self.model_size]
        
        # Check if local DINOv3 repo exists
        dinov3_local = "/home/dfliu/code/dinov3"
        if os.path.exists(dinov3_local):
            # Load from local repo
            print(f"  Loading from local DINOv3 repo: {dinov3_local}")
            self.model = torch.hub.load(
                dinov3_local, 
                self.model_name, 
                source='local',
                pretrained=False  # Don't try to download pretrained weights
            )
        else:
            # Load model from torch hub (GitHub)
            self.model = torch.hub.load('facebookresearch/dinov3', self.model_name)
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        print(f"  Loaded {self.model_name} ({self.layer_map[self.model_name]} layers)")
    
    def extract_features(self, image: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
        """
        Extract dense patch features from an image.
        
        Args:
            image: RGB image as numpy array (H, W, 3)
            
        Returns:
            features: Patch features (num_patches, feature_dim)
            grid_size: (num_patches_h, num_patches_w)
        """
        # Preprocess image
        # DINOv3 expects images of size divisible by patch_size (16)
        h, w = image.shape[:2]
        
        # Resize to nearest multiple of patch_size
        new_h = (h // self.patch_size) * self.patch_size
        new_w = (w // self.patch_size) * self.patch_size
        
        if new_h != h or new_w != w:
            image_resized = cv2.resize(image, (new_w, new_h))
        else:
            image_resized = image
        
        # Convert to tensor and normalize
        # DINOv3 expects ImageNet normalization
        image_tensor = torch.from_numpy(image_resized).float().permute(2, 0, 1) / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        image_tensor = (image_tensor - mean) / std
        
        # Add batch dimension
        image_tensor = image_tensor.unsqueeze(0).to(self.device)
        
        # Extract features using DINOv3's get_intermediate_layers
        # We use the last layer features (most semantic)
        n_layers = self.layer_map[self.model_name]
        
        with torch.no_grad():
            with torch.autocast(device_type=self.device, dtype=torch.float32):
                # Get features from last layer, reshaped and normalized
                feats = self.model.get_intermediate_layers(
                    image_tensor, 
                    n=range(n_layers),
                    reshape=True,
                    norm=True
                )
                # Use last layer features
                x = feats[-1].squeeze()  # (feature_dim, num_patches_h, num_patches_w)
                
                # Reshape to (num_patches, feature_dim)
                dim = x.shape[0]
                patch_features = x.view(dim, -1).permute(1, 0).cpu().numpy()
        
        # Calculate grid size
        num_patches_h = new_h // self.patch_size
        num_patches_w = new_w // self.patch_size
        
        return patch_features, (num_patches_h, num_patches_w)
    
    def visualize_clustering(self, 
                            image: np.ndarray, 
                            n_clusters: int = 8,
                            resize_to_input: bool = True) -> np.ndarray:
        """
        Visualize DINOv3 features using K-means clustering.
        Each cluster gets a distinct color to show semantic segmentation.
        
        Args:
            image: RGB image as numpy array (H, W, 3)
            n_clusters: Number of clusters (segments) to create
            resize_to_input: If True, resize cluster map to input image size
            
        Returns:
            cluster_image: Clustering visualization as RGB image (H, W, 3)
        """
        from sklearn.cluster import KMeans
        
        # Extract features
        features, (num_patches_h, num_patches_w) = self.extract_features(image)
        
        # Apply K-means clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(features)  # (num_patches,)
        
        # Reshape to spatial grid
        cluster_map = cluster_labels.reshape(num_patches_h, num_patches_w)
        
        # Create distinct colors for each cluster using matplotlib colormap
        try:
            from matplotlib import cm
            colormap = cm.get_cmap('tab20' if n_clusters <= 20 else 'hsv')
            colors = (colormap(np.linspace(0, 1, n_clusters))[:, :3] * 255).astype(np.uint8)
        except:
            # Fallback to random colors if matplotlib not available
            np.random.seed(42)
            colors = np.random.randint(0, 255, (n_clusters, 3), dtype=np.uint8)
        
        # Map cluster IDs to colors
        cluster_image = colors[cluster_map]
        
        # Resize to input image size if requested
        if resize_to_input:
            h, w = image.shape[:2]
            cluster_image = cv2.resize(cluster_image, (w, h), interpolation=cv2.INTER_NEAREST)
        
        return cluster_image
    
    def get_feature_similarity_map(self, 
                                   image: np.ndarray,
                                   point: Tuple[int, int]) -> np.ndarray:
        """
        Get similarity map of all patches to a specific point.
        Useful for seeing what the model thinks is similar to a clicked point.
        
        Args:
            image: RGB image as numpy array (H, W, 3)
            point: (x, y) pixel coordinate
            
        Returns:
            similarity_map: Similarity scores resized to input image size (H, W)
        """
        # Extract features
        features, (num_patches_h, num_patches_w) = self.extract_features(image)
        
        # Get patch indices for the point
        h, w = image.shape[:2]
        patch_x = int((point[0] / w) * num_patches_w)
        patch_y = int((point[1] / h) * num_patches_h)
        patch_x = np.clip(patch_x, 0, num_patches_w - 1)
        patch_y = np.clip(patch_y, 0, num_patches_h - 1)
        
        # Get feature for the selected patch
        patch_idx = patch_y * num_patches_w + patch_x
        selected_feature = features[patch_idx:patch_idx+1]  # (1, feature_dim)
        
        # Compute cosine similarity with all patches
        # Normalize features
        features_norm = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-8)
        selected_norm = selected_feature / (np.linalg.norm(selected_feature) + 1e-8)
        
        # Cosine similarity
        similarity = np.dot(features_norm, selected_norm.T).squeeze()  # (num_patches,)
        
        # Reshape to spatial grid
        similarity_map = similarity.reshape(num_patches_h, num_patches_w)
        
        # Resize to input image size
        h, w = image.shape[:2]
        similarity_map = cv2.resize(similarity_map, (w, h), interpolation=cv2.INTER_NEAREST)
        
        return similarity_map
    
    def visualize_attention(self,
                           image: np.ndarray,
                           method: str = "pca") -> np.ndarray:
        """
        Create attention visualization overlay on original image.
        
        Args:
            image: RGB image as numpy array (H, W, 3)
            method: Visualization method - "pca" or "magnitude"
            
        Returns:
            overlay: Visualization overlaid on original image
        """
        if method == "pca":
            # PCA visualization
            pca_vis = self.visualize_pca(image, n_components=3)
            # Blend with original image
            overlay = cv2.addWeighted(image, 0.5, pca_vis, 0.5, 0)
        elif method == "magnitude":
            # Feature magnitude visualization
            features, (num_patches_h, num_patches_w) = self.extract_features(image)
            magnitude = np.linalg.norm(features, axis=1)
            magnitude_map = magnitude.reshape(num_patches_h, num_patches_w)
            
            # Normalize and resize
            magnitude_map = (magnitude_map - magnitude_map.min()) / (magnitude_map.max() - magnitude_map.min() + 1e-8)
            h, w = image.shape[:2]
            magnitude_map = cv2.resize(magnitude_map, (w, h), interpolation=cv2.INTER_NEAREST)
            
            # Create heatmap
            heatmap = cv2.applyColorMap((magnitude_map * 255).astype(np.uint8), cv2.COLORMAP_JET)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            
            # Blend with original
            overlay = cv2.addWeighted(image, 0.6, heatmap, 0.4, 0)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return overlay

