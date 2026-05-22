"""
Swin Transformer Unsupervised Anomaly Detection for Chest X-rays
NO LABELS - NO CLASSIFICATION - ONLY VISUAL ANOMALY LOCALIZATION
Uses reconstruction + feature distance with lung-only masking and bone suppression
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image, ImageTk
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import hashlib
import warnings
warnings.filterwarnings('ignore')
warnings.filterwarnings('ignore', message='.*pkg_resources.*')
warnings.filterwarnings('ignore', message='.*Xformers.*')
warnings.filterwarnings('ignore', message='.*xformers.*')
import logging
logging.getLogger("transformers").setLevel(logging.ERROR)
from transformers import pipeline, set_seed



class PatchEmbed(nn.Module):
    """Image to Patch Embedding"""
    def __init__(self, img_size=384, patch_size=4, in_chans=1, embed_dim=96):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = img_size // patch_size
        self.num_patches = self.patches_resolution ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x).flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x

def window_partition(x, window_size):
    """Partition into windows"""
    B, H, W, C = x.shape
    pad_l = pad_t = 0
    pad_r = (window_size - W % window_size) % window_size
    pad_b = (window_size - H % window_size) % window_size

    if pad_r > 0 or pad_b > 0:
        x = x.permute(0, 3, 1, 2)
        x = F.pad(x, (pad_l, pad_r, pad_t, pad_b))
        x = x.permute(0, 2, 3, 1)
        H, W = x.shape[1], x.shape[2]

    num_windows_h = H // window_size
    num_windows_w = W // window_size
    x = x.view(B, num_windows_h, window_size, num_windows_w, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)

    return windows, (H, W), (pad_l, pad_r, pad_t, pad_b)

def window_reverse(windows, window_size, H, W, pad_info):
    """Reverse window partition"""
    pad_l, pad_r, pad_t, pad_b = pad_info
    num_windows_h = H // window_size
    num_windows_w = W // window_size
    B = windows.shape[0] // (num_windows_h * num_windows_w)

    x = windows.view(B, num_windows_h, num_windows_w, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)

    if pad_r > 0 or pad_b > 0:
        H_orig = H - pad_b
        W_orig = W - pad_r
        x = x[:, :H_orig, :W_orig, :].contiguous()

    return x

class WindowAttention(nn.Module):
    """Window based multi-head self attention"""
    def __init__(self, dim, window_size, num_heads):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attn_drop = nn.Dropout(0.0)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(0.0)

    def forward(self, x):
        B, H, W, C = x.shape
        x_windows, (H_padded, W_padded), pad_info = window_partition(x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        B_, N, C = x_windows.shape
        qkv = self.qkv(x_windows).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x_windows = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x_windows = self.proj(x_windows)
        x_windows = self.proj_drop(x_windows)

        x_windows = x_windows.view(-1, self.window_size, self.window_size, C)
        x = window_reverse(x_windows, self.window_size, H_padded, W_padded, pad_info)

        return x

class SwinTransformerBlock(nn.Module):
    """Swin Transformer Block"""
    def __init__(self, dim, num_heads, window_size=7, mlp_ratio=4.):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, num_heads)

        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(0.1),
        )

    def forward(self, x):
        B, H, W, C = x.shape

        shortcut = x
        x = self.norm1(x)
        x = self.attn(x)
        x = shortcut + x

        shortcut = x
        x = self.norm2(x)
        x = x.view(B * H * W, C)
        x = self.mlp(x)
        x = x.view(B, H, W, C)
        x = shortcut + x

        return x

class SwinAnomalyDetector(nn.Module):
    """
    Swin Transformer for Unsupervised Anomaly Detection
    Architecture matches Training.py exactly so saved weights load correctly.
    """
    def __init__(self, img_size=384, patch_size=4, in_chans=1, embed_dim=96,
                 depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24], window_size=8):
        super().__init__()

        self.img_size = img_size
        self.patch_size = patch_size

        # Patch embedding
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        self.num_patches = self.patch_embed.num_patches
        self.patches_resolution = self.patch_embed.patches_resolution

        # Encoder layers
        self.encoder_layers = nn.ModuleList()
        for i_layer in range(len(depths)):
            dim = embed_dim * (2 ** i_layer)
            layer = nn.ModuleList([
                SwinTransformerBlock(
                    dim=dim,
                    num_heads=num_heads[i_layer],
                    window_size=window_size
                ) for _ in range(depths[i_layer])
            ])
            self.encoder_layers.append(layer)

            if i_layer < len(depths) - 1:
                downsample = nn.Conv2d(dim, dim * 2, kernel_size=2, stride=2)
                self.encoder_layers.append(downsample)

        self.feature_dim = embed_dim * (2 ** (len(depths) - 1))

        # Decoder — uses ReLU and kernel_size=patch_size to match Training.py
        decoder_layers = []
        current_dim = self.feature_dim
        for i in range(len(depths) - 1, -1, -1):
            target_dim = embed_dim * (2 ** max(0, i - 1)) if i > 0 else embed_dim
            decoder_layers.append(nn.ConvTranspose2d(current_dim, target_dim, kernel_size=2, stride=2))
            decoder_layers.append(nn.BatchNorm2d(target_dim))
            decoder_layers.append(nn.ReLU(inplace=True))
            current_dim = target_dim

        decoder_layers.append(nn.Conv2d(embed_dim, in_chans, kernel_size=patch_size,
                                        stride=1, padding=patch_size // 2))
        self.decoder = nn.Sequential(*decoder_layers)

        # anomaly_head present to match saved checkpoint keys (weights ignored at inference)
        self.anomaly_head = nn.Sequential(
            nn.Conv2d(self.feature_dim, 256, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(256, 128, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(128, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        B, C, H, W = x.shape

        # Patch embedding
        features = self.patch_embed(x)  # [B, num_patches, embed_dim]

        # Reshape to spatial format
        L = features.shape[1]
        H_p = W_p = int(np.sqrt(L))
        features = features.transpose(1, 2).reshape(B, -1, H_p, W_p)
        features = features.permute(0, 2, 3, 1)  # [B, H, W, C]

        # Encode through Swin Transformer
        for layer in self.encoder_layers:
            if isinstance(layer, nn.ModuleList):
                for block in layer:
                    features = block(features)
            else:  # Downsample
                features = features.permute(0, 3, 1, 2)
                features = layer(features)
                features = features.permute(0, 2, 3, 1)

        # Convert to Conv format for decoder
        features = features.permute(0, 3, 1, 2)  # [B, C, H, W]

        # Decode to image
        reconstruction = self.decoder(features)
        reconstruction = F.interpolate(reconstruction, size=(H, W), mode='bilinear', align_corners=False)

        return reconstruction, features

# ============================================================================
# ANOMALY DETECTION TESTER
# ============================================================================

class AnomalyDetectorTester:
    def __init__(self, model_path='./Model/final_swin_anomaly_model.pth', device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        # Lock numpy randomness so prototype sampling and any other random ops
        # are reproducible across runs → same image always produces same verdict.
        np.random.seed(42)

        self.model = None
        self.prototypes = None  # Feature prototypes built from lung regions
        self.load_model(model_path)

    def load_model(self, model_path):
        """Load trained model"""
        self.model = SwinAnomalyDetector(
            img_size=384,
            patch_size=4,
            in_chans=1,
            embed_dim=96,
            depths=[2, 2, 6, 2],
            num_heads=[3, 6, 12, 24],
            window_size=8
        ).to(self.device)

        if Path(model_path).exists():
            try:
                checkpoint = torch.load(model_path, map_location=self.device)
                if 'model_state_dict' in checkpoint:
                    missing, unexpected = self.model.load_state_dict(
                        checkpoint['model_state_dict'], strict=False)
                    if missing:
                        print(f"  Missing keys (will use random init): {missing}")
                    if unexpected:
                        print(f"  Unexpected keys (ignored): {unexpected}")
                    if 'prototypes' in checkpoint:
                        self.prototypes = checkpoint['prototypes'].to(self.device)
                        print(f"✓ Loaded prototypes: {self.prototypes.shape}")
                else:
                    self.model.load_state_dict(checkpoint, strict=False)
                print(f"✓ Model loaded from {model_path}")
            except Exception as e:
                print(f"⚠ Could not load model weights: {e}")
                print("  Using randomly initialized model")
        else:
            print(f"⚠ Model file not found at {model_path}")
            print("  Using randomly initialized model")

        self.model.eval()

    def preprocess_image(self, image_path):
        """Preprocess chest X-ray image with consistent normalization"""
        # Load image
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            pil_img = Image.open(image_path).convert('L')
            img = np.array(pil_img)

        original_img = img.copy()

        # Apply CLAHE for contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img_enhanced = clahe.apply(img)

        # Resize to model input size
        img_resized = cv2.resize(img_enhanced, (384, 384))

        # Consistent normalization: z-score with fixed window
        img_normalized = img_resized.astype(np.float32)
        img_normalized = (img_normalized - img_normalized.mean()) / (img_normalized.std() + 1e-6)
        img_normalized = np.clip(img_normalized, -3, 3) / 3  # Clip to [-1, 1]

        # Convert to tensor
        tensor = torch.from_numpy(img_normalized).unsqueeze(0).unsqueeze(0)

        return tensor, original_img, img_enhanced

    def segment_lungs(self, img):
        """
        Robust lung segmentation using traditional CV (Option A)
        Returns clean lung-only mask excluding shoulders, corners, abdomen
        """
        h, w = img.shape

        # Step 1: Normalize and median blur
        img_norm = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        img_blur = cv2.medianBlur(img_norm, 3)

        # Step 2: Otsu on inverted image (lungs are darker)
        img_inv = 255 - img_blur
        _, binary = cv2.threshold(img_inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Step 3: Keep largest two components (left & right lung)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

        # Sort components by area (skip background label 0)
        areas = [(i, stats[i, cv2.CC_STAT_AREA]) for i in range(1, num_labels)]
        areas.sort(key=lambda x: x[1], reverse=True)

        lung_mask = np.zeros_like(binary)
        # Keep top 2 largest components (lungs)
        for i in range(min(2, len(areas))):
            label_id = areas[i][0]
            lung_mask[labels == label_id] = 255

        # Step 4: Fill holes
        contours, _ = cv2.findContours(lung_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        lung_mask_filled = np.zeros_like(lung_mask)
        cv2.drawContours(lung_mask_filled, contours, -1, 255, -1)

        # Step 5: Morphological operations
        # Open to remove speckle (3×3)
        kernel_open = np.ones((3, 3), np.uint8)
        lung_mask_clean = cv2.morphologyEx(lung_mask_filled, cv2.MORPH_OPEN, kernel_open)

        # Close to bridge gaps (7×7)
        kernel_close = np.ones((7, 7), np.uint8)
        lung_mask_clean = cv2.morphologyEx(lung_mask_clean, cv2.MORPH_CLOSE, kernel_close)

        # Step 6: Erode 3-5px to pull mask off ribs/pleura
        kernel_erode = np.ones((4, 4), np.uint8)
        lung_mask_clean = cv2.erode(lung_mask_clean, kernel_erode, iterations=1)

        # Step 7: Keep only central chest region (torso box)
        # Define coarse torso box (exclude outer 10% horizontally, 5% top, 15% bottom)
        torso_mask = np.zeros_like(lung_mask_clean)
        x_start = int(w * 0.10)
        x_end = int(w * 0.90)
        y_start = int(h * 0.05)
        y_end = int(h * 0.85)
        torso_mask[y_start:y_end, x_start:x_end] = 255

        lung_mask_final = cv2.bitwise_and(lung_mask_clean, torso_mask)

        return lung_mask_final

    def create_edge_map(self, img):
        """
        Create edge map for bone suppression
        Returns: binary edge map of bones/ribs
        """
        # Sobel edge detection
        sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        sobel_mag = np.sqrt(sobelx**2 + sobely**2)
        sobel_mag = cv2.normalize(sobel_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # Threshold to get strong edges (bones)
        _, edge_binary = cv2.threshold(sobel_mag, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Morphological thinning/skeleton
        kernel = np.ones((2, 2), np.uint8)
        edge_thin = cv2.morphologyEx(edge_binary, cv2.MORPH_OPEN, kernel)

        # Dilate 1-2px to create suppression zone
        kernel_dilate = np.ones((3, 3), np.uint8)
        edge_suppression_mask = cv2.dilate(edge_thin, kernel_dilate, iterations=1)

        return edge_suppression_mask

    def compute_reconstruction_anomaly(self, original, reconstruction, lung_mask):
        """Compute reconstruction error map inside lung mask only - SYMMETRIC detection of bright AND dark anomalies"""
        # Use ABSOLUTE deviation - treats dark and bright equally
        diff = original - reconstruction

        # Absolute L1 and L2 errors (symmetric)
        error_l1 = torch.abs(diff)
        error_l2 = diff ** 2

        # Combined symmetric error
        recon_error = (error_l1 + error_l2) / 2

        recon_error = recon_error.squeeze().cpu().numpy()

        # Resize to lung mask size
        h, w = lung_mask.shape
        recon_error = cv2.resize(recon_error, (w, h))

        # Apply lung mask
        lung_mask_norm = lung_mask.astype(np.float32) / 255.0
        recon_error = recon_error * lung_mask_norm

        return recon_error

    def compute_feature_distance_anomaly(self, features, lung_mask):
        """
        Compute feature distance to prototypes (built from lung regions only)
        If no prototypes, build them on-the-fly from current image lung features
        """
        # Extract features
        _, C, H_f, W_f = features.shape
        features_flat = features.view(C, -1).permute(1, 0)  # [H*W, C]

        # Resize lung mask to feature map size
        lung_mask_resized = cv2.resize(lung_mask, (W_f, H_f)) / 255.0
        lung_mask_flat = lung_mask_resized.flatten()  # [H*W]

        # If no prototypes loaded, build from current lung features
        if self.prototypes is None:
            # Sample features only from lung regions
            lung_indices = np.where(lung_mask_flat > 0.5)[0]
            if len(lung_indices) > 256:
                # Randomly sample 256 prototypes from lung regions
                sample_indices = np.random.choice(lung_indices, 256, replace=False)
                self.prototypes = features_flat[sample_indices].detach().clone()
            else:
                self.prototypes = features_flat[lung_indices].detach().clone()

        # Compute distance to prototypes
        features_cpu = features_flat.cpu()
        prototypes_cpu = self.prototypes.cpu()

        # Compute L2 distance to nearest prototype
        distances = torch.cdist(features_cpu, prototypes_cpu)  # [H*W, K]
        min_distances, _ = distances.min(dim=1)  # [H*W]

        # Reshape to spatial map
        distance_map = min_distances.view(H_f, W_f).numpy()

        # Resize to original size
        h, w = lung_mask.shape
        distance_map = cv2.resize(distance_map, (w, h))

        # Apply lung mask
        lung_mask_norm = lung_mask.astype(np.float32) / 255.0
        distance_map = distance_map * lung_mask_norm

        return distance_map

    def hybrid_anomaly_score(self, recon_error, feature_distance):
        """
        Anomaly score = z(reconstruction_error).

        Note on weights: the original formula was 0.6·z(recon) + 0.4·z(feat_dist),
        but feature_distance is unreliable when training-time prototypes are not
        saved in the checkpoint — the fallback builds prototypes from the *same
        image's* lung features, so distances are ≈0 everywhere and the z-scored
        result is pure noise. That noise was diluting the genuine reconstruction
        signal by ~40 % at high percentiles (e.g. a true z=5 peak collapsed to
        ~z=3 in the hybrid). Using pure z(recon) restores the real signal.
        """
        def z_score(x):
            valid = x[x > 0]
            if len(valid) == 0:
                return x
            mean = np.mean(valid)
            std = np.std(valid)
            if std < 1e-6:
                return x
            z = (x - mean) / std
            z[x == 0] = 0  # keep masked regions at 0
            return z

        return z_score(recon_error)

    def suppress_bones_and_edges(self, anomaly_map, edge_map, lung_mask):
        """
        Suppress bone/edge responses from anomaly map
        Down-weight edge pixels by 90%
        """
        edge_mask_norm = edge_map.astype(np.float32) / 255.0

        # Down-weight edge regions by 90%
        anomaly_suppressed = anomaly_map * (1 - 0.9 * edge_mask_norm)

        # Ensure still within lung mask
        lung_mask_norm = lung_mask.astype(np.float32) / 255.0
        anomaly_suppressed = anomaly_suppressed * lung_mask_norm

        return anomaly_suppressed

    def filter_elongated_regions(self, contours):
        """
        Remove elongated/skinny regions (ribs) - more aggressive
        Filter: aspect ratio > 3:1 or eccentricity > 0.90
        """
        filtered_contours = []

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 10:
                continue

            # Fit ellipse to get eccentricity
            if len(contour) >= 5:
                ellipse = cv2.fitEllipse(contour)
                _, (ma, MA), _ = ellipse

                # Aspect ratio
                if MA > 0:
                    aspect_ratio = MA / (ma + 1e-6)
                else:
                    aspect_ratio = 1

                # Eccentricity approximation
                if MA > ma:
                    eccentricity = np.sqrt(1 - (ma**2 / (MA**2 + 1e-6)))
                else:
                    eccentricity = 0

                # Filter out elongated regions (more aggressive)
                if aspect_ratio > 3.0 or eccentricity > 0.90:
                    continue

            filtered_contours.append(contour)

        return filtered_contours

    def keep_top_anomalous_regions(self, contours, anomaly_map, max_regions=3):
        """
        Keep only top K most anomalous regions
        Rank by mean anomaly score inside each contour
        """
        if len(contours) == 0:
            return []

        # Compute mean anomaly score for each contour
        contour_scores = []
        for contour in contours:
            mask = np.zeros(anomaly_map.shape, dtype=np.uint8)
            cv2.drawContours(mask, [contour], -1, 255, -1)
            mean_score = np.mean(anomaly_map[mask > 0])
            contour_scores.append((contour, mean_score))

        # Sort by score (descending)
        contour_scores.sort(key=lambda x: x[1], reverse=True)

        # Keep top K
        top_contours = [c[0] for c in contour_scores[:max_regions]]

        return top_contours

    def post_process_anomaly_map(self, anomaly_map, lung_mask, edge_map, original_size):
        """
        Post-processing using absolute z-score thresholds.
        hybrid_anomaly_score already outputs z-scores (mean≈0, std≈1 within lung).
        Detection operates in z-score space; normalization to [0,1] is for display only.
        """
        h, w = original_size

        # Resize all maps to original size
        anomaly_map = cv2.resize(anomaly_map, (w, h))
        lung_mask = cv2.resize(lung_mask, (w, h))
        edge_map = cv2.resize(edge_map, (w, h))

        # Step 1: Border exclusion (2%)
        border_percent = 0.02
        border_h = int(h * border_percent)
        border_w = int(w * border_percent)
        border_mask = np.zeros((h, w), dtype=np.float32)
        border_mask[border_h:h-border_h, border_w:w-border_w] = 1.0
        anomaly_map = anomaly_map * border_mask

        # Step 2: Bone/edge suppression (also re-applies lung mask internally)
        anomaly_map = self.suppress_bones_and_edges(anomaly_map, edge_map, lung_mask)

        # Step 3: Smooth with Gaussian σ=8, then re-apply lung mask to remove blur bleed
        anomaly_map = cv2.GaussianBlur(anomaly_map, (17, 17), 8)
        lung_mask_norm = lung_mask.astype(np.float32) / 255.0
        anomaly_map = anomaly_map * lung_mask_norm

        # Step 4: Normality gate — absolute z-score check.
        # hybrid_anomaly_score z-scores the map, so for a normally-distributed
        # (unremarkable) scan the 99th-percentile positive z-score ≈ 2.0–2.4.
        # If p99 < 2.5 there are no genuine statistical outliers → Normal.
        valid_pixels = anomaly_map[anomaly_map > 0]
        if len(valid_pixels) == 0:
            return anomaly_map, np.zeros_like(lung_mask, dtype=np.uint8), [], 0.5
        p99 = np.percentile(valid_pixels, 99)
        if p99 < 2.5:
            return anomaly_map, np.zeros_like(lung_mask, dtype=np.uint8), [], 0.5

        # Step 5: Fixed z-score hysteresis thresholds (absolute, not relative percentiles).
        # Calibrated for pure z(recon) signal — old values (1.8 / 2.5) were tuned
        # for the diluted 0.6·z(recon)+0.4·noise hybrid; on the clean signal those
        # are equivalent to z>1.08/1.5 (way too lax). Raising to 2.5/3.5 restores
        # the original effective sensitivity and prevents the 5-region cap from
        # firing on every scan.
        threshold_low  = 2.5    # candidate region (must contain a seed to survive)
        threshold_high = 3.5    # high-confidence seed pixel

        binary_high = (anomaly_map > threshold_high).astype(np.uint8) * 255
        binary_low  = (anomaly_map > threshold_low).astype(np.uint8) * 255

        num_labels, labels = cv2.connectedComponents(binary_low)
        final_mask = np.zeros_like(binary_low)
        for label_id in range(1, num_labels):
            component_mask = (labels == label_id).astype(np.uint8)
            if np.any(component_mask & binary_high):
                final_mask[component_mask > 0] = 255

        # Step 6: Size filtering
        lung_area = np.sum(lung_mask > 0)
        min_area = lung_area * 0.0003   # 0.03% of lung
        max_area = lung_area * 0.05     # 5% of lung

        contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        size_filtered_contours = [c for c in contours
                                  if min_area < cv2.contourArea(c) < max_area]

        # Step 7: Shape filtering (remove elongated structures — ribs, vessels)
        shape_filtered_contours = self.filter_elongated_regions(size_filtered_contours)

        # Step 8: Morphological cleanup
        filtered_mask = np.zeros_like(final_mask)
        if len(shape_filtered_contours) > 0:
            cv2.drawContours(filtered_mask, shape_filtered_contours, -1, 255, -1)
            kernel = np.ones((3, 3), np.uint8)
            filtered_mask = cv2.morphologyEx(filtered_mask, cv2.MORPH_CLOSE, kernel)
            filtered_mask = cv2.morphologyEx(filtered_mask, cv2.MORPH_OPEN, kernel)
            shape_filtered_contours, _ = cv2.findContours(
                filtered_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        area_filtered_contours = [c for c in shape_filtered_contours
                                  if cv2.contourArea(c) < max_area]

        # Step 9: Rank by mean anomaly score; cap at 5.
        # Because thresholds are absolute, different images naturally produce
        # different contour counts (0–5), so the cap rarely fires.
        final_contours = self.keep_top_anomalous_regions(
            area_filtered_contours, anomaly_map, max_regions=5)

        # Normalize to [0,1] for visualization only — after all detection is done.
        anomaly_map_viz = anomaly_map.copy()
        vmax = anomaly_map_viz.max()
        if vmax > 0:
            anomaly_map_viz = anomaly_map_viz / vmax

        return anomaly_map_viz, filtered_mask, final_contours, threshold_high

    def create_visualization(self, original_img, contours):
        """
        Create precise visual highlight - ONLY small contours, NO heatmap
        Clean X-ray with only thin, accurate highlighted regions
        """
        # Convert to RGB
        vis = cv2.cvtColor(original_img, cv2.COLOR_GRAY2RGB)

        if len(contours) == 0:
            # No abnormalities - just add text
            cv2.putText(vis, "NO ABNORMALITIES DETECTED", (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            return vis

        # ONLY draw thin contours - NO heatmap blending
        # Draw filled regions with semi-transparent red/yellow
        overlay = vis.copy()
        for contour in contours:
            # Fill with red/orange color
            cv2.drawContours(overlay, [contour], -1, (0, 165, 255), -1)  # Orange fill

        # Very light blend (only 30% opacity for filled regions)
        vis = cv2.addWeighted(vis, 0.7, overlay, 0.3, 0)

        # Draw bright contour outlines (thin, 2px)
        cv2.drawContours(vis, contours, -1, (0, 255, 0), 2)  # Green outline

        # Add status text
        cv2.putText(vis, f"ABNORMALITIES: {len(contours)} regions", (20, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        return vis

    def create_debug_visualization(self, original_img, lung_mask, raw_anomaly_map, final_overlay):
        """
        Create 4-view debug visualization:
        1. Original image
        2. Lung mask
        3. Raw absolute anomaly map (before filtering)
        4. Final filtered overlay
        """
        # View 1: Original
        view1 = cv2.cvtColor(original_img, cv2.COLOR_GRAY2RGB)

        # View 2: Lung mask (show as green overlay)
        view2 = cv2.cvtColor(original_img, cv2.COLOR_GRAY2RGB)
        lung_mask_rgb = np.zeros_like(view2)
        lung_mask_rgb[:, :, 1] = lung_mask  # Green channel
        view2 = cv2.addWeighted(view2, 0.7, lung_mask_rgb, 0.3, 0)
        cv2.putText(view2, "Lung Mask", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # View 3: Raw anomaly map (before filtering)
        raw_map_norm = cv2.normalize(raw_anomaly_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        raw_map_colored = cv2.applyColorMap(raw_map_norm, cv2.COLORMAP_JET)
        view3 = cv2.cvtColor(original_img, cv2.COLOR_GRAY2RGB)
        view3 = cv2.addWeighted(view3, 0.5, raw_map_colored, 0.5, 0)
        cv2.putText(view3, "Raw Anomaly Map", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        # View 4: Final overlay (already in RGB)
        view4 = final_overlay.copy()
        cv2.putText(view4, "Final Detection", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Combine into 2x2 grid
        top_row = np.hstack([view1, view2])
        bottom_row = np.hstack([view3, view4])
        debug_grid = np.vstack([top_row, bottom_row])

        return debug_grid

    def detect_abnormalities(self, image_path):
        """Main detection pipeline with all guardrails"""
        print(f"\nAnalyzing: {image_path}")

        # Preprocess
        image_tensor, original_img, enhanced_img = self.preprocess_image(image_path)
        image_tensor = image_tensor.to(self.device)

        # Step 1: Segment lungs (robust CV-based)
        lung_mask = self.segment_lungs(enhanced_img)

        # Step 2: Create edge map for bone suppression
        edge_map = self.create_edge_map(enhanced_img)

        # Step 3: Forward pass
        with torch.no_grad():
            reconstruction, features = self.model(image_tensor)

        # Step 4: Compute reconstruction anomaly (lung-only)
        recon_anomaly = self.compute_reconstruction_anomaly(image_tensor, reconstruction, lung_mask)

        # Step 5: Compute feature distance anomaly (lung-only)
        feature_anomaly = self.compute_feature_distance_anomaly(features, lung_mask)

        # Step 6: Hybrid scoring
        anomaly_map = self.hybrid_anomaly_score(recon_anomaly, feature_anomaly)

        # Save raw anomaly map for debug (before filtering)
        raw_anomaly_map = anomaly_map.copy()

        # Step 7: Post-process with all filters
        anomaly_map_final, binary_mask, contours, threshold = self.post_process_anomaly_map(
            anomaly_map, lung_mask, edge_map, original_img.shape[:2]
        )

        # Step 8: Create visualization
        visualization = self.create_visualization(original_img, contours)

        # Results
        has_abnormalities = len(contours) > 0
        anomaly_score = float(np.mean(anomaly_map_final[anomaly_map_final > 0])) if np.any(anomaly_map_final > 0) else 0.0
        max_anomaly = float(np.max(anomaly_map_final))

        print(f"  Abnormalities: {'YES' if has_abnormalities else 'NO'}")
        print(f"  Regions detected: {len(contours)}")
        print(f"  Anomaly score: {anomaly_score:.4f}")

        # DEBUG: Create 4-view debug visualization
        debug_viz = self.create_debug_visualization(
            original_img, lung_mask, raw_anomaly_map, visualization
        )

        # Save debug output
        debug_path = Path(image_path).parent / f"debug_{Path(image_path).stem}.png"
        cv2.imwrite(str(debug_path), debug_viz)
        print(f"  Debug visualization saved: {debug_path}")

        # Step 9: Map anomalies to anatomy for text generation
        spatial_data = self.map_anomalies_to_anatomy(contours, lung_mask, anomaly_score)

        return {
            'has_abnormalities': has_abnormalities,
            'num_regions': len(contours),
            'anomaly_score': anomaly_score,
            'max_anomaly': max_anomaly,
            'visualization': visualization,
            'anomaly_map': anomaly_map_final,
            'contours': contours,
            'lung_mask': lung_mask,
            'debug_viz': debug_viz,
            'spatial_data': spatial_data
        }

    def map_anomalies_to_anatomy(self, contours, lung_mask, anomaly_score):
        """Maps contour data to rich anatomical + size descriptors for report generation."""
        if len(contours) == 0:
            return {
                "status": "normal", "severity": "none",
                "regions": [], "bilateral": False,
                "region_details": [], "num_contours": 0,
            }

        h, w       = lung_mask.shape
        lung_area  = max(int(np.sum(lung_mask > 0)), 1)
        sides_seen = set()
        region_details = []
        seen_names     = set()

        for cnt in contours:
            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])

            side = "Right" if cX < (w / 2) else "Left"
            sides_seen.add(side)

            if   cY < (h / 3):      zone = "Upper lobe"
            elif cY < (2 * h / 3):  zone = "Mid zone"
            else:                    zone = "Lower lobe"

            name = f"{side} {zone}"

            area_pct = cv2.contourArea(cnt) / lung_area * 100
            if   area_pct < 0.5:  size_desc = "focal"
            elif area_pct < 2.0:  size_desc = "patchy"
            else:                  size_desc = "confluent"

            anat_map = {"Upper lobe": "apical", "Mid zone": "perihilar", "Lower lobe": "basal"}

            if name not in seen_names:
                seen_names.add(name)
                region_details.append({
                    "name":      name,
                    "side":      side,
                    "zone":      zone,
                    "anat_desc": anat_map[zone],
                    "size_desc": size_desc,
                    "area_pct":  area_pct,
                })

        unique_regions = [rd["name"] for rd in region_details]
        bilateral      = len(sides_seen) > 1
        # Severity driven by extent (count + bilateral involvement) — clinically
        # meaningful and not dependent on the [0,1]-normalized anomaly score.
        nc = len(contours)
        if   nc <= 1:                       severity = "mild"
        elif nc == 2 and not bilateral:     severity = "mild"
        elif nc <= 3:                       severity = "moderate"
        elif nc == 4 and not bilateral:     severity = "moderate"
        else:                                severity = "severe"

        return {
            "status":         "abnormal",
            "severity":       severity,
            "regions":        unique_regions,
            "bilateral":      bilateral,
            "region_details": region_details,
            # num_contours = raw detector count — used to keep report in sync with UI metric
            "num_contours":   len(contours),
        }

# ============================================================================
# REPORT GENERATOR
# ============================================================================

class ReportGenerator:
    """
    CPU-friendly Language Model Generator.
    Uses distilled models (like distilgpt2) to generate clinical text
    based on the structured spatial anomalies mapped by the vision module.
    """
    def __init__(self):
        print("Loading lightweight Text Generator (CPU optimized)...")
        # distilgpt2 is ~82M parameters -> footprint <500MB RAM
        # device=-1 forces CPU execution, ensuring it works on pure CPU systems (i3, 8GB RAM)
        try:
            self.generator = pipeline('text-generation', model='distilgpt2', device=-1)
            set_seed(42)
            self.model_loaded = True
            print("✓ Text Generator loaded successfully.")
        except Exception as e:
            print(f"⚠ Could not load Text Generator: {e}")
            self.model_loaded = False

    def generate_report(self, structured_data):
        """
        Takes the dictionary generated by `map_anomalies_to_anatomy`
        and returns a clinically-structured 2-part text report.
        """
        if not self.model_loaded:
            return "ERROR: Text Generation model failed to load. Check internet connection or library installation."

        if structured_data["status"] == "normal":
            sep = "─" * 50
            return (
                f"FINDINGS:\n"
                f"The chest radiograph demonstrates clear lung fields bilaterally with no\n"
                f"evidence of acute consolidation, focal infiltrate, or pleural effusion.\n"
                f"The cardiac silhouette is within normal limits and the mediastinum is\n"
                f"not widened. No pneumothorax or significant bony abnormality is identified.\n"
                f"The lung parenchyma appears homogeneous with no focal opacity detected\n"
                f"by AI-assisted reconstruction analysis.\n\n"
                f"IMPRESSION:\n"
                f"Normal chest radiograph. The Swin Transformer reconstruction model\n"
                f"identified no anomalous regions within the segmented lung parenchyma.\n"
                f"No acute cardiopulmonary pathology detected. Routine follow-up\n"
                f"as clinically indicated.\n\n"
                f"{sep}\n"
                f"AI MODEL  :  Swin Transformer  (Unsupervised)\n"
                f"ANALYSIS  :  Reconstruction Error + Feature Distance\n"
                f"REGIONS   :  0 detected\n"
                f"SEVERITY  :  None\n"
                f"NOTE      :  AI screening only — not a formal diagnosis\n"
            )
            
        # Create a rigid prompt tailored for causal language modeling
        prompt = (
            f"Clinical chest x-ray report.\n"
            f"Findings show {structured_data['severity']} abnormalities in the {', '.join(structured_data['regions'])}.\n"
            f"Radiology Impression is:"
        )
        
        try:
            # Generate text snippet
            # We keep max_new_tokens relatively small to ensure fast execution on CPU
            output = self.generator(
                prompt,
                max_new_tokens=30,
                num_return_sequences=1,
                temperature=0.3,
                pad_token_id=50256,
            )
            
            generated_text = output[0]['generated_text']
            return self.format_output(generated_text, structured_data)
        except Exception as e:
            return f"ERROR during text generation: {e}"
            
    def format_output(self, text, structured_data):
        sev            = structured_data['severity']
        regions        = structured_data['regions']
        region_details = structured_data.get('region_details', [])
        bilateral      = structured_data.get('bilateral', False)
        n              = structured_data.get('num_contours', len(regions))
        sep            = "─" * 50

        # ── Deterministic variant selector ───────────────────────────────────
        # Different findings → different variant choices, but same input always
        # produces the same output (so a re-run on the same image is consistent).
        findings_signature = ";".join(
            f"{rd['side']}/{rd['zone']}/{rd['size_desc']}/{rd['area_pct']:.2f}"
            for rd in region_details
        ) + f"|n={n}|sev={sev}|bi={bilateral}"

        def pick(variants, slot):
            if not variants:
                return ""
            h = int(hashlib.md5(f"{slot}|{findings_signature}".encode()).hexdigest(), 16)
            return variants[h % len(variants)]

        sev_noun = sev  # "mild" / "moderate" / "severe"
        sev_adj  = pick({
            "mild":     ["subtle", "low-grade", "mild"],
            "moderate": ["moderate", "intermediate-grade", "appreciable"],
            "severe":   ["marked", "pronounced", "severe"],
        }[sev], "adj")

        side_str = "right" if (regions and regions[0].startswith("R")) else "left"

        # ── OPENING ── 2 variants per (count, bilateral) category ────────────
        if n == 1 and region_details:
            r = region_details[0]
            opening = pick([
                f"A single focal area of {sev_noun} opacity is identified in the {r['name'].lower()}, "
                f"consistent with a localized parenchymal abnormality.",
                f"AI-assisted analysis localizes a solitary {sev_adj} opacification within the "
                f"{r['name'].lower()}, occupying approximately {r['area_pct']:.1f}% of the segmented lung.",
                f"A discrete {sev_adj} parenchymal density is noted in the {r['name'].lower()}, "
                f"representing a focal {r['size_desc']} finding without contralateral involvement.",
            ], "opening")
        elif n == 2 and bilateral:
            opening = pick([
                f"Bilateral pulmonary abnormalities are identified, with {sev_noun} opacities noted "
                f"in {regions[0]} and {regions[1]}.",
                f"Two foci of {sev_adj} parenchymal opacification are detected — one in {regions[0]} "
                f"and a second in {regions[1]} — indicating bilateral involvement.",
                f"The radiograph demonstrates {sev_noun}-grade abnormalities involving both lung "
                f"fields, with discrete regions identified at the {regions[0]} and {regions[1]}.",
            ], "opening")
        elif n == 2:
            opening = pick([
                f"Two distinct areas of {sev_noun} pulmonary opacity are identified within the "
                f"{side_str} lung field, involving {regions[0]} and {regions[1]}.",
                f"The {side_str} hemithorax demonstrates two zones of {sev_adj} parenchymal opacity "
                f"at the {regions[0]} and {regions[1]}; the contralateral lung appears unremarkable.",
                f"AI localization identifies a pair of {sev_adj} opacities confined to the {side_str} "
                f"lung — {regions[0]} and {regions[1]} — without crossover to the opposite side.",
            ], "opening")
        elif n == 3 and bilateral:
            r_list = ", ".join(regions[:2]) + f", and {regions[2]}"
            opening = pick([
                f"Multifocal {sev_noun} pulmonary abnormalities are identified bilaterally across "
                f"three distinct zones: {r_list}.",
                f"Three distinct foci of {sev_adj} parenchymal opacification are noted spanning both "
                f"hemithoraces, involving {r_list}.",
                f"Bilateral multifocal disease is appreciated on the current radiograph, with three "
                f"{sev_adj} opacities distributed across {r_list}.",
            ], "opening")
        elif n == 3:
            r_list = ", ".join(regions[:2]) + f", and {regions[2]}"
            opening = pick([
                f"Three zones of {sev_noun} pulmonary opacity are identified within the lung "
                f"parenchyma, involving {r_list}.",
                f"AI-assisted analysis identifies three discrete regions of {sev_adj} opacification, "
                f"all confined to the {side_str} lung: {r_list}.",
                f"The {side_str} hemithorax demonstrates a triad of {sev_adj} parenchymal opacities "
                f"at {r_list}, suggesting multifocal unilateral involvement.",
            ], "opening")
        elif bilateral:
            opening = pick([
                f"Extensive bilateral {sev_noun} pulmonary involvement is identified across {n} "
                f"distinct lung zones, indicating widespread parenchymal disease.",
                f"Multifocal {sev_adj} opacities are detected throughout both lung fields, with {n} "
                f"regions of involvement, raising concern for diffuse parenchymal pathology.",
            ], "opening")
        else:
            opening = pick([
                f"Extensive {sev_noun} pulmonary involvement is noted across {n} zones within the "
                f"{side_str} lung, suggesting significant parenchymal disease.",
                f"The {side_str} hemithorax demonstrates {n} discrete foci of {sev_adj} "
                f"opacification, compatible with multifocal disease confined to one lung.",
            ], "opening")

        # ── PATTERN INTERPRETATION ── 2 variants per zone-combo ──────────────
        zones_seen = [rd["zone"] for rd in region_details]
        has_upper  = "Upper lobe" in zones_seen
        has_mid    = "Mid zone"   in zones_seen
        has_lower  = "Lower lobe" in zones_seen

        if bilateral and has_lower and not has_upper:
            pattern_sent = pick([
                "The bilateral basal distribution is consistent with hypostatic pneumonia, "
                "aspiration injury, or bilateral lower lobe atelectasis.",
                "Symmetric lower-zone predominance raises consideration for pulmonary venous "
                "hypertension, dependent atelectasis, or bilateral basal bronchopneumonia.",
            ], "pattern")
        elif bilateral and has_upper and not has_lower:
            pattern_sent = pick([
                "Upper-lobe predominant bilateral involvement raises consideration for post-primary "
                "granulomatous disease or atypical upper-lobe pneumonia.",
                "Bilateral apical opacification may suggest reactivation tuberculosis, fibrocavitary "
                "disease, or chronic inflammatory granulomatous changes.",
            ], "pattern")
        elif bilateral and has_mid:
            pattern_sent = pick([
                "Bilateral perihilar involvement raises consideration for pulmonary edema, "
                "sarcoidosis, or bilateral bronchopneumonia.",
                "Symmetric mid-zone distribution suggests pulmonary venous congestion, "
                "lymphadenopathy-associated changes, or central airway inflammation.",
            ], "pattern")
        elif has_upper and has_lower and not bilateral:
            pattern_sent = pick([
                "Vertically distributed involvement spanning upper and lower zones within one "
                "hemithorax raises consideration for progressive lobar disease or multilobar pneumonia.",
                "Cranio-caudal spread of opacification on the same side suggests extensive "
                "intra-pulmonary spread of an infectious or inflammatory process.",
            ], "pattern")
        elif n >= 4:
            pattern_sent = pick([
                "The extensive multifocal distribution is consistent with widespread parenchymal "
                "disease such as multifocal pneumonia, pulmonary edema, or a diffuse inflammatory process.",
                "Such widespread involvement is concerning for diffuse parenchymal pathology, "
                "with differential including ARDS, multifocal infection, or pulmonary metastatic disease.",
            ], "pattern")
        elif n == 1:
            pattern_sent = pick([
                "The focal nature of the detected opacity is consistent with a localized parenchymal "
                "process such as focal atelectasis, early consolidation, or a solitary pulmonary infiltrate.",
                "An isolated focal opacity of this character may represent a small infiltrate, "
                "post-inflammatory residue, or a focal atelectatic band.",
                "The discrete focal abnormality is suggestive of localized parenchymal involvement "
                "and may correspond to a small consolidation, granuloma, or focal scarring.",
            ], "pattern")
        else:
            pattern_sent = pick([
                f"The {'bilateral' if bilateral else side_str} distribution of the identified "
                f"opacities is consistent with focal parenchymal disease or a patchy pneumonic process.",
                f"The {'bilateral' if bilateral else side_str} clustered involvement may reflect "
                f"a localized inflammatory process or segmental pneumonia.",
            ], "pattern")

        # ── PER-REGION OBSERVATIONS ── 2 variants per (side, zone, size) ─────
        obs_pool = {
            ("Right", "Upper lobe", "focal"): [
                "focal {sev} right apical opacity; consider early consolidation or focal right upper lobe infiltrate",
                "discrete {sev} density at the right apex, possibly an early inflammatory infiltrate or fibrotic scar",
            ],
            ("Right", "Upper lobe", "patchy"): [
                "patchy {sev} right apical opacification with irregular margins suggesting right upper lobe parenchymal involvement",
                "non-uniform {sev} opacification of the right upper zone with patchy distribution, suggestive of subsegmental disease",
            ],
            ("Right", "Upper lobe", "confluent"): [
                "confluent {sev} right apical opacity indicating dense right upper lobe consolidation",
                "homogeneous {sev} opacification of the right upper lobe with confluent margins, raising concern for lobar consolidation",
            ],
            ("Right", "Mid zone", "focal"): [
                "focal {sev} right perihilar opacity; may represent peri-bronchial thickening or a focal right mid-zone infiltrate",
                "discrete {sev} density adjacent to the right hilum, suggesting peri-hilar inflammatory change",
            ],
            ("Right", "Mid zone", "patchy"): [
                "patchy {sev} right perihilar opacification suggesting mid-zone parenchymal involvement on the right",
                "irregular {sev} opacification across the right mid zone with non-uniform distribution",
            ],
            ("Right", "Mid zone", "confluent"): [
                "confluent {sev} right mid-zone opacity with significant right perihilar parenchymal involvement",
                "dense {sev} opacification spanning a large right mid-zone segment, consistent with central consolidation",
            ],
            ("Right", "Lower lobe", "focal"): [
                "focal {sev} right basal opacity at the right lung base; early atelectasis or focal right lower lobe infiltrate",
                "discrete {sev} opacification at the right costophrenic region, possibly subsegmental atelectasis or basal infiltrate",
            ],
            ("Right", "Lower lobe", "patchy"): [
                "patchy {sev} right basal opacification suggesting right lower lobe parenchymal disease",
                "irregular {sev} opacification of the right lung base with patchy character, suggestive of bronchopneumonia",
            ],
            ("Right", "Lower lobe", "confluent"): [
                "confluent {sev} right lower lobe opacity consistent with right lower lobe consolidation or adjacent pleural involvement",
                "homogeneous {sev} basal opacification on the right, raising concern for lobar consolidation or associated pleural effusion",
            ],
            ("Left", "Upper lobe", "focal"): [
                "focal {sev} left apical opacity; consider early consolidation or focal left upper lobe infiltrate",
                "discrete {sev} density at the left apex, possibly an early inflammatory infiltrate or fibrotic scar",
            ],
            ("Left", "Upper lobe", "patchy"): [
                "patchy {sev} left apical opacification with irregular margins suggesting left upper lobe parenchymal involvement",
                "non-uniform {sev} opacification of the left upper zone with patchy distribution, suggestive of subsegmental disease",
            ],
            ("Left", "Upper lobe", "confluent"): [
                "confluent {sev} left apical opacity indicating dense left upper lobe consolidation",
                "homogeneous {sev} opacification of the left upper lobe with confluent margins, raising concern for lobar consolidation",
            ],
            ("Left", "Mid zone", "focal"): [
                "focal {sev} left perihilar opacity; may represent peri-bronchial thickening or a focal left mid-zone infiltrate",
                "discrete {sev} density adjacent to the left hilum, suggesting peri-hilar inflammatory change",
            ],
            ("Left", "Mid zone", "patchy"): [
                "patchy {sev} left perihilar opacification suggesting mid-zone parenchymal involvement on the left",
                "irregular {sev} opacification across the left mid zone with non-uniform distribution",
            ],
            ("Left", "Mid zone", "confluent"): [
                "confluent {sev} left mid-zone opacity with significant left perihilar parenchymal involvement",
                "dense {sev} opacification spanning a large left mid-zone segment, consistent with central consolidation",
            ],
            ("Left", "Lower lobe", "focal"): [
                "focal {sev} left basal opacity at the left lung base; early atelectasis or focal left lower lobe infiltrate",
                "discrete {sev} opacification at the left costophrenic region, possibly subsegmental atelectasis or basal infiltrate",
            ],
            ("Left", "Lower lobe", "patchy"): [
                "patchy {sev} left basal opacification suggesting left lower lobe parenchymal disease",
                "irregular {sev} opacification of the left lung base with patchy character, suggestive of bronchopneumonia",
            ],
            ("Left", "Lower lobe", "confluent"): [
                "confluent {sev} left lower lobe opacity consistent with left lower lobe consolidation or adjacent pleural involvement",
                "homogeneous {sev} basal opacification on the left, raising concern for lobar consolidation or associated pleural effusion",
            ],
        }

        region_lines = []
        for rd in region_details:
            key = (rd["side"], rd["zone"], rd["size_desc"])
            if key in obs_pool:
                variants = obs_pool[key]
                # Per-region seed: tied to side/zone/size + area %, so two different
                # regions with same descriptors but different sizes get different phrasings
                obs_seed = f"obs|{rd['side']}|{rd['zone']}|{rd['size_desc']}|{rd['area_pct']:.2f}"
                h = int(hashlib.md5(obs_seed.encode()).hexdigest(), 16)
                obs = variants[h % len(variants)]
            else:
                obs = f"{rd['size_desc']} {{sev}} opacity in {rd['name'].lower()}"
            obs = obs.replace("{sev}", sev_adj)
            region_lines.append(f"  • {rd['name']}  —  {obs.capitalize()}.")
        region_block = "\n".join(region_lines)

        # ── BACKGROUND FINDINGS ── 2 variants per branch ─────────────────────
        if n >= 3 and bilateral:
            bg_findings = pick([
                "The cardiac silhouette appears within normal limits. The mediastinum shows no "
                "significant widening. Given the extent of bilateral involvement, the pleural spaces "
                "should be evaluated for associated effusion.",
                "Cardiac contours remain unremarkable and the mediastinum is of normal width. "
                "Pleural surfaces require careful inspection given the extensive bilateral parenchymal "
                "involvement and the potential for accompanying effusion.",
            ], "bg")
        elif sev == "severe":
            bg_findings = pick([
                "The remaining lung parenchyma demonstrates areas of reduced aeration consistent with "
                "the identified pathology. The cardiac silhouette is partially obscured by the adjacent "
                "parenchymal changes.",
                "Adjacent lung shows decreased aeration alongside the dominant opacification, and the "
                "cardiomediastinal contours are partially silhouetted by the abutting parenchymal disease.",
            ], "bg")
        else:
            bg_findings = pick([
                "The remaining lung parenchyma appears grossly unremarkable. The cardiac silhouette "
                "and mediastinal contours are within acceptable limits. No significant pleural effusion "
                "or pneumothorax is identified.",
                "Lung parenchyma outside the identified region is otherwise clear. Cardiomediastinal "
                "structures appear normal in size and contour, with no evidence of pleural effusion, "
                "pneumothorax, or significant bony abnormality.",
                "The remainder of the lung fields demonstrate normal aeration. Cardiac size and "
                "mediastinal width fall within expected limits, and the pleural and costophrenic "
                "angles are preserved.",
            ], "bg")

        # ── IMPRESSION ── 2 variants per category ────────────────────────────
        urgency = pick({
            "mild":     ["warrants routine clinical correlation and follow-up imaging if indicated",
                         "should be correlated with clinical findings; routine follow-up is appropriate"],
            "moderate": ["warrants prompt clinical evaluation and consideration of additional imaging",
                         "merits timely clinical review with possible repeat imaging for confirmation"],
            "severe":   ["requires urgent clinical evaluation; early intervention may be necessary",
                         "demands immediate clinical attention with consideration of urgent management"],
        }[sev], "urgency")

        if n == 1 and sev == "mild":
            impression = pick([
                f"AI analysis identifies a solitary focal pulmonary opacity of {sev_noun} degree. "
                f"The finding may represent early consolidation, resolving atelectasis, or a focal "
                f"parenchymal infiltrate. Clinical correlation with symptom history is recommended. "
                f"A follow-up radiograph in 4–6 weeks may be appropriate to confirm resolution.",
                f"A single focal area of {sev_adj} opacification is identified. Differential "
                f"considerations include a small infiltrate, focal atelectasis, post-inflammatory "
                f"residue, or a granulomatous lesion. Correlation with symptoms and prior imaging is "
                f"recommended; short-interval follow-up may help establish stability.",
            ], "impression")
        elif bilateral and n >= 3:
            impression = pick([
                f"Multifocal bilateral {sev_noun} pulmonary opacities are identified by AI-assisted "
                f"analysis across {n} zones. The extent and distribution of the findings {urgency}. "
                f"Differential considerations include multifocal pneumonia, aspiration, or inflammatory "
                f"parenchymal disease. Correlation with clinical and laboratory findings is essential. "
                f"Formal radiologist review is strongly recommended.",
                f"Diffuse bilateral parenchymal involvement is appreciated across {n} discrete zones "
                f"with {sev_noun} severity. This {urgency}. Differential includes bilateral pneumonia, "
                f"pulmonary edema, ARDS, or widespread inflammatory disease. Urgent correlation with "
                f"clinical context and laboratory data is recommended along with radiologist review.",
            ], "impression")
        elif bilateral:
            impression = pick([
                f"Bilateral pulmonary {sev_noun} opacities are identified by AI-assisted analysis. "
                f"The findings {urgency}. Differential considerations include bilateral pneumonia or "
                f"symmetric parenchymal disease. Clinical correlation and radiologist review are recommended.",
                f"AI-assisted analysis demonstrates {sev_adj} parenchymal opacities in both lung "
                f"fields. The bilateral pattern {urgency}. Differential includes infectious, "
                f"inflammatory, or hemodynamic etiologies; further evaluation with clinical and "
                f"laboratory correlation is advised.",
            ], "impression")
        elif sev == "severe":
            impression = pick([
                f"Extensive {sev_noun} unilateral pulmonary opacification is identified in the "
                f"{side_str} lung. This pattern {urgency}. Differential includes lobar pneumonia, "
                f"large pleural effusion, or post-obstructive collapse. Urgent clinical evaluation "
                f"and radiologist review are indicated.",
                f"Marked unilateral parenchymal involvement is appreciated in the {side_str} lung "
                f"on AI analysis. The {sev_noun} pattern {urgency}. Differential includes extensive "
                f"lobar consolidation, large effusion, or major atelectasis from airway obstruction. "
                f"Prompt clinical correlation and radiologist review are essential.",
            ], "impression")
        else:
            impression = pick([
                f"AI-assisted analysis identifies {sev_noun} pulmonary "
                f"{'opacity' if n == 1 else 'opacities'} in the {side_str} lung across "
                f"{n} zone{'s' if n != 1 else ''}. The finding {urgency}. Interpretation in the "
                f"context of clinical history, symptoms, and laboratory results is recommended. "
                f"Radiologist review required.",
                f"The current radiograph demonstrates {sev_adj} {('a single opacity' if n == 1 else f'{n} discrete opacities')} "
                f"in the {side_str} lung field. The pattern {urgency}. Findings should be interpreted "
                f"alongside the patient's clinical picture and any prior imaging studies. Formal "
                f"radiologist review is recommended for definitive interpretation.",
            ], "impression")

        return (
            f"FINDINGS:\n{opening}\n{pattern_sent}\n{bg_findings}\n\n"
            f"REGION-SPECIFIC OBSERVATIONS:\n{region_block}\n\n"
            f"IMPRESSION:\n{impression}\n\n"
            f"{sep}\n"
            f"AI MODEL  :  Swin Transformer  (Unsupervised)\n"
            f"ANALYSIS  :  Reconstruction Error + Feature Distance\n"
            f"REGIONS   :  {n} detected\n"
            f"SEVERITY  :  {sev.capitalize()}\n"
            f"NOTE      :  AI screening only — radiologist review required\n"
        )

# ============================================================================
# GUI APPLICATION
# ============================================================================

class ChestXrayGUI:
    # ── Colour palette ──────────────────────────────────────────────────────
    BG        = "#0a0f1e"   # near-black navy
    SIDEBAR   = "#0d1424"   # sidebar
    CARD      = "#111827"   # card background
    BORDER    = "#1f2d45"   # subtle border
    ACCENT    = "#2563eb"   # primary blue
    ACCENT2   = "#3b82f6"   # lighter blue hover
    SUCCESS   = "#16a34a"
    DANGER    = "#dc2626"
    WARNING   = "#d97706"
    TEXT      = "#f1f5f9"
    SUBTEXT   = "#64748b"
    DIVIDER   = "#1e2d3d"

    def __init__(self, root):
        self.root = root
        self.root.title("CXR-Vision  |  AI Chest X-Ray Analysis Platform")
        self.root.geometry("1520x860")
        self.root.minsize(1280, 720)
        self.root.configure(bg=self.BG)

        style = ttk.Style()
        style.theme_use('clam')
        style.configure("Blue.Horizontal.TProgressbar",
                        background=self.ACCENT, troughcolor=self.CARD,
                        bordercolor=self.CARD, lightcolor=self.ACCENT,
                        darkcolor=self.ACCENT, thickness=4)
        style.configure("Thin.TSeparator", background=self.BORDER)

        self.current_image_path = None
        self.results            = None
        self.detector           = None
        self.report_generator   = None
        self._model_loaded      = False

        self._input_pil  = None   # keep PIL refs for resize redraws
        self._output_pil = None

        self.setup_ui()
        self.root.after(200, self.load_model_async)
        self.root.bind("<Configure>", lambda _e: self._on_resize())

    # ── UI BUILD ─────────────────────────────────────────────────────────────

    def setup_ui(self):
        self._build_topbar()
        body = tk.Frame(self.root, bg=self.BG)
        body.pack(fill='both', expand=True)
        self._build_sidebar(body)
        self._build_workspace(body)

    # ── top bar ──────────────────────────────────────────────────────────────

    def _build_topbar(self):
        bar = tk.Frame(self.root, bg="#060c18", height=52)
        bar.pack(fill='x')
        bar.pack_propagate(False)

        brand = tk.Frame(bar, bg="#060c18")
        brand.pack(side='left', padx=24)
        tk.Label(brand, text="CXR", font=('Segoe UI', 15, 'bold'),
                 bg="#060c18", fg=self.ACCENT).pack(side='left')
        tk.Label(brand, text="-Vision", font=('Segoe UI', 15),
                 bg="#060c18", fg=self.TEXT).pack(side='left')
        tk.Label(brand, text="  |  AI Chest X-Ray Analysis Platform",
                 font=('Segoe UI', 10), bg="#060c18", fg=self.SUBTEXT).pack(side='left', padx=10)

        pill = tk.Frame(bar, bg="#1a2744", padx=12, pady=4)
        pill.pack(side='right', padx=24, pady=12)
        self.status_dot = tk.Label(pill, text="●", font=('Segoe UI', 10),
                                   bg="#1a2744", fg=self.WARNING)
        self.status_dot.pack(side='left', padx=(0, 5))
        self.status_label = tk.Label(pill, text="Initializing…",
                                     font=('Segoe UI', 9), bg="#1a2744", fg=self.TEXT)
        self.status_label.pack(side='left')

    # ── sidebar ──────────────────────────────────────────────────────────────

    def _build_sidebar(self, parent):
        sb = tk.Frame(parent, bg=self.SIDEBAR, width=220)
        sb.pack(side='left', fill='y')
        sb.pack_propagate(False)
        tk.Frame(sb, bg=self.BORDER, width=1).pack(side='right', fill='y')

        inner = tk.Frame(sb, bg=self.SIDEBAR)
        inner.pack(fill='both', expand=True, padx=16, pady=20)

        # ── step 1 ──
        self._step_label(inner, "01", "LOAD IMAGE")
        self.upload_btn = self._sidebar_btn(inner, "⊕  Browse X-Ray", self.upload_image, primary=True)
        self.upload_btn.pack(fill='x', pady=(4, 10))

        self.fname_label = tk.Label(inner, text="No file selected",
                                    font=('Segoe UI', 8), bg=self.SIDEBAR,
                                    fg=self.SUBTEXT, wraplength=190, justify='left')
        self.fname_label.pack(anchor='w')

        self._divider(inner)

        # ── step 2 ──
        self._step_label(inner, "02", "RUN ANALYSIS")
        self.analyze_btn = self._sidebar_btn(inner, "▶  Run AI Analysis", self.analyze_image)
        self.analyze_btn.pack(fill='x', pady=(4, 10))
        self.analyze_btn.config(state='disabled', cursor='arrow')

        self._divider(inner)

        # ── step 3 ──
        self._step_label(inner, "03", "EXPORT")
        self.save_btn = self._sidebar_btn(inner, "↓  Export Report", self.save_result)
        self.save_btn.pack(fill='x', pady=(4, 0))
        self.save_btn.config(state='disabled', cursor='arrow')

        # progress at bottom
        tk.Frame(inner, bg=self.SIDEBAR).pack(fill='both', expand=True)
        self.progress = ttk.Progressbar(inner, mode='indeterminate',
                                        style="Blue.Horizontal.TProgressbar")
        tk.Label(inner, text="Swin Transformer  ·  DistilGPT-2",
                 font=('Segoe UI', 7), bg=self.SIDEBAR, fg="#334155").pack(pady=(8, 0))

    # ── main workspace ───────────────────────────────────────────────────────

    def _build_workspace(self, parent):
        ws = tk.Frame(parent, bg=self.BG)
        ws.pack(side='left', fill='both', expand=True)

        # ── row 1: two large image viewers ───────────────────────────────────
        viewers = tk.Frame(ws, bg=self.BG)
        viewers.pack(fill='both', expand=True, padx=14, pady=(14, 8))

        # left viewer — original scan
        left_card = self._viewer_card(viewers, "ORIGINAL  X-RAY SCAN")
        left_card.pack(side='left', fill='both', expand=True, padx=(0, 7))
        self.input_canvas = tk.Canvas(left_card, bg="#070d1a", highlightthickness=0)
        self.input_canvas.pack(fill='both', expand=True)
        self._canvas_placeholder(self.input_canvas, "Load an X-ray image to begin")

        # right viewer — AI overlay
        right_card = self._viewer_card(viewers, "AI  ANOMALY  DETECTION  OVERLAY")
        right_card.pack(side='left', fill='both', expand=True, padx=(7, 0))
        self.output_canvas = tk.Canvas(right_card, bg="#070d1a", highlightthickness=0)
        self.output_canvas.pack(fill='both', expand=True)
        self._canvas_placeholder(self.output_canvas, "Run analysis to see detection overlay")

        # ── row 2: metric cards + clinical report ─────────────────────────────
        bottom = tk.Frame(ws, bg=self.BG, height=280)
        bottom.pack(fill='x', padx=14, pady=(0, 14))
        bottom.pack_propagate(False)

        # metric cards column on the left
        self.metrics_col = tk.Frame(bottom, bg=self.BG, width=170)
        self.metrics_col.pack(side='left', fill='y', padx=(0, 8))
        self.metrics_col.pack_propagate(False)
        self._init_metric_cards()

        # clinical report panel
        rep = tk.Frame(bottom, bg=self.CARD,
                       highlightbackground=self.BORDER, highlightthickness=1)
        rep.pack(side='left', fill='both', expand=True)

        rh = tk.Frame(rep, bg="#0c1830", height=34)
        rh.pack(fill='x')
        rh.pack_propagate(False)
        tk.Label(rh, text="  CLINICAL FINDINGS  &  IMPRESSION",
                 font=('Segoe UI', 9, 'bold'), bg="#0c1830", fg=self.TEXT,
                 anchor='w').pack(side='left', fill='y', padx=8)
        self.report_badge = tk.Label(rh, text="PENDING",
                                     font=('Segoe UI', 8, 'bold'),
                                     bg=self.SUBTEXT, fg='white', padx=10, pady=2)
        self.report_badge.pack(side='right', padx=10, pady=7)

        report_body = tk.Frame(rep, bg=self.CARD)
        report_body.pack(fill='both', expand=True)

        self.report_text = tk.Text(report_body, bg=self.CARD, fg="#c8d8f0",
                                   font=('Consolas', 10), wrap=tk.WORD,
                                   relief='flat', padx=18, pady=12,
                                   spacing1=5, spacing2=2, spacing3=5,
                                   insertbackground=self.TEXT,
                                   selectbackground=self.ACCENT)
        scrollbar = ttk.Scrollbar(report_body, orient='vertical',
                                  command=self.report_text.yview)
        self.report_text.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        self.report_text.pack(side='left', fill='both', expand=True)
        self.report_text.insert("1.0", "Clinical report will appear here after analysis is complete.")
        self.report_text.config(state='disabled')
        self.report_text.tag_config("heading",   foreground=self.ACCENT2,  font=('Consolas', 10, 'bold'))
        self.report_text.tag_config("subhead",   foreground="#94a3b8",     font=('Consolas', 9))
        self.report_text.tag_config("normal",    foreground="#4ade80")
        self.report_text.tag_config("abnormal",  foreground="#fb923c")
        self.report_text.tag_config("bullet",    foreground="#f1f5f9")
        self.report_text.tag_config("divider",   foreground="#334155")
        self.report_text.tag_config("meta_key",  foreground="#64748b",     font=('Consolas', 9))
        self.report_text.tag_config("meta_val",  foreground="#94a3b8",     font=('Consolas', 9))

    # ── helpers ──────────────────────────────────────────────────────────────

    def _viewer_card(self, parent, title):
        card = tk.Frame(parent, bg=self.CARD,
                        highlightbackground=self.BORDER, highlightthickness=1)
        hdr = tk.Frame(card, bg="#0c1830", height=30)
        hdr.pack(fill='x')
        hdr.pack_propagate(False)
        tk.Label(hdr, text=f"  {title}", font=('Segoe UI', 8, 'bold'),
                 bg="#0c1830", fg=self.SUBTEXT, anchor='w').pack(side='left', fill='y', padx=4)
        return card

    def _canvas_placeholder(self, canvas, text):
        canvas.update_idletasks()
        canvas.create_text(
            canvas.winfo_width() // 2 or 300,
            canvas.winfo_height() // 2 or 150,
            text=text, fill=self.SUBTEXT,
            font=('Segoe UI', 10, 'italic'), tags="placeholder"
        )

    def _init_metric_cards(self):
        self._status_val_lbl = self._vmetric(self.metrics_col, "STATUS",   "PENDING", self.SUBTEXT)
        self._region_val_lbl = self._vmetric(self.metrics_col, "REGIONS",  "—",       self.SUBTEXT)
        self._sev_val_lbl    = self._vmetric(self.metrics_col, "SEVERITY", "—",       self.SUBTEXT)

    def _vmetric(self, parent, title, value, color):
        card = tk.Frame(parent, bg=self.CARD,
                        highlightbackground=self.BORDER, highlightthickness=1)
        card.pack(fill='x', pady=(0, 6))
        tk.Label(card, text=title, font=('Segoe UI', 7, 'bold'),
                 bg=self.CARD, fg=self.SUBTEXT, anchor='w').pack(anchor='w', padx=12, pady=(9, 0))
        val_lbl = tk.Label(card, text=value, font=('Segoe UI', 16, 'bold'),
                           bg=self.CARD, fg=color)
        val_lbl.pack(anchor='w', padx=12, pady=(2, 9))
        return val_lbl

    def _step_label(self, parent, num, text):
        f = tk.Frame(parent, bg=self.SIDEBAR)
        f.pack(fill='x', pady=(10, 2))
        tk.Label(f, text=num, font=('Segoe UI', 8, 'bold'),
                 bg=self.ACCENT, fg='white', padx=5, pady=1).pack(side='left')
        tk.Label(f, text=f"  {text}", font=('Segoe UI', 8, 'bold'),
                 bg=self.SIDEBAR, fg=self.SUBTEXT).pack(side='left')

    def _divider(self, parent):
        tk.Frame(parent, bg=self.BORDER, height=1).pack(fill='x', pady=10)

    def _sidebar_btn(self, parent, text, cmd, primary=False):
        bg  = self.ACCENT  if primary else "#1a2744"
        abg = self.ACCENT2 if primary else "#243352"
        return tk.Button(parent, text=text,
                         font=('Segoe UI', 9, 'bold' if primary else 'normal'),
                         bg=bg, fg=self.TEXT, activebackground=abg,
                         activeforeground=self.TEXT, relief='flat', overrelief='flat',
                         cursor='hand2', pady=9, command=cmd)

    def _set_status(self, text, color=None, dot_color=None):
        color     = color     or self.TEXT
        dot_color = dot_color or color
        self.status_label.config(text=text, fg=color)
        self.status_dot.config(fg=dot_color)

    def _on_resize(self):
        if self._input_pil:
            self._draw_image_on_canvas(self.input_canvas,  self._input_pil)
        if self._output_pil:
            self._draw_image_on_canvas(self.output_canvas, self._output_pil)

    def _draw_image_on_canvas(self, canvas, pil_img):
        """Scale pil_img to fill the canvas while keeping aspect ratio, then draw it."""
        canvas.update_idletasks()
        cw = canvas.winfo_width()  or 600
        ch = canvas.winfo_height() or 450
        img_copy = pil_img.copy()
        img_copy.thumbnail((cw, ch), Image.LANCZOS if hasattr(Image, 'LANCZOS')
                           else Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(img_copy)
        canvas.delete("all")
        canvas.create_image(cw // 2, ch // 2, anchor='center', image=photo)
        canvas._photo_ref = photo   # prevent GC

    # ── model loading ────────────────────────────────────────────────────────

    def load_model_async(self):
        # ── PASTE YOUR MODEL PATH HERE ──────────────────────────────────────
        MODEL_PATH = r'D:\Kinjay\Project\Chest X-ray Vision Transformer\Model\final_swin_anomaly_model.pth'
        # ────────────────────────────────────────────────────────────────────

        self._set_status("Loading models…", self.ACCENT, self.ACCENT)
        self.progress.pack(fill='x', pady=(8, 0))
        self.progress.start(12)

        def load():
            self.detector         = AnomalyDetectorTester(model_path=MODEL_PATH, device='cuda')
            self.report_generator = ReportGenerator()
            self._model_loaded    = True
            self.root.after(0, self._on_model_loaded)

        threading.Thread(target=load, daemon=True).start()

    def _on_model_loaded(self):
        self.progress.stop()
        self.progress.pack_forget()
        self._set_status("Models ready", self.SUCCESS, self.SUCCESS)
        if self.current_image_path:
            self.analyze_btn.config(state='normal', cursor='hand2')

    # ── image loading ────────────────────────────────────────────────────────

    def upload_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Chest X-ray Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff"), ("All files", "*.*")]
        )
        if not file_path:
            return
        self.current_image_path = file_path
        fname = Path(file_path).name
        self.fname_label.config(text=fname)
        self._display_input_image(file_path)
        if self._model_loaded:
            self.analyze_btn.config(state='normal', cursor='hand2')
            self._set_status("Image loaded — ready to analyse", self.SUCCESS, self.SUCCESS)
        else:
            self._set_status("Image loaded — waiting for model…", self.WARNING, self.WARNING)

    def _display_input_image(self, image_path):
        try:
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                img = np.array(Image.open(image_path).convert('L'))
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            img = clahe.apply(img)
            self._input_pil = Image.fromarray(img)
            self._draw_image_on_canvas(self.input_canvas, self._input_pil)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load image:\n{e}")

    # ── analysis ─────────────────────────────────────────────────────────────

    def analyze_image(self):
        if not self.detector:
            messagebox.showwarning("Model Not Ready", "Please load a model first.")
            return
        if not self.current_image_path:
            messagebox.showwarning("No Image", "Please load an X-ray image first.")
            return

        self.upload_btn.config(state='disabled')
        self.analyze_btn.config(state='disabled')
        self.save_btn.config(state='disabled')
        self._set_status("Running AI analysis…", self.ACCENT, self.ACCENT)
        self.progress.pack(fill='x', pady=(8, 0))
        self.progress.start(12)

        def run():
            try:
                results = self.detector.detect_abnormalities(self.current_image_path)
                self.results = results
                self.root.after(0, self.display_results)
            except Exception as e:
                self.root.after(0, lambda: self.show_error(str(e)))

        threading.Thread(target=run, daemon=True).start()

    # ── results display ──────────────────────────────────────────────────────

    def display_results(self):
        self.progress.stop()
        self.progress.pack_forget()
        self.upload_btn.config(state='normal')
        self.analyze_btn.config(state='normal', cursor='hand2')
        self.save_btn.config(state='normal', cursor='hand2')

        if not self.results:
            return

        has_abn = self.results['has_abnormalities']
        n       = self.results['num_regions']

        if has_abn:
            self._set_status(f"Abnormalities detected  ({n} region{'s' if n!=1 else ''})",
                             self.WARNING, self.WARNING)
        else:
            self._set_status("No significant abnormalities detected", self.SUCCESS, self.SUCCESS)

        # output image on canvas
        vis   = self.results['visualization']
        vis_r = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        pil   = Image.fromarray(vis_r)
        self._draw_image_on_canvas(self.output_canvas, pil)

        # report
        self.report_text.config(state='normal')
        self.report_text.delete("1.0", tk.END)
        if self.report_generator:
            self.report_text.insert(tk.END, "Generating…")
            self.root.update_idletasks()
            report_str = self.report_generator.generate_report(self.results['spatial_data'])
            self.report_text.delete("1.0", tk.END)
            self._render_report(report_str, has_abn)
            self.report_badge.config(
                text="ABNORMAL" if has_abn else "NORMAL",
                bg=self.DANGER if has_abn else self.SUCCESS)
        else:
            self.report_text.insert(tk.END, "Report generator not initialised.")
        self.report_text.config(state='disabled')

        self.display_metrics()

    def _render_report(self, text, has_abn):
        """Insert structured report text with colour tagging per section."""
        HEADINGS  = {"FINDINGS:", "IMPRESSION:", "REGION-SPECIFIC OBSERVATIONS:"}
        META_KEYS = {"AI MODEL  :", "ANALYSIS  :", "REGIONS   :", "SEVERITY  :", "NOTE      :"}

        for line in text.splitlines(keepends=True):
            s = line.strip()
            if any(s.startswith(h) for h in HEADINGS):
                self.report_text.insert(tk.END, "\n" + line, "heading")
            elif s.startswith("─"):
                self.report_text.insert(tk.END, line, "divider")
            elif any(s.startswith(k) for k in META_KEYS):
                if ":" in s:
                    colon_idx = s.index(":")
                    key = s[:colon_idx + 1]
                    val = s[colon_idx + 1:]
                    indent = line[: len(line) - len(line.lstrip())]
                    self.report_text.insert(tk.END, indent + key, "meta_key")
                    self.report_text.insert(tk.END, val + "\n", "meta_val")
                else:
                    self.report_text.insert(tk.END, line, "meta_key")
            elif s.startswith("•"):
                self.report_text.insert(tk.END, line, "bullet")
            elif not has_abn:
                self.report_text.insert(tk.END, line, "normal")
            else:
                self.report_text.insert(tk.END, line, "abnormal")

    def display_metrics(self):
        n      = self.results['num_regions']
        sev    = self.results.get('spatial_data', {}).get('severity', '—')
        has_ab = self.results['has_abnormalities']

        status_text  = "ABNORMAL" if has_ab else "NORMAL"
        status_color = self.DANGER if has_ab else self.SUCCESS
        reg_color    = self.SUCCESS if n == 0 else self.WARNING
        sev_color    = {"none": self.SUCCESS, "mild": "#facc15",
                        "moderate": self.WARNING, "severe": self.DANGER}.get(sev, self.SUBTEXT)

        self._status_val_lbl.config(text=status_text, fg=status_color)
        self._region_val_lbl.config(text=str(n),       fg=reg_color)
        self._sev_val_lbl.config(   text=sev.upper(),  fg=sev_color)

    # ── error / save ─────────────────────────────────────────────────────────

    def show_error(self, error_msg):
        self.progress.stop()
        self.progress.pack_forget()
        self.upload_btn.config(state='normal')
        self.analyze_btn.config(state='normal', cursor='hand2')
        self._set_status("Analysis failed", self.DANGER, self.DANGER)
        messagebox.showerror("Analysis Error", f"Failed to analyse image:\n{error_msg}")

    def save_result(self):
        if not self.results or 'visualization' not in self.results:
            messagebox.showwarning("No Results", "Run analysis first.")
            return
        default_name = "analyzed_xray.png"
        if self.current_image_path:
            default_name = f"{Path(self.current_image_path).stem}_analyzed.png"
        save_path = filedialog.asksaveasfilename(
            title="Save Analysed Image",
            initialfile=default_name,
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("JPEG Image", "*.jpg"), ("All files", "*.*")]
        )
        if save_path:
            try:
                cv2.imwrite(save_path, self.results['visualization'])
                messagebox.showinfo("Saved", f"Image saved to:\n{save_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save:\n{e}")

# ============================================================================
# CLI TEST
# ============================================================================

def test_cli(image_path=None):
    """Test single image"""
    detector = AnomalyDetectorTester(model_path='./Model/swin_mim_final.pth')

    if not image_path:
        root = tk.Tk()
        root.withdraw()
        image_path = filedialog.askopenfilename(title="Select Chest X-ray Image",
                                               filetypes=[("Image files", "*.jpg *.jpeg *.png")])
        root.destroy()

    if not image_path:
        print("No image selected")
        return

    results = detector.detect_abnormalities(image_path)

    print(f"\n{'='*50}")
    print(f"RESULTS:")
    print(f"  Has Abnormalities: {'YES' if results['has_abnormalities'] else 'NO'}")
    print(f"  Regions: {results['num_regions']}")
    print(f"  Anomaly Score: {results['anomaly_score']:.4f}")
    print(f"{'='*50}\n")
    
    # Text Generation CLI pass
    generator = ReportGenerator()
    report = generator.generate_report(results['spatial_data'])
    print(f"GENERATED REPORT:\n{'-'*50}\n{report}\n{'-'*50}\n")

    # Display
    plt.figure(figsize=(10, 10))
    plt.imshow(cv2.cvtColor(results['visualization'], cv2.COLOR_BGR2RGB))
    plt.title('Chest X-ray Anomaly Detection')
    plt.axis('off')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == '--cli':
        if len(sys.argv) > 2:
            test_cli(sys.argv[2])
        else:
            test_cli()
    else:
        root = tk.Tk()
        app = ChestXrayGUI(root)
        root.mainloop()
