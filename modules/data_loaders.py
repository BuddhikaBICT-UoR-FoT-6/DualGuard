import os
import glob
import cv2
import numpy as np
from pathlib import Path
import random

def align_silhouette(mask):
    """
    Translate silhouette so its centre of mass 
    is at the horizontal centre of the frame.
    """
    M = cv2.moments(mask)
    if M["m00"] == 0:
        return mask  # empty mask, return as-is
    
    cx = int(M["m10"] / M["m00"])  # horizontal centre of mass
    frame_centre = mask.shape[1] // 2
    shift = frame_centre - cx
    
    # Translate horizontally only — vertical is intentional in GEI
    translation_matrix = np.float32([[1, 0, shift], [0, 1, 0]])
    aligned = cv2.warpAffine(
        mask, translation_matrix,
        (mask.shape[1], mask.shape[0])
    )
    return aligned

def compute_gei(silhouette_sequence, target_size=(128, 88)):
    """
    Compute Gait Energy Image from sequence of binary masks.
    Applies centre-of-mass horizontal alignment before averaging.
    """
    if len(silhouette_sequence) < 15:
        return None  # insufficient frames
    
    aligned = []
    for mask in silhouette_sequence:
        # Resize to (W, H)
        resized = cv2.resize(mask, target_size[::-1])  
        normalised = resized.astype(np.float32) / 255.0
        aligned.append(align_silhouette(normalised))
    
    gei = np.mean(aligned, axis=0)
    return gei

class GaitDataLoader:
    def __init__(self, data_dir="data/BUAA-Duke-Gait", split="query"):
        self.split_dir = Path(data_dir) / split
        self.identities = sorted([d.name for d in self.split_dir.iterdir() if d.is_dir()])
        
    def get_tracklet_gei(self, identity_id, tracklet_idx=0):
        """Loads a tracklet for a given identity and returns its GEI."""
        identity_path = self.split_dir / str(identity_id)
        if not identity_path.exists():
            return None
        
        tracklets = sorted([d.name for d in identity_path.iterdir() if d.is_dir()])
        if not tracklets or tracklet_idx >= len(tracklets):
            return None
            
        tracklet_path = identity_path / tracklets[tracklet_idx]
        frame_files = sorted(glob.glob(f"{tracklet_path}/*.png"))
        
        masks = []
        for file in frame_files:
            img = cv2.imread(file, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                masks.append(img)
                
        if not masks:
            return None
            
        return compute_gei(masks)
        
    def get_random_identity(self):
        if not self.identities:
            return None
        return random.choice(self.identities)

class FaceDataLoader:
    def __init__(self, cache_dir="data/hf_cache"):
        # For evaluation simulation, we mock the face dataset structure based on SCface distances
        # SCface actual camera distances:
        # dist1 = 4.2m (Zone 3)
        # dist2 = 2.6m (Zone 2)
        # dist3 = 1.0m (Zone 1)
        self.identities = [f"scface_{i:03d}" for i in range(1, 131)]
        
    def get_face_similarity(self, identity1, identity2, distance="dist3"):
        """
        Simulates face similarity based on distance.
        In a real scenario, this would extract InsightFace embeddings from actual SCface pixels.
        """
        is_match = (identity1 == identity2)
        
        if distance == "dist3":  # Zone 1 (Close) - Highly accurate
            if is_match:
                return np.random.normal(loc=0.85, scale=0.05)
            else:
                return np.random.normal(loc=0.15, scale=0.05)
        elif distance == "dist2": # Zone 2 (Mid) - Mediocre but viable with SR
            if is_match:
                return np.random.normal(loc=0.65, scale=0.10)
            else:
                return np.random.normal(loc=0.25, scale=0.10)
        else: # dist1 - Zone 3 (Far) - Usually not extracted, but if attempted it's very bad
            if is_match:
                return np.random.normal(loc=0.45, scale=0.15)
            else:
                return np.random.normal(loc=0.35, scale=0.15)

    def get_random_identity(self):
        return random.choice(self.identities)
