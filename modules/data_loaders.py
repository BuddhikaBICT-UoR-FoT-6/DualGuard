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
        self._gei_cache = {}
        
    def get_tracklet_gei(self, identity_id, tracklet_idx=0):
        """Loads a tracklet for a given identity and returns its GEI."""
        cache_key = (str(identity_id), int(tracklet_idx))
        if cache_key in self._gei_cache:
            return self._gei_cache[cache_key]

        identity_path = self.split_dir / str(identity_id)
        if not identity_path.exists():
            self._gei_cache[cache_key] = None
            return None
        
        tracklets = sorted([d.name for d in identity_path.iterdir() if d.is_dir()])
        if not tracklets or tracklet_idx >= len(tracklets):
            self._gei_cache[cache_key] = None
            return None
            
        tracklet_path = identity_path / tracklets[tracklet_idx]
        frame_files = sorted(glob.glob(f"{tracklet_path}/*.png"))
        
        masks = []
        for file in frame_files:
            img = cv2.imread(file, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                masks.append(img)
                
        if not masks:
            self._gei_cache[cache_key] = None
            return None

        gei = compute_gei(masks)
        self._gei_cache[cache_key] = gei
        return gei
        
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


class EmpiricalScoreBank:
    """
    Serves similarity scores measured on real data (see
    scripts/extract_empirical_scores.py) through the same interface as
    FaceDataLoader, so the evaluation harness can swap simulated
    distributions for measured ones.

    Identity labels are placeholders: they only decide whether a genuine
    (same label) or impostor (different label) score is drawn.
    """

    def __init__(self, scores_path="data/empirical_scores_test.npz", n_identities=130, rng=None):
        with np.load(scores_path, allow_pickle=False) as data:
            self.pools = {k: np.asarray(data[k], dtype=float) for k in data.files}
        self.identities = [f"emp_{i:03d}" for i in range(n_identities)]
        self.rng = rng or np.random.default_rng()

    def pool(self, modality, genuine, distance=None):
        key = "%s_%s" % ("resident" if genuine else "unknown", modality)
        if distance and "%s_%s" % (key, distance) in self.pools:
            key = "%s_%s" % (key, distance)
        values = self.pools.get(key)
        if values is None or values.size == 0:
            raise KeyError("No empirical scores for %s" % key)
        return values

    def sample(self, modality, genuine, distance=None):
        return float(self.rng.choice(self.pool(modality, genuine, distance)))

    def get_face_similarity(self, identity1, identity2, distance="dist3"):
        return self.sample("face", identity1 == identity2, distance)

    def get_gait_similarity(self, identity1, identity2):
        return self.sample("gait", identity1 == identity2)

    def get_random_identity(self):
        return self.identities[int(self.rng.integers(len(self.identities)))]
