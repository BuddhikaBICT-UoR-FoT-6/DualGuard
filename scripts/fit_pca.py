"""
DualGuard — PCA Fitter Utility
==============================
Parses a CASIA-B style dataset folder of pre-extracted silhouettes,
generates GEIs, and enrolls them as '__background__' into the GaitRecogniser.
This builds the universal PCA space without polluting the active gallery.
"""
import sys
import os
from pathlib import Path
import cv2
import argparse
import logging

# Ensure modules can be imported
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from modules.gait_recogniser import GaitRecogniser

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Fit PCA using CASIA-B silhouettes")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Path to CASIA-B output dir (e.g. D:/Datasets/archive/output)")
    parser.add_argument("--angles", type=str, default="000,018,036", help="Comma separated angles to use")
    args = parser.parse_args()

    dataset_path = Path(args.dataset_dir)
    if not dataset_path.exists():
        logger.error(f"Dataset path does not exist: {dataset_path}")
        return

    allowed_angles = set(args.angles.split(","))
    
    gr = GaitRecogniser(
        gei_size=(128, 88),
        pca_components=128,
        min_sequence_frames=15,
        target_sequence_frames=30
    )

    sequences = []
    
    logger.info(f"Scanning {dataset_path} for angles: {allowed_angles}")
    
    # CASIA-B structure: subject/condition/angle/*.png
    for subject_dir in dataset_path.iterdir():
        if not subject_dir.is_dir(): continue
        for condition_dir in subject_dir.iterdir():
            if not condition_dir.is_dir(): continue
            for angle_dir in condition_dir.iterdir():
                if not angle_dir.is_dir(): continue
                
                if angle_dir.name not in allowed_angles:
                    continue
                
                # Load sequence
                frames = sorted(list(angle_dir.glob("*.png")))
                if len(frames) < gr.min_sequence_frames:
                    continue
                
                seq = []
                for f in frames:
                    img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        seq.append(img)
                
                if len(seq) >= gr.min_sequence_frames:
                    sequences.append(seq)
                    
    logger.info(f"Found {len(sequences)} valid walking sequences.")
    if not sequences:
        logger.error("No sequences found. Check dataset path and structure.")
        return
        
    logger.info("Enrolling into background PCA...")
    gr.enroll(
        person_id="__background__",
        silhouette_sequences=sequences,
        is_background=True
    )
    
    logger.info("PCA fitting complete! The gait gallery is now initialized.")

if __name__ == "__main__":
    main()
