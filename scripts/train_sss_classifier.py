"""
Train Silhouette Shape Score (SSS) Classifier.

This script replaces the hardcoded manual SSS weights by training a Random Forest 
classifier to predict if a silhouette belongs to Zone 1/2 (Close/Medium) or Zone 3 (Far).

For training data:
- Zone 3 (Far): Full-body silhouettes from CASIA-B.
- Zone 1 (Close): The same silhouettes but cropped (lower half removed) to simulate 
  the person being too close to the camera, which alters leg separation, aspect ratio, 
  and hull convexity.

Outputs: models/sss_classifier.pkl
"""

import os
import sys
import pickle
import logging
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Add parent dir to path to import modules
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from modules.zone_classifier import ZoneClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def extract_features(mask: np.ndarray, zc: ZoneClassifier) -> list[float]:
    """Manually extract the 5 morphological features without applying the final weights."""
    if mask is None or mask.size == 0 or np.count_nonzero(mask) == 0:
        return [0.0]*5

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return [0.0]*5
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    if area <= 0:
        return [0.0]*5

    # 1. Hull Convexity
    hull = cv2.convexHull(largest)
    hull_area = cv2.contourArea(hull)
    m1 = 1.0 - (area / hull_area) if hull_area > 0 else 0.0

    # 2. Compactness
    perimeter = cv2.arcLength(largest, True)
    m2 = min((perimeter**2) / (4.0 * np.pi * area) / 10.0, 1.0)

    # 3. Head Separability
    mask_h, mask_w = mask.shape
    upper_h = max(1, mask_h // 4)
    upper_mask = mask[:upper_h, :]
    n_head = max(0, cv2.connectedComponents(upper_mask)[0] - 1)
    m3 = 1.0 if n_head >= 1 else 0.0

    # 4. Leg Separation
    lower_y = max(1, 3 * mask_h // 4)
    lower_mask = mask[lower_y:, :]
    n_legs = max(0, cv2.connectedComponents(lower_mask)[0] - 1)
    m4 = 1.0 if n_legs >= 2 else 0.0

    # 5. Aspect Ratio
    x, y, w, h = cv2.boundingRect(largest)
    m5 = min((w / h) * 2.0, 1.0) if h > 0 else 0.0

    return [m1, m2, m3, m4, m5]

def main():
    logger.info("Initializing SSS Feature Extraction...")
    zc = ZoneClassifier()
    
    # We will grab up to 500 images from CASIA-B for training
    casia_dir = PROJECT_ROOT / "data" / "GaitDatasetB-silh" / "GaitDatasetB-silh"
    
    if not casia_dir.exists():
        logger.error(f"CASIA-B not found at {casia_dir}")
        return

    features = []
    labels = []  # 1 = Far (Zone 3), 0 = Close (Zone 1/2)
    
    count = 0
    max_samples = 500
    
    for root, _, files in os.walk(casia_dir):
        for f in files:
            if f.endswith('.png'):
                img_path = os.path.join(root, f)
                mask = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    continue
                
                # Ensure binary
                _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
                
                # --- FAR SAMPLE (Zone 3) ---
                # Full silhouette
                far_feats = extract_features(mask, zc)
                if sum(far_feats) > 0:
                    features.append(far_feats)
                    labels.append(1)  # 1 = Zone 3
                
                # --- CLOSE SAMPLE (Zone 1/2) ---
                # Simulate close-up by cropping the bottom 40% (legs out of frame)
                h, w = mask.shape
                close_mask = mask[:int(h*0.6), :]
                close_feats = extract_features(close_mask, zc)
                if sum(close_feats) > 0:
                    features.append(close_feats)
                    labels.append(0)  # 0 = Zone 1/2
                
                count += 1
                if count >= max_samples:
                    break
        if count >= max_samples:
            break
            
    logger.info(f"Extracted features from {len(features)} total samples.")
    
    X = np.array(features)
    y = np.array(labels)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    logger.info("Training Random Forest Classifier...")
    clf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
    clf.fit(X_train, y_train)
    
    logger.info("Evaluating Model:")
    y_pred = clf.predict(X_test)
    report = classification_report(y_test, y_pred, target_names=["Close/Medium (Z1/2)", "Far (Z3)"])
    print(report)
    
    # Save the model
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    model_path = models_dir / "sss_classifier.pkl"
    
    with open(model_path, "wb") as f:
        pickle.dump(clf, f)
        
    logger.info(f"Saved learned SSS classifier to {model_path}")
    
    # Print feature importances
    names = ["Convexity", "Compactness", "Head Sep", "Leg Sep", "Aspect Ratio"]
    importances = clf.feature_importances_
    logger.info("Feature Importances:")
    for name, imp in zip(names, importances):
        logger.info(f"  {name:12s}: {imp:.3f}")

if __name__ == "__main__":
    main()
