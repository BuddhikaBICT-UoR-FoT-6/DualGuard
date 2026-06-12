"""
DualGuard — Real Data Evaluation Script
=======================================
Evaluates the entire system against multiple configurations using
real extracted GEI features and SCface datasets.
"""

import os
import cv2
import yaml
import logging
from typing import Dict, Any
import sys
from pathlib import Path
import random

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from modules.open_set import AlertManager
from modules.sbca import SequentialBiometricConfidenceAccumulator
from modules.sss_trajectory import SSSTrajectoryAnomalyDetector
from modules.data_loaders import GaitDataLoader, FaceDataLoader
from modules.trajectory_stitcher import SyntheticTrajectoryStitcher

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

class DummyAlertManager:
    def __init__(self):
        self.alerts = []
        self.suppressed = []

    def trigger_alert(self, reason, details, high_priority=False):
        self.alerts.append({"reason": reason, "details": details, "hp": high_priority})
        
    def suppress_alert(self, identity, confidence):
        self.suppressed.append({"identity": identity, "conf": confidence})

def evaluate_real_data(config: Dict[str, Any]):
    logger.info("Initializing Real Data Loaders...")
    gait_loader = GaitDataLoader()
    face_loader = FaceDataLoader()
    stitcher = SyntheticTrajectoryStitcher(gait_loader, face_loader)
    
    # Generate and save a sample GEI for manual verification
    sample_gait_id = gait_loader.get_random_identity()
    if sample_gait_id:
        gei = gait_loader.get_tracklet_gei(sample_gait_id)
        if gei is not None:
            out_dir = Path("output/gei_samples")
            out_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_dir / f"sample_gei_{sample_gait_id}.png"), (gei * 255).astype('uint8'))
            logger.info(f"Saved sample GEI to {out_dir}")

    # --- Evaluate Condition 6: SBCA (Normal Walk-ups) ---
    logger.info("--- Evaluating Condition 6: SBCA ---")
    sbca = SequentialBiometricConfidenceAccumulator(config)
    
    # Resident Test (50 pairs)
    false_alerts = 0
    for i in range(50):
        g_id = gait_loader.get_random_identity()
        f_id = face_loader.get_random_identity()
        if not g_id or not f_id: continue
        
        am = DummyAlertManager()
        track_id = f"resident_{i}"
        for ev in stitcher.generate_walkup(g_id, f_id, g_id, f_id):
            res = sbca.update(track_id, ev)
            if res and res.decision == "ALERT":
                am.trigger_alert(f"SBCA Alert: {res.reasoning}", {}, res.alert_level == "HIGH_PRIORITY")
                break
        if len(am.alerts) > 0:
            false_alerts += 1
            
    # Impersonator Test (50 pairs) - Testing Evidence Reversal
    false_suppressions = 0
    for i in range(50):
        enrolled_g = gait_loader.get_random_identity()
        enrolled_f = face_loader.get_random_identity()
        probe_f = face_loader.get_random_identity()
        while probe_f == enrolled_f:
            probe_f = face_loader.get_random_identity()
            
        if not enrolled_g or not enrolled_f: continue
        
        am = DummyAlertManager()
        track_id = f"impersonator_{i}"
        # Matching gait, different face
        for ev in stitcher.generate_walkup(enrolled_g, enrolled_f, enrolled_g, probe_f):
            res = sbca.update(track_id, ev)
            if res and res.decision == "ALERT":
                am.trigger_alert(f"SBCA Alert: {res.reasoning}", {}, res.alert_level == "HIGH_PRIORITY")
                break
        if len(am.alerts) == 0:
            false_suppressions += 1
            
    logger.info(f"Condition 6 FAR (False Alerts): {false_alerts}/50")
    logger.info(f"Condition 6 FSR (False Suppressions): {false_suppressions}/50")
    
    # --- Evaluate Condition 7: Trajectory Defense (Evasive Evasion) ---
    logger.info("--- Evaluating Condition 7: SSS Trajectory Defense ---")
    traj = SSSTrajectoryAnomalyDetector(config)
    evader_caught = 0
    
    for i in range(50):
        enrolled_g = gait_loader.get_random_identity()
        enrolled_f = face_loader.get_random_identity()
        probe_f = face_loader.get_random_identity()
        while probe_f == enrolled_f:
            probe_f = face_loader.get_random_identity()
            
        if not enrolled_g or not enrolled_f: continue
        
        track_id = f"evader_{i}"
        caught = False
        for ev in stitcher.generate_walkup(enrolled_g, enrolled_f, enrolled_g, probe_f, is_evasive=True):
            res = traj.update(track_id, sss_value=ev["sss_value"], fqs_value=ev["fqs_value"], zone=ev["zone"])
            if res and res.alert_override:
                caught = True
                break
        if caught:
            evader_caught += 1
            
    logger.info(f"Condition 7 Evasion Detection Rate: {evader_caught}/50")

def main():
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    evaluate_real_data(config)
        
if __name__ == "__main__":
    main()
