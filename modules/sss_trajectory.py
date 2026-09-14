"""
DualGuard — SSS Trajectory Anomaly Detector
===========================================
This module runs in parallel with SBCA to detect suspicious movement patterns
based entirely on the trajectory of the Silhouette Shape Score (SSS) and 
Face Quality Score (FQS) as a person approaches the camera.

It expects SSS to rise smoothly following a sigmoid curve. Deviations from this
curve (e.g., staying stationary at a distance, erratic movement, or faces not
becoming clearer at close range) trigger anomaly alerts or harden SBCA thresholds.
"""

import math
import json
import logging
import numpy as np
import cv2
from collections import deque
from dataclasses import dataclass
from typing import Dict, Any, Optional, List
from pathlib import Path

logger = logging.getLogger(__name__)

@dataclass
class AnomalyResult:
    track_id: str
    anomaly_type: str          # ANOMALY_1 through ANOMALY_5
    frame_number: int
    severity: str              # LOW / MEDIUM / HIGH
    sbca_modifier: float       # < 1.0 means harder to suppress (more secure)
    alert_override: bool       # True means fire alert regardless of SBCA
    description: str


class SSSTrajectoryAnomalyDetector:
    def __init__(self, config: Dict[str, Any] = None):
        if config is None:
            config = {}
            
        traj_config = config.get("sss_trajectory", {})
        
        # Sigmoid expected model parameters
        self.k = traj_config.get("sigmoid_k", 0.15)
        self.t_midpoint = traj_config.get("sigmoid_midpoint_frame", 40)
        self.sss_far = traj_config.get("sss_far", 0.20)
        self.sss_near = traj_config.get("sss_near", 0.85)
        
        # Anomaly Thresholds
        thresh = traj_config.get("anomaly_thresholds", {})
        self.stat_min_frames = thresh.get("stationary_min_frames", 30)
        self.stat_sss_var = thresh.get("stationary_sss_variance", 0.05)
        self.erratic_std = thresh.get("erratic_std_threshold", 0.15)
        self.face_fqs_max = thresh.get("face_not_rising_fqs_max", 0.20)
        self.face_min_frames = thresh.get("face_not_rising_min_frames", 15)
        self.drop_magnitude = thresh.get("sudden_drop_magnitude", 0.15)
        self.drop_window = thresh.get("sudden_drop_window", 5)
        
        # Override with calibration if exists
        calib_path = traj_config.get("calibration_path", "./data/camera_calibration.json")
        self._load_calibration(Path(calib_path))
        
        self.tracks = {}

    def _load_calibration(self, path: Path):
        """Load fitted sigmoid parameters from calibration file."""
        if path.exists():
            try:
                with open(path, "r") as f:
                    data = json.load(f)
                    self.k = data.get("k", self.k)
                    self.t_midpoint = data.get("t_midpoint", self.t_midpoint)
                    self.sss_far = data.get("sss_far", self.sss_far)
                    self.sss_near = data.get("sss_near", self.sss_near)
                logger.info(f"Loaded SSS Trajectory calibration from {path}")
            except Exception as e:
                logger.warning(f"Failed to load SSS Trajectory calibration: {e}")

    def _init_track(self, track_id: str):
        if track_id not in self.tracks:
            self.tracks[track_id] = {
                "frame_count": 0,
                "sss_history": deque(maxlen=200),
                "fqs_history": deque(maxlen=200),
                "zone_history": deque(maxlen=200),
                "anomalies": []
            }

    def _check_anomaly_1_stationary(self, state: Dict[str, Any]) -> Optional[AnomalyResult]:
        """ANOMALY_1: STATIONARY_AT_DISTANCE - max(sss) - min(sss) < 0.05 over 30 frames."""
        frames = state["frame_count"]
        if frames >= self.stat_min_frames:
            # Check last N frames
            recent_sss = list(state["sss_history"])[-self.stat_min_frames:]
            if max(recent_sss) - min(recent_sss) < self.stat_sss_var:
                return AnomalyResult(
                    track_id="",  # filled by update()
                    anomaly_type="ANOMALY_1",
                    frame_number=frames,
                    severity="LOW",
                    sbca_modifier=0.8,
                    alert_override=False,
                    description=f"Person is stationary at distance for {self.stat_min_frames} frames. Hardening SBCA threshold."
                )
        return None

    def _check_anomaly_2_erratic(self, state: Dict[str, Any]) -> Optional[AnomalyResult]:
        """ANOMALY_2: ERRATIC_APPROACH - std dev of SSS changes > 0.15"""
        if len(state["sss_history"]) >= 10:
            recent_sss = list(state["sss_history"])[-10:]
            diffs = np.diff(recent_sss)
            if np.std(diffs) > self.erratic_std:
                return AnomalyResult(
                    track_id="",
                    anomaly_type="ANOMALY_2",
                    frame_number=state["frame_count"],
                    severity="MEDIUM",
                    sbca_modifier=0.9,
                    alert_override=False,
                    description="Erratic movement approach pattern detected."
                )
        return None

    def _check_anomaly_3_face(self, state: Dict[str, Any]) -> Optional[AnomalyResult]:
        """ANOMALY_3: FACE_SCORE_NOT_RISING - Zone 2 reached but FQS < 0.20 for 15+ frames."""
        if len(state["sss_history"]) >= self.face_min_frames:
            recent_sss = list(state["sss_history"])[-self.face_min_frames:]
            recent_fqs = list(state["fqs_history"])[-self.face_min_frames:]
            
            # Check if SSS was > 0.45 for all these frames but FQS was consistently < 0.20
            if all(s > 0.45 for s in recent_sss) and all(f < self.face_fqs_max for f in recent_fqs):
                return AnomalyResult(
                    track_id="",
                    anomaly_type="ANOMALY_3",
                    frame_number=state["frame_count"],
                    severity="HIGH",
                    sbca_modifier=1.0,
                    alert_override=True,
                    description="Person is close enough for facial capture but FQS remains low. Possible face obfuscation or masking."
                )
        return None

    def _check_anomaly_4_sudden_drop(self, state: Dict[str, Any]) -> Optional[AnomalyResult]:
        """ANOMALY_4: SUDDEN_TRAJECTORY_CHANGE - Rising for 10 frames, then drops > 0.15 in 5 frames."""
        total_len = 10 + self.drop_window
        if len(state["sss_history"]) >= total_len:
            history = list(state["sss_history"])
            
            rising_phase = history[-(total_len):-self.drop_window]
            drop_phase = history[-self.drop_window:]
            
            # Check rising (slope > 0.01 per frame approx)
            if (rising_phase[-1] - rising_phase[0]) > 0.1:
                # Check drop
                if (drop_phase[0] - drop_phase[-1]) > self.drop_magnitude:
                    return AnomalyResult(
                        track_id="",
                        anomaly_type="ANOMALY_4",
                        frame_number=state["frame_count"],
                        severity="MEDIUM",
                        sbca_modifier=0.8,
                        alert_override=False,
                        description="Sudden trajectory drop detected. Possible evasive movement."
                    )
        return None

    def _check_anomaly_5_dual_blob(self, state: Dict[str, Any], mask: Optional[np.ndarray]) -> Optional[AnomalyResult]:
        """ANOMALY_5: DUAL_BLOB - Connected components > 2 main blobs."""
        if mask is None:
            return None
            
        # Run Connected Components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        
        # Count significant blobs (excluding background label 0)
        # Assuming mask is 128x88, a significant blob might be > 50 pixels
        significant_blobs = 0
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area > 150:  # Threshold for a "main blob"
                significant_blobs += 1
                
        if significant_blobs >= 2:
            return AnomalyResult(
                track_id="",
                anomaly_type="ANOMALY_5",
                frame_number=state["frame_count"],
                severity="HIGH",
                sbca_modifier=1.0,
                alert_override=True,
                description="Dual blob detected in bounding box. Possible tailgating or occlusion tactic."
            )
        return None

    def update(self, track_id: str, sss_value: float, fqs_value: float, zone: int, silhouette_mask: Optional[np.ndarray] = None) -> Optional[AnomalyResult]:
        """
        Process a new frame and check for anomalies.
        Returns the highest severity AnomalyResult if detected, otherwise None.
        """
        self._init_track(track_id)
        state = self.tracks[track_id]
        
        state["sss_history"].append(sss_value)
        state["fqs_history"].append(fqs_value)
        state["zone_history"].append(zone)
        state["frame_count"] += 1
        
        # Only check one anomaly per frame to save compute, or check all and return highest severity
        # We will check all and return highest
        anomalies = []
        
        a5 = self._check_anomaly_5_dual_blob(state, silhouette_mask)
        if a5: anomalies.append(a5)
            
        a3 = self._check_anomaly_3_face(state)
        if a3: anomalies.append(a3)
            
        a4 = self._check_anomaly_4_sudden_drop(state)
        if a4: anomalies.append(a4)
            
        a2 = self._check_anomaly_2_erratic(state)
        if a2: anomalies.append(a2)
            
        a1 = self._check_anomaly_1_stationary(state)
        if a1: anomalies.append(a1)
            
        if not anomalies:
            return None
            
        # Priority: HIGH > MEDIUM > LOW
        # Since a5 and a3 are HIGH, they will be picked first
        best_anomaly = anomalies[0]
        for a in anomalies:
            if a.severity == "HIGH":
                best_anomaly = a
                break
                
        best_anomaly.track_id = track_id
        state["anomalies"].append(best_anomaly)
        
        return best_anomaly

    def get_anomaly_history(self, track_id: str) -> List[AnomalyResult]:
        if track_id in self.tracks:
            return self.tracks[track_id]["anomalies"]
        return []

    def calibrate(self, approach_sequences: List[List[float]]):
        """
        Fit sigmoid parameters from real approach sequences.

        Parameters
        ----------
        approach_sequences : list of lists
            Each inner list is a time-series of SSS values from a single
            resident approach event (Zone 3 → Zone 1).
        """
        import numpy as np
        from scipy.optimize import curve_fit
        import json
        from pathlib import Path

        def sigmoid(t, k, t_mid, sss_far, sss_near):
            return sss_far + (sss_near - sss_far) / (1.0 + np.exp(-k * (t - t_mid)))

        all_t, all_sss = [], []
        for seq in approach_sequences:
            for t, s in enumerate(seq):
                all_t.append(float(t))
                all_sss.append(float(s))

        if len(all_t) < 4:
            logger.warning("Not enough data to calibrate sigmoid. Keeping defaults.")
            return

        try:
            p0 = [self.k, self.t_midpoint, self.sss_far, self.sss_near]
            bounds = ([0.01, 1, 0.0, 0.3], [2.0, 200, 0.5, 1.0])
            popt, _ = curve_fit(
                sigmoid, all_t, all_sss,
                p0=p0, bounds=bounds, maxfev=10000
            )
            self.k, self.t_midpoint, self.sss_far, self.sss_near = popt
            logger.info(
                "SSS sigmoid calibrated: k=%.3f, t_mid=%.1f, sss_far=%.3f, sss_near=%.3f",
                self.k, self.t_midpoint, self.sss_far, self.sss_near
            )

            calib_path = Path("data/camera_calibration.json")
            calib_path.parent.mkdir(parents=True, exist_ok=True)
            with open(calib_path, "w") as fh:
                json.dump({
                    "k": float(self.k),
                    "t_midpoint": float(self.t_midpoint),
                    "sss_far": float(self.sss_far),
                    "sss_near": float(self.sss_near),
                }, fh, indent=4)
            logger.info("Saved SSS calibration to %s", calib_path)

        except RuntimeError as exc:
            logger.warning("Sigmoid curve_fit failed: %s. Keeping defaults.", exc)
