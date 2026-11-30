"""
DualGuard — Sequential Biometric Confidence Accumulation (SBCA)
===============================================================
This module implements the Sequential Probability Ratio Test (SPRT)
to dynamically accumulate biometric evidence over time.

Instead of making discrete decisions at rigid zone boundaries (like CZIC),
SBCA maintains a running log-likelihood ratio (Λ_t) for each tracked person.
It continuously adds the log-likelihood of new biometric evidence (face, gait, SSS).

Decisions are triggered the moment the accumulated evidence crosses:
  - Upper threshold A -> SUPPRESS (Confirmed Resident)
  - Lower threshold B -> ALERT (Rejected Resident / Unknown)

This mathematical foundation ensures decisions are made using the minimum
number of observations required to achieve the target False Alert Rate (FAR)
and False Suppression Rate (FSR).
"""

import math
import logging
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Optional, List

logger = logging.getLogger(__name__)


@dataclass
class SBCAResult:
    """Stores the result of the SBCA evaluation at the frame a decision is made."""
    track_id: str
    decision: str              # "SUPPRESS" or "ALERT"
    alert_level: str           # "STANDARD", "HIGH_PRIORITY", "LOW_CONFIDENCE"
    lambda_final: float        # Final Λ_t value
    threshold_suppress: float  # The A threshold required to suppress
    threshold_alert: float     # The B threshold required to alert
    frames_to_decision: int    # Number of frames of evidence accumulated
    zone_at_decision: int      # The distance zone the person was in at decision time
    evidence_reversal: bool    # True if evidence sharply reversed (impersonation)
    candidate_resident: str    # The identity being tested
    reasoning: str             # Human-readable explanation
    full_lambda_trajectory: List[float] # History of Λ_t values


class SequentialBiometricConfidenceAccumulator:
    """
    Sequential Probability Ratio Test (SPRT) accumulator for biometric evidence.
    """

    def __init__(self, config: Dict[str, Any]):
        sbca_config = config.get("sbca", {})
        
        self.target_fsr = sbca_config.get("target_fsr", 0.05)
        self.target_far = sbca_config.get("target_far", 0.15)
        self.max_frames = sbca_config.get("max_frames", 150)
        self.min_frames = sbca_config.get("min_frames", 10)
        # Zone-gated suppression: gait alone cannot clear a subject. Without it,
        # a gait-matching impersonator is suppressed in Zone 3 before any face
        # evidence (and therefore any evidence reversal) can be observed.
        self.require_face_for_suppress = sbca_config.get("require_face_for_suppress", False)
        
        # Load weights
        weights = sbca_config.get("evidence_weights", {})
        self.w_gait = weights.get("gait_similarity", 0.35)
        self.w_face = weights.get("face_similarity", 0.50)
        self.w_sss = weights.get("sss_match", 0.10)
        self.w_fqs = weights.get("fqs_trend", 0.05)
        
        # Load Likelihood Models (means and stds)
        self.likelihood_models = sbca_config.get("likelihood_models", {})
        
        # Internal state
        self.tracks = {}  # track_id -> dict of state
        
        # Compute exact SPRT thresholds
        self._calculate_thresholds()
        
        # Override with calibration data if available
        calib_path = sbca_config.get("calibration_path")
        if calib_path:
            self._load_calibration(Path(calib_path))

    def _calculate_thresholds(self):
        """
        Compute Wald's SPRT thresholds based on target error rates.
        A = log((1 - β) / α)
        B = log(β / (1 - α))
        where α = FSR, β = FAR
        """
        # A (Suppress Threshold)
        self.threshold_suppress = math.log((1.0 - self.target_far) / self.target_fsr)
        
        # B (Alert Threshold)
        self.threshold_alert = math.log(self.target_far / (1.0 - self.target_fsr))
        
        logger.info(f"SBCA initialized with thresholds: "
                    f"Suppress (A) = {self.threshold_suppress:.3f}, "
                    f"Alert (B) = {self.threshold_alert:.3f}")

    def _load_calibration(self, path: Path):
        """Load fitted Gaussian parameters from a JSON file if available."""
        if path.exists():
            try:
                with open(path, "r") as f:
                    data = json.load(f)
                    # Simple merge
                    for key, val in data.items():
                        self.likelihood_models[key] = val
                logger.info(f"Loaded calibrated SBCA likelihood models from {path}")
            except Exception as e:
                logger.warning(f"Failed to load SBCA calibration file: {e}")

    def _init_track(self, track_id: str):
        """Initialize running state for a new track."""
        if track_id not in self.tracks:
            self.tracks[track_id] = {
                "lambda_running": 0.0,
                "frame_count": 0,
                "evidence_log": [],
                "last_decision": "PENDING",
                "decision_frame": None,
                "gait_history": deque(maxlen=30),
                "face_history": deque(maxlen=30),
                "sss_history": deque(maxlen=30),
                "fqs_history": deque(maxlen=30),
                "trajectory": [],
                "threshold_modifier": 1.0  # Used by Trajectory Anomaly detector
            }

    def _signal_log_likelihood(self, score: float, res_mean: float, res_std: float, unk_mean: float, unk_std: float) -> float:
        """
        Compute the log-likelihood ratio for a single biometric signal using Gaussian PDF.
        """
        # Avoid division by zero
        res_std = max(res_std, 0.001)
        unk_std = max(unk_std, 0.001)
        
        log_p_resident = -0.5 * ((score - res_mean) / res_std)**2 - math.log(res_std)
        log_p_unknown  = -0.5 * ((score - unk_mean) / unk_std)**2 - math.log(unk_std)
        
        return log_p_resident - log_p_unknown

    def compute_frame_likelihood(self, evidence_dict: Dict[str, Any], track_state: Dict[str, Any]) -> float:
        """
        Compute the weighted log-likelihood ratio λ_t for the current frame.
        """
        gait_sim = evidence_dict.get("gait_similarity")
        face_sim = evidence_dict.get("face_similarity")
        sss_val = evidence_dict.get("sss_value", 0.0)
        fqs_val = evidence_dict.get("fqs_value", 0.0)
        
        lambda_t = 0.0
        
        # 1. Gait Contribution
        if gait_sim is not None:
            ll = self._signal_log_likelihood(
                gait_sim,
                self.likelihood_models.get("resident_gait_mean", 0.72),
                self.likelihood_models.get("resident_gait_std", 0.08),
                self.likelihood_models.get("unknown_gait_mean", 0.31),
                self.likelihood_models.get("unknown_gait_std", 0.12)
            )
            lambda_t += self.w_gait * ll

        # 2. Face Contribution
        if face_sim is not None:
            ll = self._signal_log_likelihood(
                face_sim,
                self.likelihood_models.get("resident_face_mean", 0.81),
                self.likelihood_models.get("resident_face_std", 0.07),
                self.likelihood_models.get("unknown_face_mean", 0.28),
                self.likelihood_models.get("unknown_face_std", 0.11)
            )
            lambda_t += self.w_face * ll

        # 3. SSS Contribution
        ll_sss = self._signal_log_likelihood(
            sss_val,
            self.likelihood_models.get("resident_sss_mean", 0.68),
            self.likelihood_models.get("resident_sss_std", 0.10),
            self.likelihood_models.get("unknown_sss_mean", 0.52),
            self.likelihood_models.get("unknown_sss_std", 0.14)
        )
        lambda_t += self.w_sss * ll_sss

        # 4. FQS Trend Contribution
        fqs_hist = track_state["fqs_history"]
        if len(fqs_hist) >= 3:
            fqs_trend = fqs_hist[-1] - fqs_hist[-3]
            # Reward rising FQS (approaching person, face clearing up)
            lambda_t += self.w_fqs * (fqs_trend * 2.0)
            
        return lambda_t

    def modify_threshold(self, track_id: str, modifier: float):
        """
        Allow external modules (like SSS Trajectory) to dynamically harden
        the suppression threshold if anomalous movement is detected.
        modifier < 1.0 makes it harder to suppress.
        """
        self._init_track(track_id)
        self.tracks[track_id]["threshold_modifier"] = modifier

    def update(self, track_id: str, evidence_dict: Dict[str, Any]) -> Optional[SBCAResult]:
        """
        Process a single frame of evidence for a track.
        Returns SBCAResult if a decision threshold is crossed, otherwise None.
        """
        self._init_track(track_id)
        state = self.tracks[track_id]
        
        # Append histories
        if evidence_dict.get("gait_similarity") is not None:
            state["gait_history"].append(evidence_dict["gait_similarity"])
        if evidence_dict.get("face_similarity") is not None:
            state["face_history"].append(evidence_dict["face_similarity"])
        state["sss_history"].append(evidence_dict.get("sss_value", 0.0))
        state["fqs_history"].append(evidence_dict.get("fqs_value", 0.0))
        
        # Calculate current frame likelihood λ_t
        lambda_t = self.compute_frame_likelihood(evidence_dict, state)
        
        # Update running likelihood Λ_t
        state["lambda_running"] += lambda_t
        state["frame_count"] += 1
        state["trajectory"].append(state["lambda_running"])
        state["evidence_log"].append((lambda_t, state["lambda_running"], evidence_dict))
        
        current_lambda = state["lambda_running"]
        frame_count = state["frame_count"]
        
        # Dynamic threshold based on anomaly modifier
        eff_suppress_thresh = self.threshold_suppress / state["threshold_modifier"]
        eff_alert_thresh = self.threshold_alert
        
        decision = None
        alert_level = "STANDARD"
        reasoning = ""
        evidence_reversal = False
        
        # Decision Logic
        if frame_count >= self.min_frames:
            
            if lambda_t < -2.0 and (current_lambda - lambda_t) > 0:
                # Evidence reversal — was looking like a resident, now highly contradictory
                decision = "ALERT"
                alert_level = "HIGH_PRIORITY"
                evidence_reversal = True
                reasoning = (f"Evidence reversal detected at frame {frame_count}: "
                             f"prior accumulated evidence suggested resident but "
                             f"current frame produces strong negative signal. "
                             f"Possible impersonation.")
                             
            elif current_lambda >= eff_suppress_thresh and (
                    not self.require_face_for_suppress or len(state["face_history"]) > 0):
                decision = "SUPPRESS"
                reasoning = "Accumulated evidence confirms enrolled resident"
                
            elif current_lambda <= eff_alert_thresh:
                decision = "ALERT"
                reasoning = "Accumulated evidence rejects resident hypothesis"
                
            elif frame_count >= self.max_frames:
                # Forced decision timeout
                if current_lambda > 0:
                    decision = "SUPPRESS"
                else:
                    decision = "ALERT"
                alert_level = "LOW_CONFIDENCE"
                reasoning = "Max frames reached without threshold crossing"
                
        # If a decision was reached, construct result
        if decision:
            state["last_decision"] = decision
            state["decision_frame"] = frame_count
            
            return SBCAResult(
                track_id=track_id,
                decision=decision,
                alert_level=alert_level,
                lambda_final=current_lambda,
                threshold_suppress=eff_suppress_thresh,
                threshold_alert=eff_alert_thresh,
                frames_to_decision=frame_count,
                zone_at_decision=evidence_dict.get("zone", -1),
                evidence_reversal=evidence_reversal,
                candidate_resident=evidence_dict.get("candidate_resident", "UNKNOWN"),
                reasoning=reasoning,
                full_lambda_trajectory=list(state["trajectory"])
            )
            
        return None

    def reset(self, track_id: str):
        """Clear state for a specific track."""
        if track_id in self.tracks:
            del self.tracks[track_id]

    def get_trajectory(self, track_id: str) -> List[float]:
        """Return the full lambda trajectory for plotting."""
        if track_id in self.tracks:
            return list(self.tracks[track_id]["trajectory"])
        return []

    def get_all_active_tracks(self) -> Dict[str, Dict[str, Any]]:
        """Return summary of all active tracks."""
        return {
            tid: {
                "lambda": state["lambda_running"],
                "frames": state["frame_count"]
            }
            for tid, state in self.tracks.items()
        }

    def calibrate_thresholds(self, fsr_target: float, far_target: float):
        """Dynamically adjust targets and recompute thresholds."""
        self.target_fsr = fsr_target
        self.target_far = far_target
        self._calculate_thresholds()
        logger.info(f"Thresholds recalibrated: suppress={self.threshold_suppress:.3f}, alert={self.threshold_alert:.3f}")

    def fit_likelihood_models(self, calibration_data: List[Dict[str, Any]]):
        """
        Fit Gaussian parameters using MLE from real calibration data.

        Parameters
        ----------
        calibration_data : list of dicts, each with keys:
            - 'label'           : 'resident' or 'unknown'
            - 'gait_similarity' : float or None
            - 'face_similarity' : float or None
            - 'sss_value'       : float
        """
        import numpy as np
        import scipy.stats as sp_stats

        res_gait, unk_gait = [], []
        res_face, unk_face = [], []
        res_sss,  unk_sss  = [], []

        for entry in calibration_data:
            label = entry.get("label", "unknown")
            g = entry.get("gait_similarity")
            f = entry.get("face_similarity")
            s = entry.get("sss_value", 0.0)

            if label == "resident":
                if g is not None: res_gait.append(g)
                if f is not None: res_face.append(f)
                res_sss.append(s)
            else:
                if g is not None: unk_gait.append(g)
                if f is not None: unk_face.append(f)
                unk_sss.append(s)

        def mle(samples, fallback_mean, fallback_std):
            if len(samples) < 2:
                return fallback_mean, fallback_std
            mu, sigma = sp_stats.norm.fit(samples)
            return float(mu), float(max(sigma, 0.01))

        self.likelihood_models["resident_gait_mean"], self.likelihood_models["resident_gait_std"] = \
            mle(res_gait, 0.72, 0.08)
        self.likelihood_models["unknown_gait_mean"], self.likelihood_models["unknown_gait_std"] = \
            mle(unk_gait, 0.31, 0.12)

        self.likelihood_models["resident_face_mean"], self.likelihood_models["resident_face_std"] = \
            mle(res_face, 0.81, 0.07)
        self.likelihood_models["unknown_face_mean"], self.likelihood_models["unknown_face_std"] = \
            mle(unk_face, 0.28, 0.11)

        self.likelihood_models["resident_sss_mean"], self.likelihood_models["resident_sss_std"] = \
            mle(res_sss, 0.68, 0.10)
        self.likelihood_models["unknown_sss_mean"], self.likelihood_models["unknown_sss_std"] = \
            mle(unk_sss, 0.52, 0.14)

        # Recalculate thresholds after model update
        self._calculate_thresholds()

        logger.info(
            "SBCA likelihood models fitted via MLE from %d resident / %d unknown samples.",
            len(calibration_data) - sum(1 for e in calibration_data if e.get("label") != "resident"),
            sum(1 for e in calibration_data if e.get("label") != "resident"),
        )

        # Persist to calibration file
        import json
        from pathlib import Path
        calib_path = Path("data/sbca_likelihood_models.json")
        calib_path.parent.mkdir(parents=True, exist_ok=True)
        with open(calib_path, "w") as fh:
            json.dump(self.likelihood_models, fh, indent=4)
        logger.info("Saved updated likelihood models to %s", calib_path)
