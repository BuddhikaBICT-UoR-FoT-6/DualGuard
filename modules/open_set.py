"""
Module 8: Open-Set Recognition and Alerting

This module takes the output from the Cross-Zone Identity Correlator (CZIC)
and makes the final security decision:
1. Is this a known resident (Suppress Alert)?
2. Is this an unknown stranger (Trigger Alert)?
3. Is this an impersonation attempt or conflict (Trigger High-Priority Alarm)?

Configuration thresholds are managed via config.yaml.
"""

import logging
from typing import Dict, Any, Tuple, Optional

logger = logging.getLogger(__name__)

class AlertManager:
    """Manages the generation and suppression of alerts."""
    def __init__(self, config: dict):
        alert_cfg = config.get("alert", {})
        self.cooldown_seconds = alert_cfg.get("cooldown_seconds", 30)
        self.high_priority_no_cooldown = alert_cfg.get("high_priority_no_cooldown", True)
        
    def trigger_alert(self, reason: str, details: Dict[str, Any], high_priority: bool = False):
        if high_priority:
            logger.error(f"[HIGH PRIORITY ALARM] {reason} | Details: {details}")
        else:
            logger.warning(f"[STRANGER ALERT] {reason} | Details: {details}")
            
    def suppress_alert(self, identity: str, confidence: float):
        logger.info(f"[SUPPRESS] Known resident recognized: {identity} (Confidence: {confidence:.2f})")


class OpenSetRecognizer:
    """
    Open-Set Recognition (OSR) decision layer.
    Evaluates whether the fused identity score meets the threshold for a known resident,
    or if the subject should be classified as an unknown stranger.
    """
    def __init__(self, config: dict, alert_manager: AlertManager):
        os_cfg = config.get("open_set", {})
        
        # Dual thresholds depending on what modality dominated the decision?
        # For simplicity, we use a unified fused threshold here.
        self.face_alert_threshold = os_cfg.get("face_alert_threshold", 0.50)
        self.gait_alert_threshold = os_cfg.get("gait_alert_threshold", 0.60)
        self.uncertain_band_width = os_cfg.get("uncertain_band_width", 0.05)
        self.always_alert_uncertain = os_cfg.get("always_alert_when_uncertain", True)
        
        self.alert_manager = alert_manager

    def evaluate_identity(self, top_id: Optional[str], fused_score: float, is_conflict: bool, zone: int):
        """
        Evaluate the CZIC output and decide on alerting.
        
        Args:
            top_id: The predicted identity (if any).
            fused_score: The confidence score of the prediction.
            is_conflict: True if CZIC detected a cross-modality conflict.
            zone: The tracking zone (1, 2, or 3).
        """
        # Suggestion 4: Cross-Zone Consistency Conflict
        if is_conflict:
            self.alert_manager.trigger_alert(
                reason="Cross-Zone Modality Conflict (Impersonation Risk)",
                details={"top_id": top_id, "zone": zone, "fused_score": fused_score},
                high_priority=True
            )
            return "IMPERSONATOR_RISK"

        # If no prediction at all, it's a stranger
        if top_id is None or fused_score == 0.0:
            self.alert_manager.trigger_alert(
                reason="No Identity Matched",
                details={"zone": zone},
                high_priority=False
            )
            return "STRANGER"

        # Determine threshold based on zone (Zone 3 relies on gait which has higher threshold)
        threshold = self.face_alert_threshold if zone in [1, 2] else self.gait_alert_threshold

        # Resident Confirmed
        if fused_score >= threshold:
            self.alert_manager.suppress_alert(identity=top_id, confidence=fused_score)
            return "RESIDENT"

        # Uncertain / Borderline Band
        if threshold - self.uncertain_band_width <= fused_score < threshold:
            if self.always_alert_uncertain:
                self.alert_manager.trigger_alert(
                    reason="Borderline Identity (Uncertain)",
                    details={"top_id": top_id, "fused_score": fused_score, "threshold": threshold},
                    high_priority=False
                )
            return "UNCERTAIN"

        # Below threshold -> Stranger
        self.alert_manager.trigger_alert(
            reason="Identity Score Below Threshold",
            details={"top_id": top_id, "fused_score": fused_score, "threshold": threshold},
            high_priority=False
        )
        return "STRANGER"
