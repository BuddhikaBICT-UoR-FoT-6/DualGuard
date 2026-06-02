"""
Module 7: Cross-Zone Identity Correlator (CZIC)

This module fuses identity scores from Face Recognition (M4) and Gait Recognition (M6).
The fusion weights are dynamically adjusted based on the current tracking Zone (M3),
as well as the real-time Face Quality Score (FQS) and Silhouette Sequence Score (SSS).

Zones:
- Zone 1 (Close): Face is highly reliable. Weight heavily toward face.
- Zone 2 (Medium): Both are available. Use dynamic weighting (FQS vs SSS).
- Zone 3 (Far): Face is unreliable (even with SR). Weight heavily toward gait.
"""

import logging
from typing import Dict, Tuple, Optional

logger = logging.getLogger(__name__)

class CrossZoneIdentityCorrelator:
    def __init__(self, config: dict):
        """
        Initialise the CZIC with parameters from config.yaml.
        """
        czic_config = config.get("czic", {})
        self.agreement_threshold = czic_config.get("agreement_threshold", 0.80)
        self.conflict_threshold = czic_config.get("conflict_threshold", 0.40)
        
        # Temporal history for smoothing (tracklet_id -> list of predictions)
        self.history = {}

    def fuse_scores(
        self,
        face_scores: Dict[str, float],
        gait_scores: Dict[str, float],
        zone: int,
        fqs: float,
        sss: float
    ) -> Tuple[Optional[str], float, Dict[str, float], bool]:
        """
        Fuses face and gait scores dynamically based on zone and quality.

        Args:
            face_scores: Dict mapping identity to similarity score (0.0 to 1.0).
            gait_scores: Dict mapping identity to similarity score (0.0 to 1.0).
            zone: Current zone (1=Close, 2=Medium, 3=Far).
            fqs: Face Quality Score (0.0 to 1.0).
            sss: Silhouette Sequence Score (0.0 to 1.0).

        Returns:
            Tuple containing:
            - top_id (str): The predicted identity, or None if completely uncertain.
            - top_score (float): The fused confidence score.
            - fused_scores (Dict): The full fused score dictionary.
            - is_conflict (bool): True if face and gait strongly disagreed.
        """
        # Determine weights based on zone
        w_face, w_gait = self._calculate_weights(zone, fqs, sss)
        
        # Combine all possible identity candidates
        all_candidates = set(face_scores.keys()).union(set(gait_scores.keys()))
        fused_scores = {}
        
        for candidate in all_candidates:
            fs = face_scores.get(candidate, 0.0)
            gs = gait_scores.get(candidate, 0.0)
            
            # Weighted arithmetic mean
            fused = (w_face * fs) + (w_gait * gs)
            fused_scores[candidate] = fused

        if not fused_scores:
            return None, 0.0, {}, False
            
        # Sort candidates by fused score
        sorted_candidates = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        top_id, top_score = sorted_candidates[0]
        
        # Check for conflicts (if both modalities provided strong but DIFFERENT predictions)
        is_conflict = self._detect_conflict(face_scores, gait_scores)

        return top_id, top_score, fused_scores, is_conflict

    def _calculate_weights(self, zone: int, fqs: float, sss: float) -> Tuple[float, float]:
        """
        Calculate (w_face, w_gait) ensuring they sum to 1.0.
        """
        if zone == 1:
            # Zone 1 (Close): Face is king. Still use gait slightly if face is completely blocked?
            # Standard DualGuard spec: rely heavily on face.
            return 0.9, 0.1
            
        elif zone == 3:
            # Zone 3 (Far): Gait is king. Face is blurry.
            return 0.1, 0.9
            
        elif zone == 2:
            # Zone 2 (Medium): Dynamic weighting based on quality metrics
            total_quality = fqs + sss
            if total_quality == 0:
                return 0.5, 0.5 # fallback
            
            # Smooth the ratio to prevent total 100% reliance on one modality due to a brief bad frame
            w_face = fqs / total_quality
            w_gait = sss / total_quality
            
            # Ensure a minimum floor of 0.2 for the weaker modality in Zone 2 to maintain true fusion
            w_face = max(0.2, min(0.8, w_face))
            w_gait = 1.0 - w_face
            
            return w_face, w_gait
            
        else:
            logger.warning(f"Invalid zone {zone}, falling back to equal weighting.")
            return 0.5, 0.5

    def _detect_conflict(self, face_scores: Dict[str, float], gait_scores: Dict[str, float]) -> bool:
        """
        Detects if face and gait are strongly predicting DIFFERENT identities.
        """
        if not face_scores or not gait_scores:
            return False
            
        top_face_id = max(face_scores.items(), key=lambda x: x[1])
        top_gait_id = max(gait_scores.items(), key=lambda x: x[1])
        
        if top_face_id[0] != top_gait_id[0]:
            if top_face_id[1] > self.conflict_threshold and top_gait_id[1] > self.conflict_threshold:
                logger.warning(f"CZIC Conflict Detected: Face says {top_face_id[0]} ({top_face_id[1]:.2f}), Gait says {top_gait_id[0]} ({top_gait_id[1]:.2f})")
                return True
                
        return False
