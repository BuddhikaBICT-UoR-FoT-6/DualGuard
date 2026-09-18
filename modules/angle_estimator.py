"""
DualGuard — Module 14: Approach Angle Estimator
===============================================
Calculates a confidence penalty based on the person's trajectory angle.
A person walking straight towards the camera (ideal for Face/Gait) receives 
no penalty (1.0). A person walking diagonally or horizontally receives a 
penalty (e.g., 0.6) which is applied to their CZIC fused score, forcing the 
SBCA engine to accumulate more evidence before trusting the match.
"""

import numpy as np
import logging

logger = logging.getLogger(__name__)

class AngleEstimator:
    def __init__(self, history_frames: int = 15, max_penalty: float = 0.5):
        """
        Parameters
        ----------
        history_frames : int
            Number of recent centroids to use for trajectory calculation.
        max_penalty : float
            Maximum multiplier penalty (0.5 means score is cut in half).
        """
        self.history_frames = history_frames
        self.max_penalty = max_penalty

    def compute_penalty(self, centroids: list[tuple[int, int]]) -> float:
        """
        Compute the angle penalty based on a history of (x, y) centroids.
        Returns a multiplier between [max_penalty, 1.0].
        """
        if len(centroids) < 5:
            return 1.0  # Not enough history to penalize

        recent = centroids[-self.history_frames:]
        
        # Calculate dx and dy over the sequence
        start = recent[0]
        end = recent[-1]

        dx = abs(end[0] - start[0])
        dy = abs(end[1] - start[1])

        # If they haven't moved much at all, don't penalize based on noise
        if dx + dy < 20:
            return 1.0

        # Ideal approach: purely vertical movement (dx = 0)
        # Sideways approach: purely horizontal movement (dy = 0)
        # angle = atan(dx / dy). 0 means straight, pi/2 means sideways.
        
        if dy == 0:
            return self.max_penalty

        angle = np.arctan(dx / dy)  # radians, between 0 and pi/2

        # Map angle to penalty:
        # angle = 0 -> multiplier = 1.0
        # angle = pi/2 -> multiplier = max_penalty
        
        normalized_angle = angle / (np.pi / 2)  # [0, 1]
        penalty = 1.0 - (normalized_angle * (1.0 - self.max_penalty))

        return max(self.max_penalty, min(1.0, penalty))
