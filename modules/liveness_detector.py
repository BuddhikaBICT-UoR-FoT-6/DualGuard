"""
DualGuard — Module 13: Liveness Detector
========================================
Anti-spoofing defense for Zone 1. 
Evaluates cropped face regions to determine if they are live (3D face) 
or a spoof attempt (e.g., printed photo or iPad screen).

For this progress stage, we use a lightweight texture-analysis approach:
Laplacian Variance (Focus/Blur measurement).
Printed photos and digital screens inherently lack the high-frequency 
3D micro-textures of a real human face, often resulting in lower 
Laplacian variance or distinct moiré patterns.
"""

import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)

class LivenessDetector:
    def __init__(self, variance_threshold: float = 80.0):
        """
        Parameters
        ----------
        variance_threshold : float
            Minimum Laplacian variance to be considered "live".
            Below this threshold, the face is flagged as a spoof (too blurry/flat).
        """
        self.variance_threshold = variance_threshold

    def is_spoof(self, face_crop: np.ndarray) -> bool:
        """
        Evaluate if a cropped face is a spoof attempt.

        Parameters
        ----------
        face_crop : np.ndarray
            BGR image of the detected face (or person head region).

        Returns
        -------
        bool
            True if it's likely a spoof. False if it passes liveness checks.
        """
        if face_crop is None or face_crop.size == 0:
            return True

        # Convert to grayscale for texture analysis
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)

        # Compute the Laplacian of the image and then return the focus
        # measure, which is simply the variance of the Laplacian
        variance = cv2.Laplacian(gray, cv2.CV_64F).var()

        if variance < self.variance_threshold:
            logger.debug(f"Spoof detected! Laplacian variance ({variance:.1f}) < {self.variance_threshold}")
            return True

        return False
