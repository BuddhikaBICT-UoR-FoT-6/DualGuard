"""
DualGuard — Module 12: Occlusion Detector
=========================================
Detects if a tracked person is carrying a large object (box, umbrella, etc.)
or is otherwise occluded. If so, their silhouette is compromised and should 
not be appended to the GEI (Gait Energy Image) sequence to avoid corrupting 
the Gait Recogniser.

This relies on two geometric heuristics:
  1. Aspect Ratio (Width / Height): A walking human typically has an AR < 0.6.
     If the AR spikes, they are carrying something wide.
  2. Solidity (Contour Area / Convex Hull Area): Represents how "solid" the
     shape is. A normal silhouette has a solidity around 0.6 to 0.8. Heavy
     occlusions or carrying objects significantly alter this.
"""

import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)

class OcclusionDetector:
    def __init__(self, max_aspect_ratio: float = 0.65, min_solidity: float = 0.45):
        """
        Parameters
        ----------
        max_aspect_ratio : float
            Maximum allowable width/height ratio. Default 0.65.
        min_solidity : float
            Minimum allowable contour solidity. Default 0.45.
        """
        self.max_aspect_ratio = max_aspect_ratio
        self.min_solidity = min_solidity

    def is_occluded(self, bbox: list[int], silhouette_mask: np.ndarray) -> bool:
        """
        Evaluate a detection for occlusions or carrying-objects.

        Parameters
        ----------
        bbox : list[int]
            Bounding box coordinates [x1, y1, x2, y2].
        silhouette_mask : np.ndarray
            Binary mask of the person from the background subtractor.

        Returns
        -------
        bool
            True if an occlusion is detected (silhouette is compromised).
        """
        x1, y1, x2, y2 = bbox
        width = max(1, x2 - x1)
        height = max(1, y2 - y1)

        aspect_ratio = width / float(height)
        if aspect_ratio > self.max_aspect_ratio:
            return True

        if silhouette_mask is None or silhouette_mask.size == 0:
            return True

        # Find the largest contour in the mask
        contours, _ = cv2.findContours(silhouette_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return True

        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        if area == 0:
            return True

        hull = cv2.convexHull(largest_contour)
        hull_area = cv2.contourArea(hull)

        if hull_area == 0:
            return True

        solidity = area / float(hull_area)
        if solidity < self.min_solidity:
            return True

        return False
