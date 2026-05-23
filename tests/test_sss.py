"""
DualGuard — SSS (Silhouette Shape Score) Unit Tests
===================================================
Research Context
----------------
Silhouette Shape Score (SSS) is a composite score designed to estimate physical
proximity in a stature-invariant manner. By analysing the complexity of a person's
silhouette (e.g., limb separation, outline complexity, and concavities), the system
can distinguish close subjects from far ones, even if a tall subject at distance has
the same bounding box height as a short subject up close.

These unit tests verify SSS computation in isolation using synthetic binary masks:
  1. A simple vertical blob (representing a far-away, unresolved silhouette).
  2. A rich silhouette with distinct arms, legs, and head (representing a close subject).
"""

import cv2
import numpy as np
import pytest
from modules.zone_classifier import ZoneClassifier


@pytest.fixture
def zone_classifier() -> ZoneClassifier:
    """Fixture providing a default configured ZoneClassifier."""
    return ZoneClassifier()


def test_sss_empty_mask(zone_classifier: ZoneClassifier) -> None:
    """An empty or None mask should produce an SSS of 0.0."""
    assert zone_classifier.compute_sss(None) == 0.0

    empty_mask = np.zeros((100, 100), dtype=np.uint8)
    assert zone_classifier.compute_sss(empty_mask) == 0.0


def test_sss_simple_blob(zone_classifier: ZoneClassifier) -> None:
    """
    A simple vertical rectangle should yield a low SSS.
    
    A simple rectangular block has:
      - Low convexity (area matches hull area, convexity score ≈ 0).
      - No leg separation (1 blob in lower region).
      - Low aspect ratio (tall and narrow).
      - Low compactness outline complexity.
    This simulates a far subject where details are lost.
    """
    # Create a 200x100 mask
    mask = np.zeros((200, 100), dtype=np.uint8)
    # Draw a vertical rectangle in the middle
    cv2.rectangle(mask, (40, 10), (60, 190), 255, -1)

    sss = zone_classifier.compute_sss(mask)
    logger_msg = f"Simple blob SSS: {sss:.4f}"
    print(logger_msg)
    
    # Threshold for Zone 2 SSS is typically 0.40. Simple blob must be below this.
    assert sss < 0.40


def test_sss_rich_silhouette(zone_classifier: ZoneClassifier) -> None:
    """
    A rich silhouette with head, arms, and separated legs should yield a high SSS.
    
    This simulates a close-up subject with:
      - High convexity (concavities under arms, between legs).
      - High compactness (complex boundary outline).
      - Leg separation (at least 2 blobs in lower 25%).
      - Head blob (at least 1 blob in upper 25%).
      - Higher aspect ratio (wider due to arms/limbs).
    """
    # Create a 200x100 mask
    mask = np.zeros((200, 100), dtype=np.uint8)
    
    # Torso
    cv2.rectangle(mask, (35, 50), (65, 150), 255, -1)
    # Head
    cv2.circle(mask, (50, 25), 12, 255, -1)
    # Left leg
    cv2.rectangle(mask, (35, 150), (45, 195), 255, -1)
    # Right leg
    cv2.rectangle(mask, (55, 150), (65, 195), 255, -1)
    # Left arm extending out
    cv2.rectangle(mask, (15, 70), (35, 80), 255, -1)
    # Right arm extending out
    cv2.rectangle(mask, (65, 70), (85, 80), 255, -1)

    sss = zone_classifier.compute_sss(mask)
    logger_msg = f"Rich silhouette SSS: {sss:.4f}"
    print(logger_msg)
    
    # A rich silhouette must be higher than the Zone 2 threshold (0.40)
    assert sss > 0.40
    # And rich silhouette should be significantly larger than simple blob
    simple_mask = np.zeros((200, 100), dtype=np.uint8)
    cv2.rectangle(simple_mask, (40, 10), (60, 190), 255, -1)
    simple_sss = zone_classifier.compute_sss(simple_mask)
    assert sss > simple_sss
