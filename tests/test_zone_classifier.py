"""
DualGuard — Zone Classifier Unit Tests
======================================
Research Context
----------------
This test suite verifies the functionality of the multi-signal ZoneClassifier,
focusing on:
  1. Face Quality Score (FQS) computation under varying conditions (clear face,
     blurry face, no face).
  2. Bounding Box Height (BBH) ratio calculation.
  3. Correct zone classification logic under the defined multi-signal rules.
  4. Height invariance validation: proving that the Silhouette Shape Score (SSS)
     successfully compensates for bounding box height differences, preventing short
     subjects from being erroneously relegated to Zone 3 (far) when they are actually
     at mid-range (Zone 2).

All tests mock MTCNN to avoid downloading model weights during test execution.
"""

from unittest.mock import MagicMock
import cv2
import numpy as np
import pytest
from modules.zone_classifier import ZoneClassifier


@pytest.fixture
def mock_mtcnn() -> MagicMock:
    """Fixture providing a mock MTCNN face detector."""
    return MagicMock()


@pytest.fixture
def classifier(mock_mtcnn: MagicMock) -> ZoneClassifier:
    """Fixture providing a ZoneClassifier pre-configured with a mock MTCNN."""
    zc = ZoneClassifier()
    zc._mtcnn = mock_mtcnn
    return zc


def _create_checkerboard(width: int, height: int) -> np.ndarray:
    """Helper to create a high-contrast checkerboard image (high Laplacian variance)."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        for x in range(width):
            if (x // 4 + y // 4) % 2 == 0:
                img[y, x] = [255, 255, 255]
    return img


def test_fqs_clear_face(classifier: ZoneClassifier, mock_mtcnn: MagicMock) -> None:
    """A clear, sharp face in the crop should yield a high FQS."""
    # Create a 100x100 person crop
    person_crop = _create_checkerboard(100, 100)
    
    # Mock MTCNN to detect a face from x=30 to 70, y=20 to 60 (size 40x40)
    mock_mtcnn.detect.return_value = (np.array([[30, 20, 70, 60]]), np.array([0.99]))

    fqs, face_crop = classifier.compute_fqs(person_crop)
    
    assert face_crop is not None
    assert face_crop.shape == (40, 40, 3)
    # The checkerboard has high variance, so FQS should be high (capped at 1.0)
    assert fqs > 0.60


def test_fqs_blurry_face(classifier: ZoneClassifier, mock_mtcnn: MagicMock) -> None:
    """A blurry face should yield a low FQS compared to a clear one."""
    # Create a 100x100 person crop with sharp face
    person_crop_sharp = _create_checkerboard(100, 100)
    # Apply heavy Gaussian blur to simulate low quality
    person_crop_blurry = cv2.GaussianBlur(person_crop_sharp, (15, 15), 0)

    # Mock MTCNN to return same face bounding box for both
    mock_mtcnn.detect.return_value = (np.array([[30, 20, 70, 60]]), np.array([0.99]))

    fqs_sharp, _ = classifier.compute_fqs(person_crop_sharp)
    fqs_blurry, _ = classifier.compute_fqs(person_crop_blurry)

    print(f"Sharp FQS: {fqs_sharp:.4f} | Blurry FQS: {fqs_blurry:.4f}")
    assert fqs_blurry < fqs_sharp
    assert fqs_blurry < 0.30


def test_fqs_no_face(classifier: ZoneClassifier, mock_mtcnn: MagicMock) -> None:
    """FQS should be 0.0 and face_crop should be None when no face is detected."""
    person_crop = np.zeros((100, 100, 3), dtype=np.uint8)
    
    # Mock MTCNN to return no detections
    mock_mtcnn.detect.return_value = (None, None)

    fqs, face_crop = classifier.compute_fqs(person_crop)
    
    assert fqs == 0.0
    assert face_crop is None


def test_zone1_assignment(classifier: ZoneClassifier, mock_mtcnn: MagicMock) -> None:
    """High FQS and high BBH should assign the subject to Zone 1 (close range)."""
    # Create person crop (100x100) with a sharp checkerboard pattern
    person_crop = _create_checkerboard(100, 100)
    
    # Mock MTCNN to return large face (from x=10 to 90, y=10 to 90 -> area 6400 out of 10000)
    mock_mtcnn.detect.return_value = (np.array([[10, 10, 90, 90]]), np.array([0.99]))

    # Target: BBH = 0.6 (>0.5 threshold)
    result = classifier.classify(
        person_crop=person_crop,
        bbox_height_px=600,
        frame_height=1000,
        silhouette_mask=None
    )

    assert result["zone"] == 1
    assert result["fqs"] > 0.60
    assert result["bbh"] == 0.6


def test_zone3_assignment(classifier: ZoneClassifier, mock_mtcnn: MagicMock) -> None:
    """Low FQS, low BBH, and low SSS should default to Zone 3 (far range)."""
    person_crop = np.zeros((100, 100, 3), dtype=np.uint8)
    mock_mtcnn.detect.return_value = (None, None)

    # BBH = 0.1 (<0.2 threshold) and SSS = 0.1 (<0.4 threshold)
    result = classifier.classify(
        person_crop=person_crop,
        bbox_height_px=100,
        frame_height=1000,
        silhouette_mask=None
    )

    assert result["zone"] == 3
    assert result["fqs"] == 0.0
    assert result["bbh"] == 0.1
    assert result["sss"] == 0.0


def test_height_invariance(classifier: ZoneClassifier, mock_mtcnn: MagicMock) -> None:
    """
    Validate that stature does not corrupt zone classification.
    
    A tall subject and a short subject standing at the same mid-range distance
    should both be classified into Zone 2. SSS (which is stature-invariant)
    compensates for the low BBH of the short subject.
    """
    # Subject details
    # Both have a moderate face quality (FQS = 0.3)
    # SSS is high (0.5) because both are at mid-range distance and have a visible silhouette
    person_crop = _create_checkerboard(100, 100)
    
    # Mock MTCNN to produce a moderate FQS ≈ 0.3
    # Let's adjust mock so compute_fqs returns ~0.3. We can just mock compute_fqs directly
    # or craft a face box that yields a specific FQS.
    # To keep it robust, let's mock compute_fqs on this classifier instance
    classifier.compute_fqs = MagicMock(return_value=(0.30, person_crop[20:60, 20:60]))

    # Mock compute_sss to return 0.50 (rich silhouette)
    classifier.compute_sss = MagicMock(return_value=0.50)

    # Subject A: Tall (BBH = 0.30 > 0.20)
    result_tall = classifier.classify(
        person_crop=person_crop,
        bbox_height_px=300,
        frame_height=1000,
        silhouette_mask=np.ones((100, 50), dtype=np.uint8)
    )

    # Subject B: Short (BBH = 0.15 <= 0.20)
    result_short = classifier.classify(
        person_crop=person_crop,
        bbox_height_px=150,
        frame_height=1000,
        silhouette_mask=np.ones((100, 50), dtype=np.uint8)
    )

    # Both must be classified into Zone 2!
    assert result_tall["zone"] == 2
    assert result_short["zone"] == 2
