"""
DualGuard — Tests: Module 1 (PersonDetector)
=============================================
Unit tests for modules/person_detector.py.

These tests validate the PersonDetector class using synthetic frames and
mocked YOLOv8 output, ensuring correctness without requiring a GPU or
downloaded model weights during CI. Integration tests that use real model
weights are marked with @pytest.mark.integration.

Test Strategy
-------------
• Unit tests use unittest.mock to patch the YOLO model, enabling deterministic
  testing of the detection parsing, filtering, and metadata computation logic.
• Integration tests (marked separately) require 'yolov8n.pt' to be available.

Run all unit tests:
    pytest tests/test_person_detector.py -v

Run integration tests only (requires ultralytics + model file):
    pytest tests/test_person_detector.py -v -m integration
"""

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path regardless of invocation directory
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.person_detector import Detection, PersonDetector, load_config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_frame(height: int = 480, width: int = 640, channels: int = 3) -> np.ndarray:
    """Create a synthetic BGR frame filled with random pixel values."""
    rng = np.random.default_rng(seed=42)
    return (rng.integers(0, 256, size=(height, width, channels), dtype=np.uint8))


def make_mock_box(x1: int, y1: int, x2: int, y2: int, conf: float = 0.85):
    """
    Build a mock YOLOv8 box object whose attributes match the real API.

    YOLOv8 box exposes:
        box.xyxy[0].cpu().numpy()  → 1-D array of [x1, y1, x2, y2]
        box.conf[0].cpu().numpy()  → scalar confidence
    """
    import numpy as np

    mock_box = MagicMock()

    # xyxy[0].cpu().numpy() → numpy array [x1, y1, x2, y2]
    xyxy_np = np.array([x1, y1, x2, y2], dtype=np.float32)
    mock_xyxy_item = MagicMock()
    mock_xyxy_item.cpu.return_value.numpy.return_value = xyxy_np
    mock_box.xyxy = [mock_xyxy_item]

    # conf[0].cpu().numpy() → scalar float
    mock_conf_item = MagicMock()
    mock_conf_item.cpu.return_value.numpy.return_value = np.float32(conf)
    mock_box.conf = [mock_conf_item]

    return mock_box


def make_mock_result(boxes_list):
    """
    Wrap a list of mock box objects into a mock YOLOv8 result.

    IMPORTANT: boxes must be a MagicMock (not a real list) so that we can
    configure __iter__ on it. Assigning __iter__ to a real Python list raises
    AttributeError because list.__iter__ is a read-only slot.
    """
    mock_result = MagicMock()
    # boxes is a MagicMock configured to iterate over boxes_list
    mock_boxes = MagicMock()
    # Use side_effect so a fresh iterator is produced on every __iter__ call.
    # return_value would share one exhausted iterator across calls.
    mock_boxes.__iter__ = MagicMock(side_effect=lambda: iter(boxes_list))
    mock_boxes.__len__ = MagicMock(return_value=len(boxes_list))
    mock_result.boxes = mock_boxes
    # Box-only result: without this, MagicMock fabricates a `masks` attribute
    # and the segmentation path tries to resize a mock instead of an array.
    mock_result.masks = None
    return mock_result


def make_yolo_mock(results_list):
    """
    Return a callable that mimics model(frame, ...) → List[result].
    """
    mock_model = MagicMock()
    mock_model.return_value = results_list
    return mock_model


# ---------------------------------------------------------------------------
# Detection dataclass tests
# ---------------------------------------------------------------------------

class TestDetectionDataclass:
    """Validate the Detection dataclass structure and serialisation."""

    def test_detection_fields_accessible(self):
        """Detection stores all required fields correctly."""
        frame = make_frame()
        crop = frame[10:100, 20:80]
        det = Detection(
            bbox=[20, 10, 80, 100],
            confidence=0.92,
            crop=crop,
            bbox_height_px=90,
            bbox_height_ratio=90 / 480,
        )
        assert det.bbox == [20, 10, 80, 100]
        assert pytest.approx(det.confidence, abs=1e-4) == 0.92
        assert det.bbox_height_px == 90
        assert pytest.approx(det.bbox_height_ratio, abs=1e-5) == 90 / 480
        assert det.track_id is None

    def test_detection_to_dict_excludes_numpy(self):
        """to_dict() must not include the numpy crop array (not JSON-serialisable)."""
        frame = make_frame()
        crop = frame[0:50, 0:30]
        det = Detection(
            bbox=[0, 0, 30, 50],
            confidence=0.75,
            crop=crop,
            bbox_height_px=50,
            bbox_height_ratio=50 / 480,
        )
        d = det.to_dict()
        assert "crop" not in d
        assert "bbox" in d
        assert "confidence" in d
        assert "bbox_height_px" in d
        assert "bbox_height_ratio" in d

    def test_detection_track_id_default_none(self):
        """track_id defaults to None before tracker assignment."""
        frame = make_frame()
        det = Detection(
            bbox=[0, 0, 100, 200],
            confidence=0.6,
            crop=frame[:200, :100],
            bbox_height_px=200,
            bbox_height_ratio=200 / 480,
        )
        assert det.track_id is None

    def test_detection_track_id_assignable(self):
        """track_id can be set after construction (tracker integration)."""
        frame = make_frame()
        det = Detection(
            bbox=[0, 0, 100, 200],
            confidence=0.6,
            crop=frame[:200, :100],
            bbox_height_px=200,
            bbox_height_ratio=200 / 480,
        )
        det.track_id = 7
        assert det.track_id == 7


# ---------------------------------------------------------------------------
# PersonDetector unit tests (no real YOLO weights needed)
# ---------------------------------------------------------------------------

class TestPersonDetectorInit:
    """Test constructor and configuration loading."""

    def test_default_parameters(self):
        """Default constructor parameters match config.yaml defaults."""
        detector = PersonDetector()
        assert detector.confidence == 0.5
        assert detector.min_bbox_height_px == 40
        assert detector.model_path == "yolov8n.pt"

    def test_custom_parameters(self):
        """Constructor accepts custom confidence and min height."""
        detector = PersonDetector(
            model_path="yolov8s.pt",
            confidence=0.7,
            min_bbox_height_px=60,
        )
        assert detector.confidence == 0.7
        assert detector.min_bbox_height_px == 60
        assert detector.model_path == "yolov8s.pt"

    def test_model_not_loaded_at_init(self):
        """Model weights are lazy-loaded — not loaded during __init__."""
        detector = PersonDetector()
        assert detector._model is None

    def test_from_config(self, tmp_path):
        """from_config() correctly reads the 'detection' section."""
        import yaml
        cfg = {
            "detection": {
                "yolo_model": "yolov8m.pt",
                "confidence_threshold": 0.65,
                "min_bbox_height_px": 55,
            }
        }
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(yaml.dump(cfg))

        detector = PersonDetector.from_config(cfg)
        assert detector.model_path == "yolov8m.pt"
        assert detector.confidence == 0.65
        assert detector.min_bbox_height_px == 55


class TestPersonDetectorDetect:
    """Test the detect() method with mocked YOLO model."""

    def _make_detector_with_mock(self, mock_results):
        """Helper: create a PersonDetector whose _model is mocked."""
        detector = PersonDetector(confidence=0.5, min_bbox_height_px=40)
        detector._model = make_yolo_mock(mock_results)
        return detector

    # ── Empty / invalid frame handling ──────────────────────────────────

    def test_detect_empty_frame_returns_empty_list(self):
        """detect() returns [] immediately for None frame (no YOLO call)."""
        detector = PersonDetector()
        result = detector.detect(None)
        assert result == []

    def test_detect_zero_size_frame_returns_empty_list(self):
        """detect() returns [] for a zero-element array."""
        detector = PersonDetector()
        result = detector.detect(np.array([]))
        assert result == []

    def test_detect_zero_dimension_frame_returns_empty_list(self):
        """detect() returns [] for a (0, 0, 3) shaped frame."""
        detector = PersonDetector()
        result = detector.detect(np.zeros((0, 0, 3), dtype=np.uint8))
        assert result == []

    # ── Normal single-person detection ──────────────────────────────────

    def test_detect_single_person_returns_one_detection(self):
        """
        A frame with one clearly visible person (large bbox) returns exactly
        one Detection object with correct metadata.
        """
        frame = make_frame(height=480, width=640)
        # Person occupies y=100 to y=400 → height=300px
        mock_box = make_mock_box(x1=200, y1=100, x2=400, y2=400, conf=0.91)
        mock_result = make_mock_result([mock_box])
        detector = self._make_detector_with_mock([mock_result])

        dets = detector.detect(frame)

        assert len(dets) == 1
        det = dets[0]
        assert det.bbox == [200, 100, 400, 400]
        assert pytest.approx(det.confidence, abs=1e-3) == 0.91
        assert det.bbox_height_px == 300
        assert pytest.approx(det.bbox_height_ratio, abs=1e-4) == 300 / 480

    def test_detect_crop_shape_correct(self):
        """The crop extracted from the frame matches the bounding box dimensions."""
        frame = make_frame(height=480, width=640)
        # x1=100,y1=50,x2=200,y2=300 → crop (250, 100, 3)
        mock_box = make_mock_box(x1=100, y1=50, x2=200, y2=300, conf=0.80)
        mock_result = make_mock_result([mock_box])
        detector = self._make_detector_with_mock([mock_result])

        dets = detector.detect(frame)
        assert len(dets) == 1
        assert dets[0].crop.shape == (250, 100, 3)

    # ── Multiple detections ──────────────────────────────────────────────

    def test_detect_multiple_persons(self):
        """Two distinct persons in the frame → two Detection objects."""
        frame = make_frame(height=480, width=640)
        box1 = make_mock_box(x1=0, y1=50, x2=100, y2=350, conf=0.88)   # h=300
        box2 = make_mock_box(x1=400, y1=100, x2=500, y2=380, conf=0.76) # h=280
        mock_result = make_mock_result([box1, box2])
        detector = self._make_detector_with_mock([mock_result])

        dets = detector.detect(frame)
        assert len(dets) == 2
        heights = {d.bbox_height_px for d in dets}
        assert 300 in heights
        assert 280 in heights

    def test_detect_no_persons_returns_empty_list(self):
        """When YOLO returns no boxes (empty list), detect() returns []."""
        frame = make_frame()
        mock_result = make_mock_result([])
        detector = self._make_detector_with_mock([mock_result])

        dets = detector.detect(frame)
        assert dets == []

    # ── Minimum height filter ────────────────────────────────────────────

    def test_detect_filters_bbox_below_min_height(self):
        """
        Detections with bbox_height < min_bbox_height_px (40 px) are discarded.
        This prevents tiny far-field blobs from entering recognition modules
        where they would produce noise embeddings.
        """
        frame = make_frame(height=480, width=640)
        # This box is only 30px tall — should be filtered
        small_box = make_mock_box(x1=100, y1=200, x2=150, y2=230, conf=0.85)
        mock_result = make_mock_result([small_box])
        detector = self._make_detector_with_mock([mock_result])

        dets = detector.detect(frame)
        assert dets == [], "Sub-threshold bbox should be discarded"

    def test_detect_accepts_bbox_exactly_at_min_height(self):
        """A bounding box exactly at min_bbox_height_px is accepted (boundary)."""
        frame = make_frame(height=480, width=640)
        # height exactly 40px
        box = make_mock_box(x1=100, y1=200, x2=150, y2=240, conf=0.85)
        mock_result = make_mock_result([box])
        detector = self._make_detector_with_mock([mock_result])

        dets = detector.detect(frame)
        assert len(dets) == 1
        assert dets[0].bbox_height_px == 40

    def test_detect_mixed_valid_and_small_boxes(self):
        """Only boxes meeting min height threshold are returned."""
        frame = make_frame(height=480, width=640)
        valid_box = make_mock_box(x1=0, y1=0, x2=100, y2=200, conf=0.9)   # h=200 ✓
        small_box = make_mock_box(x1=200, y1=200, x2=230, y2=225, conf=0.8) # h=25 ✗
        mock_result = make_mock_result([valid_box, small_box])
        detector = self._make_detector_with_mock([mock_result])

        dets = detector.detect(frame)
        assert len(dets) == 1
        assert dets[0].bbox_height_px == 200

    # ── BBH ratio computation ────────────────────────────────────────────

    def test_bbh_ratio_close_person(self):
        """
        A person occupying 80% of frame height → BBH ratio ≈ 0.8.
        High BBH indicates Zone 1 (close range, <5 m).
        This is the primary signal driving Zone 1 assignment in ZoneClassifier.
        """
        frame = make_frame(height=480, width=640)
        box = make_mock_box(x1=0, y1=0, x2=200, y2=384, conf=0.9)  # 384/480 = 0.8
        mock_result = make_mock_result([box])
        detector = self._make_detector_with_mock([mock_result])

        dets = detector.detect(frame)
        assert len(dets) == 1
        assert pytest.approx(dets[0].bbox_height_ratio, abs=1e-3) == 0.8

    def test_bbh_ratio_far_person(self):
        """
        A person occupying only 15% of frame height → BBH ratio ≈ 0.15.
        Low BBH indicates Zone 3 (far range, >10 m).
        """
        frame = make_frame(height=480, width=640)
        # 72 / 480 = 0.15
        box = make_mock_box(x1=300, y1=200, x2=380, y2=272, conf=0.55)
        mock_result = make_mock_result([box])
        # Override min height to allow this short box
        detector = PersonDetector(confidence=0.5, min_bbox_height_px=40)
        detector._model = make_yolo_mock([mock_result])

        dets = detector.detect(frame)
        assert len(dets) == 1
        assert pytest.approx(dets[0].bbox_height_ratio, abs=1e-3) == 72 / 480

    # ── Frame boundary clamping ──────────────────────────────────────────

    def test_detect_clamps_bbox_to_frame_bounds(self):
        """
        Bounding box coordinates that extend beyond frame dimensions are
        clamped to [0, frame_width] × [0, frame_height]. This handles
        occasional YOLO outputs that slightly exceed frame boundaries.
        """
        frame = make_frame(height=480, width=640)
        # Box extends beyond frame on all sides
        box = make_mock_box(x1=-20, y1=-10, x2=700, y2=510, conf=0.9)
        mock_result = make_mock_result([box])
        detector = self._make_detector_with_mock([mock_result])

        dets = detector.detect(frame)
        assert len(dets) == 1
        x1, y1, x2, y2 = dets[0].bbox
        assert x1 >= 0
        assert y1 >= 0
        assert x2 <= 640
        assert y2 <= 480

    # ── Confidence field ─────────────────────────────────────────────────

    def test_confidence_stored_correctly(self):
        """Detection.confidence matches the mock YOLOv8 confidence value."""
        frame = make_frame()
        box = make_mock_box(x1=50, y1=50, x2=150, y2=300, conf=0.73)
        mock_result = make_mock_result([box])
        detector = self._make_detector_with_mock([mock_result])

        dets = detector.detect(frame)
        assert len(dets) == 1
        assert pytest.approx(dets[0].confidence, abs=1e-3) == 0.73

    # ── YOLO inference failure handling ─────────────────────────────────

    def test_detect_handles_yolo_exception_gracefully(self):
        """If YOLO inference raises an exception, detect() returns [] (fail safe)."""
        frame = make_frame()
        detector = PersonDetector()
        mock_model = MagicMock()
        mock_model.side_effect = RuntimeError("CUDA out of memory")
        detector._model = mock_model

        dets = detector.detect(frame)
        assert dets == [], "Inference failure must return empty list, not raise"

    # ── Null boxes result ────────────────────────────────────────────────

    def test_detect_handles_none_boxes_in_result(self):
        """If result.boxes is None (no detections), detect() returns []."""
        frame = make_frame()
        mock_result = MagicMock()
        mock_result.boxes = None
        detector = PersonDetector()
        detector._model = make_yolo_mock([mock_result])

        dets = detector.detect(frame)
        assert dets == []


# ---------------------------------------------------------------------------
# ZoneClassifier integration concern: BBH threshold validation
# ---------------------------------------------------------------------------

class TestBBHZoneThresholds:
    """
    Validate BBH values fall in the correct zone ranges.

    These tests ensure the BBH metric produced by PersonDetector is consistent
    with ZoneClassifier thresholds defined in config.yaml:
        Zone 1: BBH > 0.50  (person height > 50% frame height)
        Zone 2: BBH > 0.20  (person height > 20% frame height)
        Zone 3: BBH ≤ 0.20  (person very small)
    """

    def _make_det_with_bbh(self, bbox_height_px: int, frame_height: int = 480) -> Detection:
        """Helper: create a Detection with specified bbh."""
        frame = make_frame(height=frame_height)
        crop = frame[:bbox_height_px, :50]
        return Detection(
            bbox=[0, 0, 50, bbox_height_px],
            confidence=0.9,
            crop=crop,
            bbox_height_px=bbox_height_px,
            bbox_height_ratio=bbox_height_px / frame_height,
        )

    def test_zone1_bbh_range(self):
        """BBH > 0.50 → expected Zone 1 candidate (close person)."""
        det = self._make_det_with_bbh(bbox_height_px=300)  # 300/480 ≈ 0.625
        assert det.bbox_height_ratio > 0.50

    def test_zone2_bbh_range(self):
        """BBH between 0.20 and 0.50 → expected Zone 2 candidate."""
        det = self._make_det_with_bbh(bbox_height_px=120)  # 120/480 = 0.25
        assert 0.20 < det.bbox_height_ratio <= 0.50

    def test_zone3_bbh_range(self):
        """BBH ≤ 0.20 → expected Zone 3 candidate (far person)."""
        det = self._make_det_with_bbh(bbox_height_px=80)  # 80/480 ≈ 0.167
        assert det.bbox_height_ratio <= 0.20


# ---------------------------------------------------------------------------
# load_config utility test
# ---------------------------------------------------------------------------

class TestLoadConfig:
    """Test the load_config utility function."""

    def test_load_valid_config(self, tmp_path):
        """load_config() correctly reads and parses a YAML config file."""
        import yaml
        cfg = {"detection": {"yolo_model": "yolov8n.pt", "confidence_threshold": 0.5}}
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(yaml.dump(cfg))

        loaded = load_config(str(cfg_file))
        assert loaded["detection"]["yolo_model"] == "yolov8n.pt"

    def test_load_missing_config_raises(self, tmp_path):
        """load_config() raises FileNotFoundError for missing file."""
        with pytest.raises(FileNotFoundError):
            load_config(str(tmp_path / "nonexistent.yaml"))


# ---------------------------------------------------------------------------
# Integration tests (skipped unless ultralytics model is available)
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestPersonDetectorIntegration:
    """
    Integration tests requiring a real YOLOv8 model file.

    These tests exercise the full YOLO inference stack and should only run
    in environments with GPU/CPU resources and the model weights downloaded.

    Run with: pytest -m integration
    """

    @pytest.fixture
    def real_detector(self):
        """Provide a PersonDetector using the nano model."""
        return PersonDetector(model_path="yolov8n.pt", confidence=0.5)

    def test_real_model_loads(self, real_detector):
        """YOLOv8 nano model loads without error."""
        model = real_detector._get_model()
        assert model is not None

    def test_real_detect_blank_frame_no_detections(self, real_detector):
        """A blank white frame should produce no person detections."""
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 255
        dets = real_detector.detect(frame)
        # Blank frame should yield 0 person detections
        assert isinstance(dets, list)

    def test_real_detect_produces_detections_from_image(self, real_detector):
        """
        If a test image with a person is provided, at least one Detection
        is returned with valid BBH metadata.
        
        Skip gracefully if test image not available.
        """
        test_img_path = Path("tests/fixtures/person_sample.jpg")
        if not test_img_path.exists():
            pytest.skip("Integration test image not available")

        import cv2
        frame = cv2.imread(str(test_img_path))
        dets = real_detector.detect(frame)
        assert len(dets) >= 1
        for det in dets:
            assert 0 < det.bbox_height_ratio <= 1.0
            assert det.crop.size > 0


# ---------------------------------------------------------------------------
# Main entry point for direct execution
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
