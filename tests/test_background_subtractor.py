"""
DualGuard — Tests: Module 2 (SilhouetteExtractor)
==================================================
Unit tests for modules/background_subtractor.py.

Test Strategy
-------------
MOG2 requires sequential frame history to produce meaningful foreground masks —
it cannot be reliably tested with a single synthetic frame. The strategy here:

  • Unit tests mock cv2.createBackgroundSubtractorMOG2 and patch cv2 operations
    where MOG2 behaviour is deterministic given a fixed mock mask output.
  • Functional tests use a synthetic sequence: a static background with a
    moving white rectangle to represent a person. After enough warmup frames,
    MOG2 reliably detects the moving rectangle as foreground. These require
    opencv-python to be installed.
  • Integration tests (marked) exercise real morphological cleaning on known
    synthetic silhouette shapes and verify the quality gate.

Run unit tests (no camera/model required):
    pytest tests/test_background_subtractor.py -v

Run all including functional tests:
    pytest tests/test_background_subtractor.py -v -m "not integration"
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch, call
from typing import Optional

import numpy as np
import pytest
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.background_subtractor import SilhouetteExtractor


# ---------------------------------------------------------------------------
# Test Fixtures and Synthetic Data Helpers
# ---------------------------------------------------------------------------

def make_frame(height: int = 480, width: int = 640, fill: int = 50) -> np.ndarray:
    """Create a solid-colour BGR frame (simulates static background)."""
    return np.full((height, width, 3), fill, dtype=np.uint8)


def make_binary_mask(height: int = 200, width: int = 100, fill: int = 255) -> np.ndarray:
    """Create a solid binary mask (all foreground or all background)."""
    return np.full((height, width), fill, dtype=np.uint8)


def make_person_mask(height: int = 200, width: int = 80) -> np.ndarray:
    """
    Create a realistic binary person silhouette for testing.

    The silhouette is an upright rectangle (body) with a circular head blob
    at the top — mimics a rough human shape sufficient for SSS metric testing.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    # Body: fill central column
    body_top = height // 5
    mask[body_top:, width // 4: 3 * width // 4] = 255
    # Head blob: small ellipse at top
    cv2.ellipse(
        mask,
        (width // 2, height // 8),
        (width // 5, height // 10),
        0, 0, 360, 255, -1,
    )
    return mask


def make_warmup_sequence(
    height: int = 240,
    width: int = 320,
    n_warmup: int = 60,
) -> list:
    """
    Generate a sequence of frames to warm up the MOG2 background model.

    Returns (warmup_frames, moving_frame, bbox) where moving_frame has a
    white rectangle at the bbox location representing a person.
    """
    background = make_frame(height, width, fill=40)
    warmup_frames = [background.copy() for _ in range(n_warmup)]

    # Moving frame: add white person-sized rectangle
    person_frame = background.copy()
    x1, y1, x2, y2 = 100, 50, 180, 200
    person_frame[y1:y2, x1:x2] = 240  # bright foreground
    bbox = [x1, y1, x2, y2]

    return warmup_frames, person_frame, bbox


# ---------------------------------------------------------------------------
# Constructor Tests
# ---------------------------------------------------------------------------

class TestSilhouetteExtractorInit:
    """Validate constructor stores parameters and initialises MOG2."""

    def test_default_parameters_stored(self):
        """Constructor stores all default config values correctly."""
        ext = SilhouetteExtractor()
        assert ext.history == 500
        assert ext.var_threshold == 16.0
        assert ext.detect_shadows is False
        assert ext.morph_kernel_size == 5
        assert ext.min_silhouette_area_px == 200

    def test_custom_parameters_stored(self):
        """Custom parameters are stored and passed to MOG2."""
        ext = SilhouetteExtractor(
            history=300,
            var_threshold=20.0,
            morph_kernel_size=3,
            min_silhouette_area_px=100,
        )
        assert ext.history == 300
        assert ext.var_threshold == 20.0
        assert ext.morph_kernel_size == 3
        assert ext.min_silhouette_area_px == 100

    def test_bg_subtractor_created(self):
        """MOG2 background subtractor is created on init."""
        ext = SilhouetteExtractor()
        assert ext._bg_subtractor is not None

    def test_morph_kernel_shape(self):
        """Morphological kernel has the expected shape."""
        ext = SilhouetteExtractor(morph_kernel_size=5)
        assert ext._morph_kernel.shape == (5, 5)

    def test_detect_shadows_warning(self, caplog):
        """Passing detect_shadows=True logs a warning (not an error)."""
        import logging
        with caplog.at_level(logging.WARNING, logger="modules.background_subtractor"):
            ext = SilhouetteExtractor(detect_shadows=True)
        assert any("shadow" in record.message.lower() for record in caplog.records)

    def test_from_config(self):
        """from_config() reads the background_subtraction config section."""
        cfg = {
            "background_subtraction": {
                "history": 300,
                "var_threshold": 20.0,
                "morph_kernel_size": 3,
                "min_silhouette_area_px": 150,
            }
        }
        ext = SilhouetteExtractor.from_config(cfg)
        assert ext.history == 300
        assert ext.var_threshold == 20.0
        assert ext.morph_kernel_size == 3
        assert ext.min_silhouette_area_px == 150

    def test_from_config_detect_shadows_always_false(self):
        """from_config() always sets detect_shadows=False regardless of config."""
        cfg = {"background_subtraction": {}}
        ext = SilhouetteExtractor.from_config(cfg)
        assert ext.detect_shadows is False

    def test_from_config_defaults(self):
        """from_config() with empty config uses fallback defaults."""
        ext = SilhouetteExtractor.from_config({})
        assert ext.history == 500
        assert ext.min_silhouette_area_px == 200


# ---------------------------------------------------------------------------
# extract() — Input Validation
# ---------------------------------------------------------------------------

class TestExtractInputValidation:
    """Test that extract() handles degenerate inputs gracefully."""

    def test_extract_none_frame_returns_none(self):
        """extract() returns None for None frame — does not crash."""
        ext = SilhouetteExtractor()
        result = ext.extract(None, bbox=[0, 0, 100, 200])
        assert result is None

    def test_extract_empty_frame_returns_none(self):
        """extract() returns None for zero-element numpy array."""
        ext = SilhouetteExtractor()
        result = ext.extract(np.array([]), bbox=[0, 0, 100, 200])
        assert result is None

    def test_extract_no_bbox_returns_none_but_updates_model(self):
        """
        extract() with bbox=None returns None but still applies MOG2 to update
        the background model. This is the 'maintenance call' pattern used in
        main_pipeline.py to keep the model fresh every frame.
        """
        ext = SilhouetteExtractor()
        frame = make_frame()
        # Should not raise — model update is side-effect
        result = ext.extract(frame, bbox=None)
        assert result is None

    def test_extract_degenerate_bbox_returns_none(self):
        """A zero-area bounding box [x1==x2 or y1==y2] returns None."""
        ext = SilhouetteExtractor()
        frame = make_frame()
        result = ext.extract(frame, bbox=[100, 100, 100, 200])  # x1==x2
        assert result is None

    def test_extract_inverted_bbox_returns_none(self):
        """A bbox where x2 < x1 or y2 < y1 returns None (clamped to zero area)."""
        ext = SilhouetteExtractor()
        frame = make_frame()
        result = ext.extract(frame, bbox=[200, 200, 50, 50])  # inverted
        assert result is None


# ---------------------------------------------------------------------------
# extract() — Mocked MOG2 (deterministic behaviour)
# ---------------------------------------------------------------------------

class TestExtractWithMockedMOG2:
    """
    Test extract() logic by injecting a known mask directly into the pipeline,
    bypassing real MOG2 which needs warmup frames to be meaningful.

    Strategy: patch the _bg_subtractor.apply() to return a controlled mask,
    then verify the cropping, cleaning, and quality gate logic.
    """

    def _make_extractor_with_mock_mask(
        self,
        mock_mask: np.ndarray,
        min_area: int = 200,
    ) -> SilhouetteExtractor:
        """Create extractor whose MOG2 apply() returns mock_mask."""
        ext = SilhouetteExtractor(min_silhouette_area_px=min_area)
        ext._bg_subtractor = MagicMock()
        ext._bg_subtractor.apply.return_value = mock_mask
        return ext

    def test_extract_returns_cropped_mask_shape(self):
        """
        When MOG2 produces foreground in the bbox region, extract() returns
        a mask whose shape matches the bbox dimensions exactly.
        """
        frame = make_frame(height=480, width=640)
        # Full-frame mask with foreground in bbox region
        full_mask = np.zeros((480, 640), dtype=np.uint8)
        full_mask[100:400, 200:400] = 255  # person region

        ext = self._make_extractor_with_mock_mask(full_mask, min_area=10)
        result = ext.extract(frame, bbox=[200, 100, 400, 400])

        assert result is not None
        assert result.shape == (300, 200)  # (y2-y1, x2-x1)

    def test_extract_returns_binary_mask_values(self):
        """Output mask contains only 0 and 255 values (binary)."""
        frame = make_frame(height=480, width=640)
        full_mask = np.zeros((480, 640), dtype=np.uint8)
        full_mask[50:300, 50:200] = 255

        ext = self._make_extractor_with_mock_mask(full_mask, min_area=10)
        result = ext.extract(frame, bbox=[50, 50, 200, 300])

        assert result is not None
        unique_vals = np.unique(result)
        for v in unique_vals:
            assert v in (0, 255), f"Non-binary value {v} found in mask"

    def test_quality_gate_rejects_small_silhouette(self):
        """
        When foreground pixel count in the bbox is below min_silhouette_area_px,
        extract() returns None. This prevents noisy tiny blobs from entering
        the SSS and GEI computation pipelines.
        """
        frame = make_frame(height=480, width=640)
        # Only 100 foreground pixels in bbox region (below default 200 min)
        full_mask = np.zeros((480, 640), dtype=np.uint8)
        full_mask[100:110, 200:210] = 255  # 10×10 = 100 px

        # min_area=200 so this should be rejected
        ext = self._make_extractor_with_mock_mask(full_mask, min_area=200)
        result = ext.extract(frame, bbox=[190, 90, 220, 120])

        assert result is None, "Small silhouette should be rejected by quality gate"

    def test_quality_gate_accepts_sufficient_silhouette(self):
        """A silhouette with pixel count >= min_silhouette_area_px is accepted."""
        frame = make_frame(height=480, width=640)
        full_mask = np.zeros((480, 640), dtype=np.uint8)
        full_mask[100:300, 200:400] = 255  # 200×200 = 40000 px — well above any threshold

        ext = self._make_extractor_with_mock_mask(full_mask, min_area=200)
        result = ext.extract(frame, bbox=[200, 100, 400, 300])

        assert result is not None

    def test_bbox_clamped_to_frame_boundaries(self):
        """
        A bbox that extends beyond frame dimensions is clamped. The returned
        mask is the intersection of the bbox and the frame — not an error.
        """
        frame = make_frame(height=480, width=640)
        full_mask = np.zeros((480, 640), dtype=np.uint8)
        full_mask[400:480, 580:640] = 255

        ext = self._make_extractor_with_mock_mask(full_mask, min_area=10)
        # bbox extends beyond frame bounds
        result = ext.extract(frame, bbox=[580, 400, 700, 550])

        # Should not raise — result shape = (min(550,480)-400, min(700,640)-580)
        # = (80, 60)
        assert result is not None
        assert result.shape == (80, 60)

    def test_shadow_pixels_not_counted_as_foreground(self):
        """
        Shadow pixels (value=127) from MOG2 are NOT counted as foreground.
        The binarise threshold (>200 → 255) excludes them. This verifies the
        critical research requirement that shadows don't corrupt SSS metrics.
        """
        frame = make_frame(height=480, width=640)
        full_mask = np.zeros((480, 640), dtype=np.uint8)
        # Shadow region (127) — should NOT be treated as foreground
        full_mask[100:300, 200:400] = 127

        # With min_area=200: shadow pixels should not count → rejected
        ext = self._make_extractor_with_mock_mask(full_mask, min_area=200)
        result = ext.extract(frame, bbox=[200, 100, 400, 300])

        # Either None (rejected) or all-zero mask
        if result is not None:
            assert np.count_nonzero(result) == 0, \
                "Shadow pixels (127) must not appear as foreground in output mask"

    def test_mog2_apply_called_every_frame(self):
        """
        MOG2's apply() must be called on every frame, even when bbox=None.
        This verifies the critical architectural requirement that the background
        model is updated continuously, not only on detection frames.
        """
        frame = make_frame()
        full_mask = np.zeros((480, 640), dtype=np.uint8)

        ext = self._make_extractor_with_mock_mask(full_mask)

        # Call with no bbox (maintenance-only call)
        ext.extract(frame, bbox=None)
        assert ext._bg_subtractor.apply.call_count == 1

        # Call with bbox
        ext.extract(frame, bbox=[0, 0, 100, 200])
        assert ext._bg_subtractor.apply.call_count == 2


# ---------------------------------------------------------------------------
# Morphological cleaning tests (opencv-based, no warmup needed)
# ---------------------------------------------------------------------------

class TestMorphologicalCleaning:
    """
    Directly test _morphological_clean() with known synthetic masks.

    These tests verify that the erode→dilate sequence:
      1. Removes isolated single-pixel noise blobs
      2. Preserves large connected foreground regions
    """

    def test_erode_dilate_removes_isolated_noise(self):
        """
        Single-pixel noise blobs in the mask should be removed by erosion.
        A 5×5 kernel erodes blobs smaller than ~2 pixels in all directions.
        """
        ext = SilhouetteExtractor(morph_kernel_size=5)
        mask = np.zeros((100, 100), dtype=np.uint8)
        # Add isolated single pixels (noise)
        mask[10, 10] = 255
        mask[50, 50] = 255
        mask[80, 80] = 255

        cleaned = ext._morphological_clean(mask)

        # All single-pixel noise should be gone
        assert np.count_nonzero(cleaned) == 0, \
            "Isolated single-pixel noise should be removed by morphological cleaning"

    def test_erode_dilate_preserves_large_blob(self):
        """
        A large foreground region (well above kernel size) survives the
        erode→dilate cycle — the body silhouette is preserved.
        """
        ext = SilhouetteExtractor(morph_kernel_size=5)
        mask = np.zeros((200, 200), dtype=np.uint8)
        # Large 60×100 foreground rectangle (simulates body)
        mask[50:150, 70:130] = 255

        cleaned = ext._morphological_clean(mask)

        # Large region should survive (area may slightly shrink at edges but remain)
        assert np.count_nonzero(cleaned) > 0, \
            "Large body silhouette should survive morphological cleaning"

    def test_kernel_size_3_less_aggressive_than_5(self):
        """
        A smaller kernel is less aggressive — more noise survives but less
        silhouette is damaged. This validates kernel size is configurable.
        """
        mask = np.zeros((50, 50), dtype=np.uint8)
        # Medium noise blob (4×4 px)
        mask[20:24, 20:24] = 255

        ext_3 = SilhouetteExtractor(morph_kernel_size=3)
        ext_5 = SilhouetteExtractor(morph_kernel_size=5)

        cleaned_3 = ext_3._morphological_clean(mask)
        cleaned_5 = ext_5._morphological_clean(mask)

        # Kernel=5 should remove more than kernel=3
        count_3 = np.count_nonzero(cleaned_3)
        count_5 = np.count_nonzero(cleaned_5)
        assert count_5 <= count_3, \
            "Larger kernel should remove at least as much noise as smaller kernel"


# ---------------------------------------------------------------------------
# get_foreground_ratio()
# ---------------------------------------------------------------------------

class TestGetForegroundRatio:
    """Test the silhouette completeness metric used by EnrollmentManager."""

    def test_all_foreground_returns_1(self):
        """All-white mask → ratio = 1.0."""
        ext = SilhouetteExtractor()
        mask = make_binary_mask(100, 80, fill=255)
        ratio = ext.get_foreground_ratio(mask)
        assert pytest.approx(ratio, abs=1e-5) == 1.0

    def test_all_background_returns_0(self):
        """All-black mask → ratio = 0.0."""
        ext = SilhouetteExtractor()
        mask = make_binary_mask(100, 80, fill=0)
        ratio = ext.get_foreground_ratio(mask)
        assert ratio == 0.0

    def test_half_foreground_returns_0_5(self):
        """Mask with exactly half foreground → ratio ≈ 0.5."""
        ext = SilhouetteExtractor()
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[:50, :] = 255  # top half white
        ratio = ext.get_foreground_ratio(mask)
        assert pytest.approx(ratio, abs=1e-5) == 0.5

    def test_empty_mask_returns_0(self):
        """Zero-size mask → ratio = 0.0 (no division by zero)."""
        ext = SilhouetteExtractor()
        mask = np.zeros((0, 0), dtype=np.uint8)
        ratio = ext.get_foreground_ratio(mask)
        assert ratio == 0.0

    def test_enrollment_completeness_threshold(self):
        """
        Verify that a realistic person silhouette (>15% completeness) passes
        the enrollment quality check defined in config.yaml:
            silhouette_completeness_min: 0.15
        """
        ext = SilhouetteExtractor()
        mask = make_person_mask(height=200, width=80)
        ratio = ext.get_foreground_ratio(mask)
        assert ratio > 0.15, \
            f"Realistic person silhouette completeness {ratio:.3f} should exceed 0.15"


# ---------------------------------------------------------------------------
# reset_background_model()
# ---------------------------------------------------------------------------

class TestResetBackgroundModel:
    """Test that resetting the background model creates a fresh MOG2 instance."""

    def test_reset_creates_new_subtractor(self):
        """reset_background_model() replaces _bg_subtractor with a new object."""
        ext = SilhouetteExtractor()
        original_subtractor = ext._bg_subtractor
        ext.reset_background_model()
        assert ext._bg_subtractor is not original_subtractor

    def test_reset_subtractor_is_functional(self):
        """After reset, the new subtractor can process frames without error."""
        ext = SilhouetteExtractor()
        ext.reset_background_model()
        frame = make_frame()
        # Should not raise
        result = ext.extract(frame, bbox=None)
        assert result is None  # No bbox → maintenance call → None


# ---------------------------------------------------------------------------
# Functional test: real MOG2 with synthetic moving person
# ---------------------------------------------------------------------------

class TestFunctionalMOG2:
    """
    Functional tests using real MOG2 on a synthetic video sequence.

    A static background is warmed up for N frames, then a bright rectangle
    (representing a person) appears. After warmup, MOG2 should reliably
    detect the rectangle as foreground.

    These tests require opencv-python and take ~0.3s (no GPU needed).
    """

    def test_mog2_detects_foreground_after_warmup(self):
        """
        After 60-frame warmup on a static background, a newly appearing
        person-sized rectangle is detected as foreground (silhouette is non-None
        and has meaningful pixel count).
        """
        warmup_frames, person_frame, bbox = make_warmup_sequence(
            height=240, width=320, n_warmup=60
        )
        ext = SilhouetteExtractor(min_silhouette_area_px=50)

        # Warmup: build background model
        for frame in warmup_frames:
            ext.extract(frame, bbox=None)

        # Detection frame: person appears
        result = ext.extract(person_frame, bbox=bbox)

        assert result is not None, \
            "MOG2 should detect moving rectangle as foreground after 60-frame warmup"
        assert np.count_nonzero(result) >= 50, \
            "Detected foreground should have at least 50 pixels"

    def test_mog2_stable_background_returns_none_or_minimal(self):
        """
        On a perfectly static background (no motion), extract() should return
        None (below quality gate) or a very small foreground area after warmup.
        This verifies the system doesn't fire on background noise.
        """
        background = make_frame(height=240, width=320, fill=50)
        ext = SilhouetteExtractor(min_silhouette_area_px=200)

        # Full warmup on exact same frame
        for _ in range(80):
            ext.extract(background, bbox=None)

        # Same background frame — should be suppressed
        bbox = [50, 50, 150, 200]
        result = ext.extract(background, bbox=bbox)

        # Either None (no foreground) or very few pixels
        if result is not None:
            foreground_px = np.count_nonzero(result)
            assert foreground_px < 200, \
                f"Static background produced {foreground_px} px foreground — too many"

    def test_mog2_output_is_binary(self):
        """
        The returned mask from extract() contains only 0 and 255 values —
        no shadow pixels (127), no intermediate values.
        """
        warmup_frames, person_frame, bbox = make_warmup_sequence(n_warmup=60)
        ext = SilhouetteExtractor()

        for frame in warmup_frames:
            ext.extract(frame, bbox=None)

        result = ext.extract(person_frame, bbox=bbox)

        if result is not None:
            unique_vals = set(np.unique(result).tolist())
            assert unique_vals.issubset({0, 255}), \
                f"Mask contains non-binary values: {unique_vals - {0, 255}}"

    def test_continuous_update_improves_detection(self):
        """
        Calling extract() on every frame (as required by the spec) produces
        better foreground separation than calling it only occasionally. This
        is a qualitative test: after full warmup, pixel count should be higher
        than after partial warmup.
        """
        warmup_frames, person_frame, bbox = make_warmup_sequence(
            height=240, width=320, n_warmup=80
        )

        ext_full = SilhouetteExtractor(min_silhouette_area_px=10)
        ext_partial = SilhouetteExtractor(min_silhouette_area_px=10)

        # Full warmup
        for frame in warmup_frames:
            ext_full.extract(frame, bbox=None)

        # Partial warmup (only 10 frames)
        for frame in warmup_frames[:10]:
            ext_partial.extract(frame, bbox=None)

        full_result = ext_full.extract(person_frame, bbox=bbox)
        partial_result = ext_partial.extract(person_frame, bbox=bbox)

        full_px = np.count_nonzero(full_result) if full_result is not None else 0
        partial_px = np.count_nonzero(partial_result) if partial_result is not None else 0

        # Full warmup should produce at least as many foreground pixels as partial
        assert full_px >= partial_px, \
            "More warmup frames should produce equal or better foreground detection"


# ---------------------------------------------------------------------------
# Crop mask helper tests
# ---------------------------------------------------------------------------

class TestCropMask:
    """Direct tests for the _crop_mask internal helper."""

    def test_crop_matches_bbox_dimensions(self):
        """Cropped mask shape matches [y1:y2, x1:x2] slice of full mask."""
        ext = SilhouetteExtractor()
        mask = np.ones((480, 640), dtype=np.uint8) * 255
        crop = ext._crop_mask(mask, [100, 50, 300, 400], (480, 640, 3))
        assert crop is not None
        assert crop.shape == (350, 200)  # (400-50, 300-100)

    def test_crop_clamps_out_of_bounds_bbox(self):
        """bbox coordinates beyond frame boundaries are clamped."""
        ext = SilhouetteExtractor()
        mask = np.ones((480, 640), dtype=np.uint8) * 255
        crop = ext._crop_mask(mask, [-10, -5, 700, 500], (480, 640, 3))
        assert crop is not None
        assert crop.shape == (480, 640)  # clamped to full frame

    def test_crop_zero_area_returns_none(self):
        """bbox with x1==x2 or y1==y2 returns None."""
        ext = SilhouetteExtractor()
        mask = np.ones((480, 640), dtype=np.uint8) * 255
        assert ext._crop_mask(mask, [100, 100, 100, 300], (480, 640, 3)) is None
        assert ext._crop_mask(mask, [100, 200, 300, 200], (480, 640, 3)) is None


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
