"""
DualGuard — Module 2: Background Subtractor / Silhouette Extractor
===================================================================
Research Context
----------------
Silhouette extraction is the shared foundation for two distinct purposes in the
DualGuard pipeline, making it architecturally unique compared to all prior systems:

  PURPOSE 1 — Zone Classification (SSS Signal):
    The binary silhouette mask is analysed by the ZoneClassifier to compute the
    Silhouette Shape Score (SSS), a five-metric composite that estimates distance
    from the camera. Unlike all prior zone-switching systems that use bounding box
    height alone (which fails for tall/short subjects), SSS captures shape
    complexity — concavities, head-blob presence, leg separation — that correlates
    with proximity regardless of subject stature. This is Novel Contribution 2 of
    DualGuard (Section 1, research gap 2).

  PURPOSE 2 — Zone 3 Gait Recognition (GEI):
    When face quality is insufficient (Zone 3, >10 m), the silhouette sequence
    is accumulated over 15–30 frames to compute a Gait Energy Image (GEI), which
    is then matched against enrolled gait galleries by the GaitRecogniser module.
    This follows the RealGait approach (Zhang et al., 2022) applied to residential
    CCTV without specialised hardware.

Background Subtraction Approach
--------------------------------
OpenCV's MOG2 (Mixture of Gaussians v2, Zivkovic 2004) is used. MOG2 was chosen
over frame differencing (too noisy), GMM v1 (slow adaptation), and deep-learning
segmentation (too slow for edge CPU at 15 FPS target) because:
  • Adaptive to lighting changes (dawn/dusk, artificial lighting)
  • Shadow detection mode disabled — shadows degrade silhouette shape metrics
  • History parameter controls adaptation speed (default 500 frames ≈ 33 s at 15 FPS)
  • Morphological cleaning (erode→dilate with ellipse kernel) removes noise blobs
    that would corrupt SSS metrics, especially metric_3_head and metric_4_legs

The module MUST be called on every frame (not just detection frames) to keep the
background model continuously updated. This is a critical integration requirement
for main_pipeline.py.

References:
    Zivkovic, Z. (2004). Improved adaptive Gaussian mixture model for background
        subtraction. ICPR 2004.
    Zhang, Z. et al. (2022). RealGait: Gait Recognition for Person Re-Identification.
        AAAI 2022.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple, Dict, Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class SilhouetteExtractor:
    """
    MOG2-based person silhouette extractor for the DualGuard pipeline.

    This class wraps OpenCV's Background Subtractor MOG2, applies morphological
    noise cleaning, and returns binary silhouette masks cropped to each detected
    person's bounding box.

    The silhouette serves two roles in the pipeline:
      1. Input to ZoneClassifier.compute_sss() — shapes distance estimate
      2. Input to GaitFeatureExtractor.compute_gei() — enables Zone 3 identity

    Dual-use design is the key architectural insight: the same frame-level
    computation feeds both novel contributions (SSS and CZIC via gait).

    Parameters
    ----------
    history : int
        Number of frames used to build the background model. Larger history
        gives slower adaptation (better for static cameras). Default 500.
    var_threshold : float
        Mahalanobis distance threshold for foreground/background classification.
        Lower = more sensitive (more noise), higher = less sensitive. Default 16.
    detect_shadows : bool
        Whether to detect and mark shadows (127) separately. MUST be False
        for DualGuard — shadows corrupt SSS shape metrics and produce false
        head/leg blobs. Default False.
    morph_kernel_size : int
        Size of the elliptical structuring element for morphological cleaning.
        Applied as erode→dilate to remove noise while preserving body shape.
        Default 5.
    min_silhouette_area_px : int
        Minimum pixel area for a valid silhouette. Masks below this threshold
        are discarded and None is returned. Default 200 px.

    Example
    -------
    >>> extractor = SilhouetteExtractor()
    >>> # Must be called every frame to update background model:
    >>> mask = extractor.extract(frame, bbox=[x1, y1, x2, y2])
    >>> if mask is not None:
    ...     sss = zone_classifier.compute_sss(mask)
    """

    def __init__(
        self,
        history: int = 500,
        var_threshold: float = 16.0,
        detect_shadows: bool = False,
        morph_kernel_size: int = 5,
        min_silhouette_area_px: int = 200,
    ) -> None:
        """
        Initialise the MOG2 background subtractor and morphological kernel.

        Parameters
        ----------
        history : int
            Frame history for background model. See class docstring.
        var_threshold : float
            Mahalanobis threshold for background/foreground separation.
        detect_shadows : bool
            Must remain False for DualGuard — see class docstring rationale.
        morph_kernel_size : int
            Ellipse kernel size for erode/dilate cleaning.
        min_silhouette_area_px : int
            Minimum foreground pixel count for a usable silhouette.
        """
        if detect_shadows:
            logger.warning(
                "SilhouetteExtractor: detect_shadows=True will corrupt SSS shape "
                "metrics. Shadow pixels (value=127) are NOT foreground. "
                "Set detect_shadows=False as per DualGuard specification."
            )

        self.history = history
        self.var_threshold = var_threshold
        self.detect_shadows = detect_shadows
        self.morph_kernel_size = morph_kernel_size
        self.min_silhouette_area_px = min_silhouette_area_px

        # Create MOG2 background subtractor
        self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history,
            varThreshold=var_threshold,
            detectShadows=detect_shadows,
        )

        # Elliptical kernel for morphological cleaning
        # Ellipse is preferred over rectangle for body shapes — it avoids
        # creating sharp corners that corrupt SSS compactness metric
        self._morph_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (morph_kernel_size, morph_kernel_size),
        )

        logger.info(
            "SilhouetteExtractor initialised | history=%d | var_threshold=%.1f | "
            "kernel=%dx%d | min_area=%dpx",
            history,
            var_threshold,
            morph_kernel_size,
            morph_kernel_size,
            min_silhouette_area_px,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(
        self,
        frame: np.ndarray,
        bbox: Optional[list] = None,
    ) -> Optional[np.ndarray]:
        """
        Apply MOG2 to the full frame and return a cleaned silhouette mask.

        This method MUST be called on every frame (even frames where no bbox
        is provided) to keep the MOG2 background model continuously updated.
        Skipping frames causes the model to become stale and degrade quality.

        Processing steps:
          1. Apply MOG2 to full frame → raw foreground mask
          2. Morphological clean: erode (remove noise) → dilate (restore shape)
          3. If bbox provided: crop mask to person bounding box
          4. Threshold: reject if foreground pixel count < min_silhouette_area_px

        Parameters
        ----------
        frame : np.ndarray
            Full BGR frame from cv2.VideoCapture. Shape: (H, W, 3).
            Must not be None or empty — caller responsible for validation.
        bbox : list or None
            Bounding box [x1, y1, x2, y2] from PersonDetector. If None,
            the full-frame mask is returned (useful for background model
            maintenance). If provided, the mask is cropped to this region.

        Returns
        -------
        np.ndarray or None
            Binary uint8 mask (values 0 or 255) with shape matching the
            cropped bbox region. Returns None if:
              • bbox is None (model updated, no crop needed)
              • Silhouette area < min_silhouette_area_px (too small/noisy)
              • Bounding box is degenerate (zero area)

        Notes
        -----
        Return value of None does NOT indicate an error — it means no usable
        silhouette for the given bbox at this frame. The tracker should continue
        accumulating and try again next frame.
        """
        if frame is None or frame.size == 0:
            logger.warning("SilhouetteExtractor.extract() received empty frame.")
            return None

        # Apply MOG2 to full frame — this updates the background model regardless
        # of whether we return a crop. Critical: do NOT skip this line.
        full_mask = self._bg_subtractor.apply(frame)

        # Binarise: when detect_shadows=False all foreground is 255;
        # when True, shadows are 127 — threshold ensures only true foreground
        _, full_mask_binary = cv2.threshold(full_mask, 200, 255, cv2.THRESH_BINARY)

        # Morphological cleaning: erode noise → dilate to restore silhouette body
        cleaned_mask = self._morphological_clean(full_mask_binary)

        # If no bbox requested, return None (model was updated, task complete)
        if bbox is None:
            return None

        # Crop mask to person bounding box
        cropped = self._crop_mask(cleaned_mask, bbox, frame.shape)
        if cropped is None:
            return None

        # Quality gate: reject tiny/noisy silhouettes
        foreground_px = int(np.count_nonzero(cropped))
        if foreground_px < self.min_silhouette_area_px:
            logger.debug(
                "Silhouette rejected: %d px foreground < min %d px",
                foreground_px,
                self.min_silhouette_area_px,
            )
            return None

        return cropped

    def get_foreground_ratio(self, silhouette_mask: np.ndarray) -> float:
        """
        Compute the ratio of foreground pixels to total mask area.

        Used by EnrollmentManager to validate silhouette completeness:
            completeness = filled_pixels / bbox_area > 0.15

        Parameters
        ----------
        silhouette_mask : np.ndarray
            Binary mask (0 or 255) from extract().

        Returns
        -------
        float
            Ratio in [0.0, 1.0]. 0.0 for empty mask.
        """
        total = silhouette_mask.size
        if total == 0:
            return 0.0
        foreground = int(np.count_nonzero(silhouette_mask))
        return foreground / total

    def reset_background_model(self) -> None:
        """
        Reset the MOG2 model to a fresh state.

        Call this when the camera is repositioned or the scene changes
        significantly (e.g., lighting transitions). The model will
        re-learn the background over the next `history` frames.
        """
        self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=self.history,
            varThreshold=self.var_threshold,
            detectShadows=self.detect_shadows,
        )
        logger.info("SilhouetteExtractor: background model reset.")

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "SilhouetteExtractor":
        """
        Construct a SilhouetteExtractor from a DualGuard config dict.

        Parameters
        ----------
        config : dict
            Full parsed config.yaml dict. Reads 'background_subtraction' section.

        Returns
        -------
        SilhouetteExtractor
        """
        bg_cfg = config.get("background_subtraction", {})
        return cls(
            history=bg_cfg.get("history", 500),
            var_threshold=bg_cfg.get("var_threshold", 16.0),
            detect_shadows=False,  # always False — see class docstring
            morph_kernel_size=bg_cfg.get("morph_kernel_size", 5),
            min_silhouette_area_px=bg_cfg.get("min_silhouette_area_px", 200),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _morphological_clean(self, mask: np.ndarray) -> np.ndarray:
        """
        Apply erode→dilate morphological operations to reduce noise.

        Erosion removes small isolated foreground blobs (noise pixels,
        lighting flicker) that would corrupt SSS metric_3_head and
        metric_4_legs by creating spurious connected components.

        Dilation after erosion restores the silhouette body shape that
        erosion partially shrinks, preserving the structural geometry
        needed for SSS compactness and hull convexity metrics.

        Parameters
        ----------
        mask : np.ndarray
            Raw binary foreground mask from MOG2. uint8, values 0 or 255.

        Returns
        -------
        np.ndarray
            Morphologically cleaned binary mask, same shape as input.
        """
        eroded = cv2.erode(mask, self._morph_kernel, iterations=1)
        dilated = cv2.dilate(eroded, self._morph_kernel, iterations=1)
        return dilated

    def _crop_mask(
        self,
        mask: np.ndarray,
        bbox: list,
        frame_shape: Tuple[int, int, int],
    ) -> Optional[np.ndarray]:
        """
        Crop the full-frame mask to the person bounding box.

        Coordinates are clamped to frame boundaries to handle occasional
        YOLO outputs that slightly exceed frame dimensions.

        Parameters
        ----------
        mask : np.ndarray
            Full-frame binary mask, shape (H, W).
        bbox : list
            [x1, y1, x2, y2] bounding box coordinates (int or float).
        frame_shape : tuple
            (H, W, C) shape of the original frame for boundary clamping.

        Returns
        -------
        np.ndarray or None
            Cropped mask, or None if the resulting crop has zero area.
        """
        frame_h, frame_w = frame_shape[:2]

        x1 = max(0, int(bbox[0]))
        y1 = max(0, int(bbox[1]))
        x2 = min(frame_w, int(bbox[2]))
        y2 = min(frame_h, int(bbox[3]))

        if x2 <= x1 or y2 <= y1:
            logger.debug(
                "Degenerate bbox after clamping: [%d,%d,%d,%d]", x1, y1, x2, y2
            )
            return None

        crop = mask[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        return crop
