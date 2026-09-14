"""
DualGuard — Night Vision Enhancer (Module 11)
=============================================
Provides automatic low-light detection and multi-stage image enhancement
so the full DualGuard pipeline (MTCNN, ArcFace, MOG2, GEI) remains
operational in darkness without requiring specialist hardware.

Enhancement pipeline (applied in order when night mode is active):
  Stage 1 — IR greyscale normalisation
             Detects pure IR greyscale frames (single-channel or
             desaturated BGR) and converts them to 3-channel BGR so all
             downstream modules receive a consistent format.

  Stage 2 — CLAHE (Contrast Limited Adaptive Histogram Equalisation)
             Applied in CIE-L*a*b* colour space so only luminance is
             boosted, preserving skin-tone hues needed by ArcFace.
             ClipLimit and tile size are configurable.

  Stage 3 — Denoising (optional, disabled by default)
             cv2.fastNlMeansDenoisingColored removes sensor noise that
             appears at high ISO / low-light gain. Can be enabled via
             config when camera produces heavy grain.

  Stage 4 — Gamma correction
             Applies a power-law curve (gamma < 1.0 → brighter) to
             the already-CLAHE-enhanced frame as a final lift.

  Stage 5 — Night-mode FQS offset injection
             Returns a `night_mode_active` flag that the ZoneClassifier
             uses to relax the Zone-1 FQS threshold, preventing
             everyone from being pushed to Zone 3 simply because their
             face is dim.

Usage in main.py:
    nv = NightVisionEnhancer.from_config(config)
    frame, night_active = nv.process(frame)
"""

import cv2
import numpy as np
import logging
from typing import Tuple, Dict, Any

logger = logging.getLogger(__name__)


class NightVisionEnhancer:
    """
    Automatic night-mode detection and multi-stage frame enhancement.

    Parameters
    ----------
    brightness_threshold : float
        Mean pixel luminance (0-255) below which night mode activates.
    clahe_clip_limit : float
        CLAHE clip limit — higher values give more contrast but can
        introduce artefacts around edges.
    clahe_tile_size : int
        CLAHE tile grid size (square). Smaller tiles give finer local
        contrast, larger tiles give smoother global enhancement.
    gamma : float
        Gamma correction exponent. Values < 1.0 brighten the image.
        Applied after CLAHE as a final lift.
    denoise : bool
        Enable cv2.fastNlMeansDenoisingColored. Accurate but slow (~30ms
        per frame). Keep False for real-time operation on CPU.
    denoise_h : int
        Filter strength for luminance denoising (default 10).
    fqs_night_offset : float
        Added to the computed FQS when night mode is active, relaxing the
        Zone-1 entry threshold so dim but genuine faces are still
        classified correctly.
    """

    def __init__(
        self,
        brightness_threshold: float = 60.0,
        clahe_clip_limit: float = 3.0,
        clahe_tile_size: int = 8,
        gamma: float = 0.55,
        denoise: bool = False,
        denoise_h: int = 10,
        fqs_night_offset: float = 0.10,
    ):
        self.brightness_threshold = brightness_threshold
        self.clahe_clip_limit     = clahe_clip_limit
        self.clahe_tile_size      = clahe_tile_size
        self.gamma                = gamma
        self.denoise              = denoise
        self.denoise_h            = denoise_h
        self.fqs_night_offset     = fqs_night_offset

        # Pre-build CLAHE object (reuse across frames — no per-frame alloc)
        self._clahe = cv2.createCLAHE(
            clipLimit=clahe_clip_limit,
            tileGridSize=(clahe_tile_size, clahe_tile_size),
        )

        # Pre-build gamma LUT (256-entry lookup table)
        self._gamma_lut = self._build_gamma_lut(gamma)

        self._night_active = False
        logger.info(
            "NightVisionEnhancer initialised | brightness_thresh=%.1f | "
            "clahe_clip=%.1f | gamma=%.2f | denoise=%s",
            brightness_threshold, clahe_clip_limit, gamma, denoise,
        )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, bool]:
        """
        Detect low-light conditions and enhance the frame if needed.

        Parameters
        ----------
        frame : np.ndarray
            BGR or single-channel frame from cv2.VideoCapture.

        Returns
        -------
        enhanced_frame : np.ndarray
            3-channel BGR frame, enhanced when night mode was active.
        night_mode_active : bool
            True if the frame was identified as low-light and processed.
        """
        # Stage 1 — normalise IR / greyscale frames to BGR
        frame = self._ensure_bgr(frame)

        # Compute mean luminance
        luminance = self._mean_luminance(frame)
        self._night_active = luminance < self.brightness_threshold

        if not self._night_active:
            return frame, False

        # Stage 2 — CLAHE in L*a*b*
        frame = self._apply_clahe(frame)

        # Stage 3 — optional denoising
        if self.denoise:
            frame = cv2.fastNlMeansDenoisingColored(
                frame, None,
                h=self.denoise_h,
                hColor=self.denoise_h,
                templateWindowSize=7,
                searchWindowSize=21,
            )

        # Stage 4 — gamma correction via LUT
        frame = cv2.LUT(frame, self._gamma_lut)

        return frame, True

    @property
    def fqs_offset(self) -> float:
        """FQS offset to apply when night mode is active (else 0.0)."""
        return self.fqs_night_offset if self._night_active else 0.0

    @property
    def is_active(self) -> bool:
        return self._night_active

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _ensure_bgr(frame: np.ndarray) -> np.ndarray:
        """Convert single-channel IR frames to 3-channel BGR."""
        if frame.ndim == 2:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.shape[2] == 1:
            return cv2.cvtColor(frame[:, :, 0], cv2.COLOR_GRAY2BGR)
        return frame

    @staticmethod
    def _mean_luminance(bgr: np.ndarray) -> float:
        """Mean luminance in the L channel (CIE L*a*b*)."""
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        return float(lab[:, :, 0].mean())

    def _apply_clahe(self, bgr: np.ndarray) -> np.ndarray:
        """Apply CLAHE to only the L channel in L*a*b*."""
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l_eq = self._clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2BGR)

    @staticmethod
    def _build_gamma_lut(gamma: float) -> np.ndarray:
        """Build an 8-bit gamma correction lookup table."""
        inv_gamma = 1.0 / gamma
        table = np.array(
            [((i / 255.0) ** inv_gamma) * 255 for i in range(256)],
            dtype=np.uint8,
        )
        return table

    # ------------------------------------------------------------------ #
    # Factory
    # ------------------------------------------------------------------ #

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "NightVisionEnhancer":
        """Construct from DualGuard config dict."""
        nv_cfg = config.get("night_vision", {})
        return cls(
            brightness_threshold = nv_cfg.get("brightness_threshold", 60.0),
            clahe_clip_limit     = nv_cfg.get("clahe_clip_limit", 3.0),
            clahe_tile_size      = nv_cfg.get("clahe_tile_size", 8),
            gamma                = nv_cfg.get("gamma", 0.55),
            denoise              = nv_cfg.get("denoise", False),
            denoise_h            = nv_cfg.get("denoise_h", 10),
            fqs_night_offset     = nv_cfg.get("fqs_night_offset", 0.10),
        )
