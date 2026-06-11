"""
DualGuard — Module 3: Zone Classifier
=====================================
Research Context
----------------
Residential CCTV alert suppression systems rely on accurate distance estimation to
apply appropriate classification modalities (face recognition at close range vs. gait
recognition at a distance). Prior systems typically rely solely on bounding box
height (BBH) to estimate distance. However, BBH is highly sensitive to physical stature:
a tall child and a short adult at the same distance will produce vastly different BBH
ratios, leading to incorrect zone assignment and recognition failure.

DualGuard introduces a multi-signal ZoneClassifier that combines three signals:
  1. Face Quality Score (FQS): Employs MTCNN to evaluate face detection area and sharpness.
  2. Bounding Box Height (BBH): Normalised height of the person detection.
  3. Silhouette Shape Score (SSS): A novel composite of 5 morphological silhouette metrics
     that capture shape complexity (convexity, compactness, head/leg segmentation, and aspect
     ratio). SSS is stature-invariant because silhouette complexity depends on perspective
     and limb articulation, not physical height.

By fusing these signals, the ZoneClassifier dynamically assigns the person to one of
three distance-based recognition zones:
  - Zone 1 (Close, <5 m): ArcFace face recognition. Requires high FQS and BBH.
  - Zone 2 (Mid-range, 5–10 m): Fused face/gait or high-quality face recognition.
  - Zone 3 (Far, >10 m): Silhouette-based Gait Energy Image (GEI) gait recognition.

References:
  - Zhang, Z. et al. (2022). RealGait: Gait Recognition for Person Re-Identification.
  - Viola, P., & Jones, M. (2001). Robust Real-Time Face Detection.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class ZoneClassifier:
    """
    Multi-signal zone classifier for the DualGuard pipeline.

    Calculates Face Quality Score (FQS), Bounding Box Height (BBH) ratio, and
    Silhouette Shape Score (SSS) to classify a detected person into Zone 1, 2, or 3.

    Research Justification
    ----------------------
    Zone classification acts as a gating mechanism:
      - Zone 1: High FQS and BBH. The subject is close, enabling facial recognition.
      - Zone 2: Moderate FQS/BBH or high SSS (complex silhouette structure indicating
        a mid-distance subject).
      - Zone 3: Default zone. Face is small/blurry or absent. Requires gait analysis.
    """

    def __init__(
        self,
        fqs_zone1_threshold: float = 0.60,
        fqs_zone2_threshold: float = 0.20,
        bbh_zone1_threshold: float = 0.50,
        bbh_zone2_threshold: float = 0.20,
        sss_zone2_threshold: float = 0.40,
        sss_weights: Optional[Dict[str, float]] = None,
        min_face_px: int = 20,
        device: Optional[str] = None,
    ) -> None:
        """
        Initialise the ZoneClassifier.

        Parameters
        ----------
        fqs_zone1_threshold : float
            Minimum Face Quality Score for Zone 1.
        fqs_zone2_threshold : float
            Minimum Face Quality Score for Zone 2.
        bbh_zone1_threshold : float
            Minimum Bounding Box Height ratio for Zone 1.
        bbh_zone2_threshold : float
            Minimum Bounding Box Height ratio for Zone 2.
        sss_zone2_threshold : float
            Minimum Silhouette Shape Score for Zone 2.
        sss_weights : dict, optional
            Weights for the 5 silhouette metrics. If None, uses defaults from spec.
        min_face_px : int
            Minimum face size (width/height) for MTCNN detection.
        device : str, optional
            Torch device for MTCNN inference.
        """
        self.fqs_zone1_threshold = fqs_zone1_threshold
        self.fqs_zone2_threshold = fqs_zone2_threshold
        self.bbh_zone1_threshold = bbh_zone1_threshold
        self.bbh_zone2_threshold = bbh_zone2_threshold
        self.sss_zone2_threshold = sss_zone2_threshold
        self.min_face_px = min_face_px
        self.device = device

        # Load or default SSS weights
        default_weights = {
            "hull_convexity": 0.30,
            "compactness": 0.30,
            "head_separability": 0.20,
            "leg_separation": 0.15,
            "aspect_ratio": 0.05,
        }
        if sss_weights:
            self.sss_weights = {k: sss_weights.get(k, default_weights[k]) for k in default_weights}
        else:
            self.sss_weights = default_weights

        # Try to load learned SSS classifier
        self._sss_clf = None
        model_path = Path(__file__).resolve().parent.parent / "models" / "sss_classifier.pkl"
        if model_path.exists():
            try:
                with open(model_path, "rb") as f:
                    self._sss_clf = pickle.load(f)
                logger.info("Loaded learned SSS classifier from %s", model_path.name)
            except Exception as e:
                logger.warning("Failed to load learned SSS classifier: %s", e)

        self._mtcnn = None

        logger.info(
            "ZoneClassifier initialised | FQS thresholds: (Z1=%.2f, Z2=%.2f) | "
            "BBH thresholds: (Z1=%.2f, Z2=%.2f) | SSS threshold (Z2=%.2f)",
            self.fqs_zone1_threshold,
            self.fqs_zone2_threshold,
            self.bbh_zone1_threshold,
            self.bbh_zone2_threshold,
            self.sss_zone2_threshold,
        )

    def _get_mtcnn(self) -> Any:
        """Lazy-load the MTCNN model on first use."""
        if self._mtcnn is None:
            try:
                from facenet_pytorch import MTCNN
                self._mtcnn = MTCNN(
                    image_size=160,
                    margin=0,
                    min_face_size=self.min_face_px,
                    thresholds=[0.6, 0.7, 0.7],
                    keep_all=False,
                    device=self.device,
                )
                logger.info("MTCNN face detector loaded successfully.")
            except ImportError as exc:
                raise ImportError(
                    "facenet-pytorch is required: pip install facenet-pytorch"
                ) from exc
        return self._mtcnn

    def compute_fqs(self, person_crop: np.ndarray) -> Tuple[float, Optional[np.ndarray]]:
        """
        Compute the Face Quality Score (FQS) and crop the face.

        Uses MTCNN to detect a face within the person crop, then calculates FQS
        based on the detected face area and blurriness (variance of Laplacian).

        Parameters
        ----------
        person_crop : np.ndarray
            BGR image crop of the detected person.

        Returns
        -------
        fqs : float
            The computed Face Quality Score in range [0.0, 1.0].
        face_crop : np.ndarray or None
            BGR cropped face image if a face is detected, otherwise None.
        """
        if person_crop is None or person_crop.size == 0:
            return 0.0, None

        crop_h, crop_w, _ = person_crop.shape

        # Convert BGR to RGB for MTCNN
        person_crop_rgb = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)

        mtcnn = self._get_mtcnn()
        try:
            # MTCNN returns bounding box(es) and detection probabilities
            boxes, _ = mtcnn.detect(person_crop_rgb, landmarks=False)
        except Exception as e:
            logger.warning("MTCNN face detection failed: %s", e)
            return 0.0, None

        if boxes is None or len(boxes) == 0:
            return 0.0, None

        # Take the first (largest/highest probability) face detection
        box = boxes[0]
        fx1, fy1, fx2, fy2 = map(int, box)

        # Clamp bounding box coordinates to the person crop boundaries
        fx1 = max(0, min(fx1, crop_w - 1))
        fy1 = max(0, min(fy1, crop_h - 1))
        fx2 = max(0, min(fx2, crop_w))
        fy2 = max(0, min(fy2, crop_h))

        face_w = fx2 - fx1
        face_h = fy2 - fy1

        if face_w <= 0 or face_h <= 0:
            return 0.0, None

        # Extract BGR face crop
        face_crop = person_crop[fy1:fy2, fx1:fx2]
        if face_crop.size == 0:
            return 0.0, None

        # Calculate face area score relative to person crop
        face_area_score = (face_w * face_h) / (crop_w * crop_h)

        # Calculate blur score using Laplacian variance
        try:
            gray_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
            lap_var = cv2.Laplacian(gray_face, cv2.CV_64F).var()
            blur_score = lap_var / 1000.0
        except Exception as e:
            logger.warning("Failed to compute blur score: %s", e)
            blur_score = 0.0

        # FQS composite calculation
        fqs = min(face_area_score * blur_score * 10.0, 1.0)
        return float(fqs), face_crop

    def compute_bbh(self, bbox_height_px: int, frame_height: int) -> float:
        """
        Compute the Bounding Box Height (BBH) ratio.

        Parameters
        ----------
        bbox_height_px : int
            Height of the bounding box in pixels.
        frame_height : int
            Height of the original video frame in pixels.

        Returns
        -------
        bbh : float
            Normalised bounding box height in range [0.0, 1.0].
        """
        if frame_height <= 0:
            return 0.0
        return min(max(float(bbox_height_px) / frame_height, 0.0), 1.0)

    def compute_sss(self, mask: np.ndarray) -> float:
        """
        Compute the Silhouette Shape Score (SSS) from the binary mask.

        Uses contour analysis and connected components to extract 5 key metrics
        representing the physical distance/closeness of the target, independent of
        stature.

        Parameters
        ----------
        mask : np.ndarray
            Binary silhouette mask (values 0 or 255).

        Returns
        -------
        sss : float
            Silhouette Shape Score in range [0.0, 1.0].
        """
        if mask is None or mask.size == 0 or np.count_nonzero(mask) == 0:
            return 0.0

        # Find external contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 0.0

        # Select the largest contour by area (assumed to be the subject)
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        if area <= 0:
            return 0.0

        # --- Metric 1: Hull Convexity ---
        hull = cv2.convexHull(largest)
        hull_area = cv2.contourArea(hull)
        metric_1 = 1.0 - (area / hull_area) if hull_area > 0 else 0.0

        # --- Metric 2: Compactness ---
        perimeter = cv2.arcLength(largest, True)
        metric_2 = min((perimeter**2) / (4.0 * np.pi * area) / 10.0, 1.0)

        # --- Metric 3: Head Separability ---
        # Look for distinct components in the upper 25% of the mask
        mask_h, mask_w = mask.shape
        upper_h = max(1, mask_h // 4)
        upper_mask = mask[:upper_h, :]
        n_head_blobs = max(0, cv2.connectedComponents(upper_mask)[0] - 1)
        metric_3 = 1.0 if n_head_blobs >= 1 else 0.0

        # --- Metric 4: Leg Separation ---
        # Look for distinct components in the lower 25% of the mask (legs)
        lower_y = max(1, 3 * mask_h // 4)
        lower_mask = mask[lower_y:, :]
        n_leg_blobs = max(0, cv2.connectedComponents(lower_mask)[0] - 1)
        metric_4 = 1.0 if n_leg_blobs >= 2 else 0.0

        # --- Metric 5: Aspect Ratio ---
        x, y, w, h = cv2.boundingRect(largest)
        metric_5 = min((w / h) * 2.0, 1.0) if h > 0 else 0.0

        # Composite calculation
        if self._sss_clf is not None:
            # Learned classifier (predict probability of class 1 / Far)
            features = np.array([[metric_1, metric_2, metric_3, metric_4, metric_5]])
            # predict_proba returns [prob_class_0, prob_class_1]
            try:
                sss = float(self._sss_clf.predict_proba(features)[0][1])
            except Exception as e:
                logger.error("Error predicting SSS with classifier: %s", e)
                sss = 0.0
        else:
            # Fallback to manual weights
            w_conv = self.sss_weights["hull_convexity"]
            w_comp = self.sss_weights["compactness"]
            w_head = self.sss_weights["head_separability"]
            w_legs = self.sss_weights["leg_separation"]
            w_aspect = self.sss_weights["aspect_ratio"]
    
            sss = (
                w_conv * metric_1
                + w_comp * metric_2
                + w_head * metric_3
                + w_legs * metric_4
                + w_aspect * metric_5
            )

        return float(min(max(sss, 0.0), 1.0))

    def classify(
        self,
        person_crop: np.ndarray,
        bbox_height_px: int,
        frame_height: int,
        silhouette_mask: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Classify the person into Zone 1, 2, or 3 based on composite signals.

        Parameters
        ----------
        person_crop : np.ndarray
            BGR image crop of the person.
        bbox_height_px : int
            Bounding box height in pixels.
        frame_height : int
            Full frame height in pixels.
        silhouette_mask : np.ndarray, optional
            Binary silhouette mask of the person crop.

        Returns
        -------
        result : dict
            Dictionary containing:
              - "zone" (int): The assigned zone (1, 2, or 3).
              - "fqs" (float): Face Quality Score.
              - "bbh" (float): Bounding Box Height ratio.
              - "sss" (float): Silhouette Shape Score.
              - "face_crop" (np.ndarray or None): BGR face crop if detected.
        """
        # Calculate individual signals
        fqs, face_crop = self.compute_fqs(person_crop)
        bbh = self.compute_bbh(bbox_height_px, frame_height)
        sss = self.compute_sss(silhouette_mask) if silhouette_mask is not None else 0.0

        face_h_px = face_crop.shape[0] if face_crop is not None else 0

        # Zone Classification Rules
        # Zone 1 requires the face to be absolutely large enough (>45px) to not need Super-Resolution
        if face_h_px >= 45 and (fqs > self.fqs_zone1_threshold or (fqs > self.fqs_zone2_threshold and bbh > self.bbh_zone1_threshold)):
            zone = 1
        elif fqs > self.fqs_zone2_threshold or bbh > self.bbh_zone2_threshold or sss > self.sss_zone2_threshold:
            zone = 2
        else:
            zone = 3

        return {
            "zone": zone,
            "fqs": fqs,
            "bbh": bbh,
            "sss": sss,
            "face_crop": face_crop,
        }

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ZoneClassifier":
        """
        Construct a ZoneClassifier from a DualGuard config dict.

        Parameters
        ----------
        config : dict
            Full parsed config.yaml dict. Reads 'zone_classifier' and
            'face_recognition' sections.

        Returns
        -------
        ZoneClassifier
        """
        zc_cfg = config.get("zone_classifier", {})
        fr_cfg = config.get("face_recognition", {})

        return cls(
            fqs_zone1_threshold=zc_cfg.get("fqs_zone1_threshold", 0.60),
            fqs_zone2_threshold=zc_cfg.get("fqs_zone2_threshold", 0.20),
            bbh_zone1_threshold=zc_cfg.get("bbh_zone1_threshold", 0.50),
            bbh_zone2_threshold=zc_cfg.get("bbh_zone2_threshold", 0.20),
            sss_zone2_threshold=zc_cfg.get("sss_zone2_threshold", 0.40),
            sss_weights=zc_cfg.get("sss_weights"),
            min_face_px=fr_cfg.get("min_face_px", 20),
            device=None,  # Config doesn't specify device, defaults to CPU/Auto
        )
