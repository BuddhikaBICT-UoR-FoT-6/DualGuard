"""
DualGuard — Module 1: Person Detector
======================================
Research Context
----------------
Residential CCTV alert fatigue is primarily caused by the inability to distinguish
enrolled residents from unknown individuals across varying distances. This module
forms the entry point of the DualGuard pipeline, providing bounding boxes and
preliminary distance metadata for every detected person in each frame.

The detector uses YOLOv8 (Ultralytics), a real-time object detection architecture
that supersedes earlier approaches such as Viola-Jones (2001) Haar cascades and HOG
detectors. YOLOv8 provides reliable person detection across all three DualGuard
distance zones (Zone 1 <5 m, Zone 2 5–10 m, Zone 3 >10 m), even at small bounding
box heights, making it the appropriate foundation for the downstream zone classifier.

The bounding box height ratio (bbox_height / frame_height) is used as one of three
signals (BBH) in the ZoneClassifier. A tall bounding box implies proximity; a small
box implies greater distance. This is a simple but robust initial estimate before
the Silhouette Shape Score (SSS) further refines zone assignment.

Reference:
    Ultralytics YOLOv8 — https://github.com/ultralytics/ultralytics
    Original real-time detection lineage: Viola & Jones (2001), FERET (1997)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Dict, Any

import numpy as np
import yaml

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """
    Represents a single person detection within a video frame.

    Attributes
    ----------
    bbox : list[int]
        Bounding box coordinates [x1, y1, x2, y2] in pixel space.
    confidence : float
        YOLOv8 detection confidence in range [0.0, 1.0].
    crop : np.ndarray
        Cropped BGR image of the detected person region.
    bbox_height_px : int
        Absolute bounding box height in pixels. Used directly as the raw
        BBH signal before normalisation in ZoneClassifier.
    bbox_height_ratio : float
        Bounding box height normalised by the frame height (bbox_height_px /
        frame_height). Serves as the BBH (Bounding Box Height) signal in the
        multi-signal zone classifier. Higher ratio → person is closer.
    track_id : int or None
        Optional tracking ID assigned by the PersonTracker. None at detection
        time before tracking integration.
    """
    bbox: List[int]
    confidence: float
    crop: np.ndarray
    bbox_height_px: int
    bbox_height_ratio: float
    mask_crop: Optional[np.ndarray] = None
    track_id: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to dict (excludes numpy array for JSON logging)."""
        return {
            "bbox": self.bbox,
            "confidence": round(self.confidence, 4),
            "bbox_height_px": self.bbox_height_px,
            "bbox_height_ratio": round(self.bbox_height_ratio, 4),
            "track_id": self.track_id,
        }


class PersonDetector:
    """
    YOLOv8-based person detector for the DualGuard pipeline.

    This class wraps the Ultralytics YOLOv8 object detection model, filtering
    detections to the 'person' class (COCO class index 0) and enriching each
    detection with bounding box height metadata used downstream by the
    ZoneClassifier.

    Research Justification
    ----------------------
    YOLOv8 is chosen over classical Viola-Jones (2001) Haar cascades because:
      • Viola-Jones fails to detect small/blurry persons at distance (>5 m).
      • YOLOv8n (nano) runs at >30 FPS on CPU, meeting the 15 FPS minimum
        performance target defined in Section 10 of the DualGuard specification.
      • Single-stage detection avoids per-region computation overhead.

    The minimum bounding box height filter (min_bbox_height_px, default 40 px)
    prevents extremely small detections from propagating into recognition modules
    where they would produce unreliable embeddings. This threshold is referenced
    in the DualGuard config.yaml rather than hardcoded here.

    Parameters
    ----------
    model_path : str
        Path to the YOLO weights file (e.g., 'yolov8n.pt'). The model will be
        downloaded automatically by Ultralytics if not present locally.
    confidence : float, optional
        Minimum detection confidence threshold. Default 0.5.
    min_bbox_height_px : int, optional
        Minimum bounding box height in pixels. Detections below this height are
        discarded. Default 40 px.
    device : str, optional
        Inference device ('cpu', 'cuda', 'cuda:0', etc.). If None, auto-selects.

    Example
    -------
    >>> detector = PersonDetector("yolov8n.pt", confidence=0.5)
    >>> detections = detector.detect(frame)
    >>> for d in detections:
    ...     print(d.bbox, d.bbox_height_ratio)
    """

    PERSON_CLASS_ID: int = 0  # COCO dataset: class 0 = person

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence: float = 0.5,
        min_bbox_height_px: int = 40,
        device: Optional[str] = None,
    ) -> None:
        """
        Initialise the PersonDetector with a YOLOv8 model.

        Parameters
        ----------
        model_path : str
            YOLO weights path or model name (auto-downloaded if not found).
        confidence : float
            Detection confidence threshold [0.0, 1.0].
        min_bbox_height_px : int
            Minimum height (px) for a detection to be returned.
        device : str or None
            Torch device string. Auto-selects GPU if available when None.
        """
        self.model_path = model_path
        self.confidence = confidence
        self.min_bbox_height_px = min_bbox_height_px
        self.device = device

        self._model = None  # lazy-loaded on first detect() call
        logger.info(
            "PersonDetector initialised | model=%s | conf=%.2f | min_h=%dpx",
            model_path,
            confidence,
            min_bbox_height_px,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run YOLOv8 person detection on a single BGR frame.

        Filters results to class 0 (person), applies minimum bounding box
        height filter, and enriches each result with the normalised bounding
        box height ratio (BBH signal for ZoneClassifier).

        Parameters
        ----------
        frame : np.ndarray
            Input frame in BGR format with shape (H, W, 3). This is the
            standard OpenCV frame format from cv2.VideoCapture.

        Returns
        -------
        List[Detection]
            List of Detection dataclass instances, one per detected person.
            Returns an empty list if no persons are detected or if the frame
            is invalid.

        Notes
        -----
        The method is designed to be called on every frame in the pipeline
        loop (see main_pipeline.py). Downstream modules (tracker, zone
        classifier) consume the returned list directly.
        """
        if frame is None or frame.size == 0:
            logger.warning("PersonDetector.detect() received empty frame — skipping.")
            return []

        frame_height, frame_width = frame.shape[:2]
        if frame_height == 0 or frame_width == 0:
            logger.warning("PersonDetector.detect() received zero-dimension frame.")
            return []

        model = self._get_model()

        try:
            results = model(
                frame,
                conf=self.confidence,
                classes=[self.PERSON_CLASS_ID],
                verbose=False,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("YOLOv8 inference failed: %s", exc)
            return []

        detections: List[Detection] = []
        for result in results:
            boxes = result.boxes
            masks = result.masks
            if boxes is None:
                continue
            for i, box in enumerate(boxes):
                mask_data = masks.data[i] if masks is not None else None
                det = self._parse_box(box, mask_data, frame, frame_height, frame_width)
                if det is not None:
                    detections.append(det)

        logger.debug(
            "PersonDetector: %d person(s) detected in %dx%d frame.",
            len(detections),
            frame_width,
            frame_height,
        )
        return detections

    def detect_stream(self, video_path: str):
        """
        Generator that yields detection lists frame-by-frame from a video file.

        This convenience method supports both offline evaluation (file path)
        and live camera streams (integer camera index cast to string).

        Parameters
        ----------
        video_path : str
            Path to a video file OR a string-cast integer for camera index.

        Yields
        ------
        tuple[int, np.ndarray, List[Detection]]
            (frame_number, frame, detections) for each frame processed.

        Example
        -------
        >>> for frame_num, frame, dets in detector.detect_stream("walk.mp4"):
        ...     process(dets)
        """
        import cv2  # deferred import — cv2 not needed at module level

        source = int(video_path) if video_path.isdigit() else video_path
        cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            logger.error("Cannot open video source: %s", video_path)
            return

        frame_num = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                detections = self.detect(frame)
                yield frame_num, frame, detections
                frame_num += 1
        finally:
            cap.release()
            logger.info("Stream closed after %d frames.", frame_num)

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "PersonDetector":
        """
        Construct a PersonDetector from a DualGuard config dict.

        Parameters
        ----------
        config : dict
            Full parsed config.yaml as a Python dict. Reads 'detection' section.

        Returns
        -------
        PersonDetector
        """
        det_cfg = config.get("detection", {})
        return cls(
            model_path=det_cfg.get("yolo_model", "yolov8n.pt"),
            confidence=det_cfg.get("confidence_threshold", 0.5),
            min_bbox_height_px=det_cfg.get("min_bbox_height_px", 40),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_model(self):
        """Lazy-load the YOLO model on first inference call."""
        if self._model is None:
            try:
                from ultralytics import YOLO  # deferred — not needed at import
                self._model = YOLO(self.model_path)
                if self.device:
                    self._model.to(self.device)
                logger.info("YOLOv8 model loaded: %s", self.model_path)
            except ImportError as exc:
                raise ImportError(
                    "ultralytics is required: pip install ultralytics>=8.0.0"
                ) from exc
        return self._model

    def _parse_box(
        self,
        box,
        mask_data,
        frame: np.ndarray,
        frame_height: int,
        frame_width: int,
    ) -> Optional[Detection]:
        """
        Parse a single YOLOv8 box result into a Detection dataclass.

        Applies the minimum bounding box height filter and crops the person
        region from the frame.

        Parameters
        ----------
        box : ultralytics.engine.results.Boxes
            Single box object from YOLOv8 results.
        frame : np.ndarray
            Original BGR frame for cropping.
        frame_height : int
            Frame height in pixels (used for BBH normalisation).
        frame_width : int
            Frame width in pixels (used for crop clamping).

        Returns
        -------
        Detection or None
            None if the detection fails the minimum height filter or if
            the crop region is degenerate.
        """
        try:
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            x1, y1, x2, y2 = (
                max(0, int(xyxy[0])),
                max(0, int(xyxy[1])),
                min(frame_width, int(xyxy[2])),
                min(frame_height, int(xyxy[3])),
            )
        except (IndexError, AttributeError, ValueError) as exc:
            logger.debug("Box parsing failed: %s", exc)
            return None

        bbox_height_px = y2 - y1
        bbox_width_px = x2 - x1

        # Discard degenerate or too-small detections
        if bbox_height_px < self.min_bbox_height_px or bbox_width_px <= 0:
            logger.debug(
                "Detection discarded: h=%dpx < min=%dpx", bbox_height_px, self.min_bbox_height_px
            )
            return None

        # Crop person region from frame
        crop = frame[y1:y2, x1:x2].copy()
        if crop.size == 0:
            return None

        confidence = float(box.conf[0].cpu().numpy())
        bbox_height_ratio = bbox_height_px / frame_height
        
        mask_crop = None
        if mask_data is not None:
            import cv2
            m = mask_data.cpu().numpy()
            if m.shape != (frame_height, frame_width):
                m = cv2.resize(m, (frame_width, frame_height), interpolation=cv2.INTER_NEAREST)
            mask_crop = m[y1:y2, x1:x2]
            mask_crop = (mask_crop * 255).astype(np.uint8)

        return Detection(
            bbox=[x1, y1, x2, y2],
            confidence=confidence,
            crop=crop,
            bbox_height_px=bbox_height_px,
            bbox_height_ratio=bbox_height_ratio,
            mask_crop=mask_crop,
        )


# ---------------------------------------------------------------------------
# Utility: load config helper (used across multiple modules)
# ---------------------------------------------------------------------------

def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """
    Load the DualGuard YAML configuration file.

    Parameters
    ----------
    config_path : str
        Path to config.yaml relative to the project root.

    Returns
    -------
    dict
        Parsed configuration dictionary.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"DualGuard config not found: {path.resolve()}")
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)
