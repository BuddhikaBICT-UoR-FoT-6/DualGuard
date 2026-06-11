"""
DualGuard — Module 4: Face Recogniser
=====================================
Research Context
----------------
Residential CCTV alert suppression relies heavily on facial recognition at close range
(Zone 1, <5 m) to suppress alerts for known residents. DualGuard uses ArcFace via
InsightFace's model group (specifically buffalo_l) to achieve state-of-the-art
facial verification accuracy.

Unlike classical systems that perform detection and recognition in separate non-optimized
stages, InsightFace leverages single-stage alignment and feature extraction on the face crop.
This module extracts 512-dimensional L2-normalised face embeddings. Verification is
performed against a locally stored resident gallery by evaluating the cosine similarity
(dot product of normalised embeddings). If the similarity exceeds the configured
threshold, the subject is recognised; otherwise, they are treated as 'unknown'.

To support robust deployment, this module:
  1. Lazy-loads the heavy deep learning models on first inference.
  2. Implements pickle-based gallery persistence for enrolling residents.
  3. Uses stature-invariant multi-template support (each identity can have multiple enrolled faces).

References:
  - Deng, J. et al. (2019). ArcFace: Additive Angular Margin Loss for Deep Face Recognition.
    CVPR 2019.
  - InsightFace — https://github.com/deepinsight/insightface
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class FaceRecogniser:
    """
    InsightFace-based face embedding extractor and matcher for the DualGuard pipeline.

    Handles loading/saving of the resident face gallery, extracting 512-D facial
    embeddings, and matching query face crops against the gallery.
    """

    def __init__(
        self,
        model_name: str = "buffalo_l",
        similarity_threshold: float = 0.50,
        gallery_path: str = "./data/galleries/face_gallery.pkl",
        min_face_px: int = 20,
    ) -> None:
        """
        Initialise the FaceRecogniser.

        Parameters
        ----------
        model_name : str
            InsightFace model group name (e.g., 'buffalo_l').
        similarity_threshold : float
            Minimum cosine similarity score to declare a match.
        gallery_path : str
            Path to save/load the serialized gallery database.
        min_face_px : int
            Minimum face box size in pixels (passed to MTCNN or InsightFace).
        """
        self.model_name = model_name
        self.similarity_threshold = similarity_threshold
        self.gallery_path = Path(gallery_path)
        self.min_face_px = min_face_px
        
        self._app = None
        self._app_failed: bool = False  # set True if model load fails; returns 'unknown' silently
        self.gallery: Dict[str, List[np.ndarray]] = {}

        # Proactively load the gallery if it exists on disk
        self.load_gallery()

    def _get_app(self) -> Optional[Any]:
        """Lazy-load the InsightFace FaceAnalysis application on first inference.
        
        Returns None if the model cannot be loaded (triggers 'unknown' fallback).
        """
        if self._app_failed:
            return None
        if self._app is None:
            try:
                from insightface.app import FaceAnalysis
                import shutil

                # Clean up any corrupted buffalo_l extraction directory before loading
                import os
                buffalo_dir = Path(os.path.expanduser("~")) / ".insightface" / "models" / self.model_name
                if buffalo_dir.exists():
                    # Check for presence of key model files; if missing, wipe and let InsightFace re-download
                    expected_files = ["w600k_r50.onnx", "det_10g.onnx"]
                    if not all((buffalo_dir / f).exists() for f in expected_files):
                        logger.warning(
                            "Incomplete InsightFace model directory detected at %s. "
                            "Removing for clean re-download.", buffalo_dir
                        )
                        shutil.rmtree(str(buffalo_dir), ignore_errors=True)

                app = FaceAnalysis(
                    name=self.model_name,
                    allowed_modules=["detection", "recognition"],
                )
                # prepare configures device (-1 is CPU, 0+ is CUDA)
                # det_size specifies the detection resolution input
                app.prepare(ctx_id=-1, det_size=(640, 640))
                self._app = app
                logger.info("InsightFace FaceAnalysis app loaded: %s", self.model_name)
            except Exception as e:
                logger.error(
                    "Failed to load InsightFace: %s. "
                    "Face recognition disabled — all faces will return 'unknown'.", e
                )
                self._app_failed = True
                return None
        return self._app

    def load_gallery(self) -> None:
        """Load the enrolled resident gallery from the pickle file."""
        if self.gallery_path.exists():
            try:
                with open(self.gallery_path, "rb") as f:
                    self.gallery = pickle.load(f)
                logger.info(
                    "Loaded face gallery from %s with %d identities.",
                    self.gallery_path,
                    len(self.gallery),
                )
            except Exception as e:
                logger.error(
                    "Error loading face gallery from %s: %s. Starting with empty gallery.",
                    self.gallery_path,
                    e,
                )
                self.gallery = {}
        else:
            self.gallery = {}
            logger.info(
                "No face gallery found at %s. Starting with empty gallery.",
                self.gallery_path,
            )

    def save_gallery(self) -> None:
        """Save the current resident gallery to the pickle file."""
        try:
            self.gallery_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.gallery_path, "wb") as f:
                pickle.dump(self.gallery, f)
            logger.info("Saved face gallery database to %s", self.gallery_path)
        except Exception as e:
            logger.error("Failed to save face gallery database: %s", e)
            raise

    def register_face(self, name: str, embedding: np.ndarray) -> None:
        """
        Enroll a new template embedding for an identity name.

        Parameters
        ----------
        name : str
            Name or label of the person (e.g., 'resident_1').
        embedding : np.ndarray
            512-dimensional L2-normalised face embedding.
        """
        if name not in self.gallery:
            self.gallery[name] = []
        
        # Ensure the embedding is L2-normalised before registration
        norm = np.linalg.norm(embedding)
        if norm > 0:
            normed_emb = embedding / norm
        else:
            normed_emb = embedding

        self.gallery[name].append(normed_emb)
        logger.info(
            "Registered face embedding for identity '%s'. Total templates: %d",
            name,
            len(self.gallery[name]),
        )

    def get_embedding(self, face_crop: np.ndarray) -> Optional[np.ndarray]:
        """
        Compute the 512-D L2-normalised embedding from a face crop.

        Parameters
        ----------
        face_crop : np.ndarray
            BGR face image crop.

        Returns
        -------
        embedding : np.ndarray or None
            512-dimensional float32 vector, or None if no face is detected
            or if extraction fails.
        """
        if face_crop is None or face_crop.size == 0:
            return None

        app = self._get_app()
        if app is None:
            return None  # model unavailable — graceful degradation

        try:
            # Get detections and embeddings from the face crop
            faces = app.get(face_crop)
        except Exception as e:
            logger.warning("Face analysis get() call failed: %s", e)
            return None

        if not faces:
            return None

        # Select the largest face in the crop (should ideally contain only one)
        largest_face = max(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
        )

        # Retrieve normed_embedding (InsightFace L2 normalises by default)
        if hasattr(largest_face, "normed_embedding") and largest_face.normed_embedding is not None:
            return largest_face.normed_embedding.astype(np.float32)
        elif hasattr(largest_face, "embedding") and largest_face.embedding is not None:
            emb = largest_face.embedding
            norm = np.linalg.norm(emb)
            if norm > 0:
                return (emb / norm).astype(np.float32)
            return emb.astype(np.float32)

        return None

    def recognise(self, face_crop: np.ndarray) -> Dict[str, Any]:
        """
        Match a query face crop against the enrolled resident gallery.

        Parameters
        ----------
        face_crop : np.ndarray
            BGR face image crop.

        Returns
        -------
        result : dict
            Dictionary containing:
              - "identity" (str): Name of matched person, or "unknown".
              - "similarity" (float): Highest similarity score.
              - "is_known" (bool): True if similarity >= threshold, else False.
              - "embedding" (np.ndarray or None): The extracted query embedding.
        """
        embedding = self.get_embedding(face_crop)
        if embedding is None:
            return {
                "identity": "unknown",
                "similarity": 0.0,
                "is_known": False,
                "embedding": None,
            }

        if not self.gallery:
            return {
                "identity": "unknown",
                "similarity": 0.0,
                "is_known": False,
                "embedding": embedding,
            }

        best_identity = "unknown"
        max_similarity = -1.0

        # Cosine similarity is computed as the dot product because all gallery and
        # query embeddings are pre-normalised to unit length
        for name, templates in self.gallery.items():
            for template in templates:
                similarity = float(np.dot(embedding, template))
                if similarity > max_similarity:
                    max_similarity = similarity
                    best_identity = name

        is_known = max_similarity >= self.similarity_threshold

        return {
            "identity": best_identity if is_known else "unknown",
            "similarity": max_similarity,
            "is_known": is_known,
            "embedding": embedding,
        }

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "FaceRecogniser":
        """
        Construct a FaceRecogniser from a DualGuard config dict.

        Parameters
        ----------
        config : dict
            Full parsed config.yaml dict. Reads 'face_recognition' section.

        Returns
        -------
        FaceRecogniser
        """
        fr_cfg = config.get("face_recognition", {})
        return cls(
            model_name=fr_cfg.get("model", "buffalo_l"),
            similarity_threshold=fr_cfg.get("similarity_threshold", 0.50),
            gallery_path=fr_cfg.get("gallery_path", "./data/galleries/face_gallery.pkl"),
            min_face_px=fr_cfg.get("min_face_px", 20),
        )
