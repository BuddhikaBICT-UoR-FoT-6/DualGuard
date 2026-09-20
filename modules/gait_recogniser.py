"""
DualGuard — Module 6: Gait Recogniser
======================================
Research Context
----------------
When a subject is at a far range (Zone 3, >10 m), the face crop contains too few pixels
for reliable face recognition even after super-resolution enhancement.  DualGuard falls
back to **gait recognition** — a biometric modality that is effective at range and requires
no subject cooperation.

Gait Energy Image (GEI)
-----------------------
The GEI (Han & Bhanu, 2006) is a space-time compact representation of a walking cycle.
Given a sequence of silhouette binary masks aligned to the subject's bounding box, each
silhouette is normalised and resized to a canonical shape [H, W] = [128, 88], then
element-wise averaged over the sequence:

    GEI(x, y) = (1 / T) * sum_{t=1}^{T} S_t(x, y)

where S_t is the normalised silhouette at frame t and T is the sequence length.

The resulting GEI encodes the *mean silhouette* across the walk cycle, which captures
posture, body proportions, and dynamic swing patterns of the limbs.

Dimensionality Reduction via PCA
---------------------------------
Raw GEIs are high-dimensional (128×88 = 11,264 floats per sample).  We apply
Principal Component Analysis (PCA) with `pca_components = 128` to project into a
compact latent space, reducing noise and enabling efficient similarity matching.

The PCA model is fitted on all enrolled gallery GEI vectors and pickled alongside
the gallery for persistence across sessions.

Gallery Matching
----------------
Identity matching is performed via **cosine similarity** between the query's PCA
projection and all enrolled gallery PCA vectors.  The best-match score is compared
to `similarity_threshold`.  If the score is below the threshold, no identity is
returned and the system raises an alert (open-set rejection).

References
----------
- Han, J., & Bhanu, B. (2006). Individual recognition using gait energy image.
  IEEE Transactions on Pattern Analysis and Machine Intelligence, 28(2), 316–322.
- Bashir, K., Xiang, T., & Gong, S. (2010). Gait recognition without subject
  cooperation. Pattern Recognition Letters, 31(13), 2052–2060.
"""

from __future__ import annotations

import logging
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# GEI Generation Utilities
# ---------------------------------------------------------------------------

def _resize_silhouette(silhouette: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    """
    Resize a single silhouette mask to the canonical [H, W] shape.

    The silhouette is expected to be a binary or greyscale uint8 image cropped to
    the subject's bounding box.

    Parameters
    ----------
    silhouette : np.ndarray
        2-D uint8 silhouette mask (H', W') with non-zero pixels indicating foreground.
    target_hw : tuple[int, int]
        Target (height, width) for the canonical GEI dimension.

    Returns
    -------
    resized : np.ndarray
        float32 silhouette normalised to [0, 1] at the target resolution.
    """
    h, w = target_hw
    resized = cv2.resize(silhouette.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    # Normalise to [0, 1]
    max_val = resized.max()
    if max_val > 0:
        resized = resized / max_val
    return resized


def generate_gei(
    silhouettes: List[np.ndarray],
    target_hw: Tuple[int, int] = (128, 88),
) -> np.ndarray:
    """
    Generate a Gait Energy Image (GEI) from a sequence of silhouette frames.

    The GEI is the element-wise mean of all normalised silhouettes across the
    temporal sequence, producing a compact space-time representation.

    Parameters
    ----------
    silhouettes : list of np.ndarray
        Sequence of binary/greyscale uint8 silhouette crops (variable size).
        Must contain at least 1 frame.
    target_hw : tuple[int, int]
        Canonical (height, width) for all silhouettes before averaging.
        Default (128, 88) follows the standard GEI literature.

    Returns
    -------
    gei : np.ndarray
        2-D float32 array of shape (H, W) representing the Gait Energy Image,
        with pixel values in [0, 1].

    Raises
    ------
    ValueError
        If silhouettes is empty.
    """
    if not silhouettes:
        raise ValueError("silhouettes list cannot be empty.")

    # Convert each silhouette to the canonical shape and stack
    resized = np.stack(
        [_resize_silhouette(s, target_hw) for s in silhouettes],
        axis=0,
    )  # shape: (T, H, W)

    gei = resized.mean(axis=0)  # shape: (H, W)
    return gei.astype(np.float32)


# ---------------------------------------------------------------------------
# Gallery Data Structures
# ---------------------------------------------------------------------------

class GaitGallery:
    """
    In-memory gait gallery: stores per-person PCA-projected GEI vectors and
    optionally a fitted sklearn PCA model.

    The gallery is serialised/deserialised as a single pickle file.

    Attributes
    ----------
    entries : dict[str, np.ndarray]
        Mapping from person_id (str) to their mean PCA feature vector.
    pca : sklearn.decomposition.PCA or None
        Fitted PCA model for projecting new queries. None if gallery is empty.
    n_components : int
        Target PCA dimensionality.
    raw_geis : dict[str, list[np.ndarray]]
        Per-person raw flattened GEI vectors retained for PCA re-fitting when
        new residents are enrolled.
    """

    def __init__(self, n_components: int = 128) -> None:
        self.n_components: int = n_components
        self.entries: Dict[str, np.ndarray] = {}   # person_id -> PCA feature
        self.raw_geis: Dict[str, List[np.ndarray]] = {}  # person_id -> list[flat GEI]
        self.pca: Optional[PCA] = None

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Path) -> None:
        """Serialise the gallery to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Gait gallery saved to %s (%d resident(s))", path, len(self.entries))

    @classmethod
    def load(cls, path: Path) -> "GaitGallery":
        """Deserialise the gallery from disk."""
        with open(path, "rb") as f:
            gallery = pickle.load(f)
        logger.info("Gait gallery loaded from %s (%d resident(s))", path, len(gallery.entries))
        return gallery

    # ------------------------------------------------------------------
    # PCA Management
    # ------------------------------------------------------------------

    def _collect_all_raw(self) -> np.ndarray:
        """Stack all stored raw GEI vectors into a design matrix (N, D)."""
        vectors = []
        for geis in self.raw_geis.values():
            vectors.extend(geis)
        return np.array(vectors)  # (N, D)

    def _refit_pca(self) -> None:
        """Refit PCA on all enrolled raw GEI vectors and re-project entries."""
        X = self._collect_all_raw()
        n_samples = X.shape[0]
        n_components = min(self.n_components, n_samples, X.shape[1])
        self.pca = PCA(n_components=n_components, whiten=False)
        self.pca.fit(X)

        # Re-project all enrolled entries
        self.entries.clear()
        for person_id, geis in self.raw_geis.items():
            if person_id == "__background__":
                continue
            projected = self.pca.transform(np.array(geis))  # (k, n_components)
            mean_proj = projected.mean(axis=0)
            self.entries[person_id] = normalize(mean_proj.reshape(1, -1))[0]

        logger.debug(
            "PCA refitted on %d samples -> %d components", n_samples, n_components
        )

    # ------------------------------------------------------------------
    # Enrollment
    # ------------------------------------------------------------------

    def enroll(self, person_id: str, geis: List[np.ndarray], is_background: bool = False) -> None:
        """
        Enrol a person into the gait gallery.

        Flattens and stores the GEI vectors, refits PCA across all enrolled
        residents (and background sets), and re-projects all valid entries.

        Parameters
        ----------
        person_id : str
            Unique identifier for this resident.
        geis : list of np.ndarray
            One or more GEI images (H, W) for this person.
        is_background : bool
            If true, the GEIs are stored for PCA fitting but not used for matching.
        """
        if not geis:
            raise ValueError(f"Cannot enroll '{person_id}': no GEI samples provided.")
        
        if is_background:
            person_id = "__background__"

        flat_geis = [g.flatten() for g in geis]

        if person_id in self.raw_geis:
            self.raw_geis[person_id].extend(flat_geis)
            logger.debug("Updated enrollment for '%s' (+%d GEIs)", person_id, len(flat_geis))
        else:
            self.raw_geis[person_id] = flat_geis
            logger.info("Enrolled new resident '%s' with %d GEI(s)", person_id, len(flat_geis))

        self._refit_pca()

    # ------------------------------------------------------------------
    # Matching
    # ------------------------------------------------------------------

    def match(
        self,
        query_gei: np.ndarray,
        threshold: float = 0.60,
    ) -> Tuple[Optional[str], float]:
        """
        Match a query GEI against the gallery.

        The query GEI is projected into PCA space, L2-normalised, and compared
        against all enrolled feature vectors using cosine similarity.

        Parameters
        ----------
        query_gei : np.ndarray
            2-D float32 GEI of shape (H, W) to query.
        threshold : float
            Minimum cosine similarity to accept a match.

        Returns
        -------
        person_id : str or None
            Best-match resident ID, or None if no match exceeds the threshold.
        score : float
            Cosine similarity of the best match (0 if gallery is empty).
        """
        if not self.entries or self.pca is None:
            logger.warning("Gait gallery is empty — cannot match query.")
            return None, 0.0

        # Project query into PCA space and L2-normalise
        flat = query_gei.flatten().reshape(1, -1)
        query_proj = self.pca.transform(flat)
        query_norm = normalize(query_proj)[0]  # shape (n_components,)

        # Score all gallery entries via cosine similarity (dot product of unit vectors)
        best_id: Optional[str] = None
        best_score: float = -1.0

        for person_id, gallery_vec in self.entries.items():
            score = float(np.dot(query_norm, gallery_vec))
            if score > best_score:
                best_score = score
                best_id = person_id

        if best_score >= threshold:
            logger.info(
                "Gait match: '%s' | cosine_similarity=%.4f (threshold=%.2f)",
                best_id,
                best_score,
                threshold,
            )
            return best_id, best_score
        else:
            logger.info(
                "Gait match: UNKNOWN | best_score=%.4f < threshold=%.2f",
                best_score,
                threshold,
            )
            return None, best_score


# ---------------------------------------------------------------------------
# GaitRecogniser — Top-Level Module Class
# ---------------------------------------------------------------------------

class GaitRecogniser:
    """
    Zone 3 gait recognition module for the DualGuard system.

    Orchestrates Gait Energy Image generation, PCA-based dimensionality
    reduction, gallery management (enrollment/persistence), and identity
    matching for subjects at far-range distances (>10 m).

    Attributes
    ----------
    gei_size : tuple[int, int]
        Canonical (height, width) for GEI frames.
    min_sequence_frames : int
        Minimum silhouette frames required to compute a valid GEI.
    target_sequence_frames : int
        Target number of frames per gait cycle (excess frames are accepted and averaged).
    similarity_threshold : float
        Cosine similarity threshold for accepting a gallery match.
    gallery_path : Path
        Path to the serialised gallery pickle file.
    gallery : GaitGallery
        The in-memory gallery.

    Usage
    -----
    >>> gr = GaitRecogniser.from_config(config)
    >>> gei = gr.generate_gei(silhouette_sequence)
    >>> identity, score = gr.match(gei)
    """

    def __init__(
        self,
        gei_size: Tuple[int, int] = (128, 88),
        pca_components: int = 128,
        similarity_threshold: float = 0.60,
        gallery_path: str = "./data/galleries/gait_gallery.pkl",
        min_sequence_frames: int = 15,
        target_sequence_frames: int = 30,
    ) -> None:
        """
        Initialise the GaitRecogniser.

        Parameters
        ----------
        gei_size : tuple[int, int]
            Canonical (height, width) of each GEI frame.
        pca_components : int
            Number of PCA components for the feature projection.
        similarity_threshold : float
            Minimum cosine similarity score to accept a gait identity match.
        gallery_path : str
            File path to load/save the gait gallery pickle.
        min_sequence_frames : int
            Minimum number of silhouette frames required to generate a GEI.
        target_sequence_frames : int
            Preferred number of frames per sequence. Sequences are trimmed or
            padded (by repeating last frame) to this length during enrollment.
        """
        self.gei_size: Tuple[int, int] = tuple(gei_size)  # type: ignore[assignment]
        self.pca_components: int = pca_components
        self.similarity_threshold: float = similarity_threshold
        self.gallery_path: Path = Path(gallery_path)
        self.min_sequence_frames: int = min_sequence_frames
        self.target_sequence_frames: int = target_sequence_frames

        # Load existing gallery or create a new one
        if self.gallery_path.exists():
            try:
                self.gallery = GaitGallery.load(self.gallery_path)
            except Exception as e:
                logger.warning("Failed to load gait gallery from %s: %s. Starting fresh.", self.gallery_path, e)
                self.gallery = GaitGallery(n_components=pca_components)
        else:
            self.gallery = GaitGallery(n_components=pca_components)

        logger.info(
            "GaitRecogniser initialised | gei_size=%s | pca_components=%d | "
            "similarity_threshold=%.2f | min_seq=%d | gallery_residents=%d",
            self.gei_size,
            self.pca_components,
            self.similarity_threshold,
            self.min_sequence_frames,
            len(self.gallery.entries),
        )

    # ------------------------------------------------------------------
    # GEI Generation (public interface)
    # ------------------------------------------------------------------

    def generate_gei(self, silhouettes: List[np.ndarray]) -> np.ndarray:
        """
        Generate a Gait Energy Image from a sequence of silhouette crops.

        Parameters
        ----------
        silhouettes : list of np.ndarray
            Sequence of binary/greyscale uint8 silhouette crops.  Should contain
            at least `min_sequence_frames` frames for a meaningful GEI.

        Returns
        -------
        gei : np.ndarray
            2-D float32 GEI of shape (H, W).

        Raises
        ------
        ValueError
            If fewer frames than `min_sequence_frames` are provided.
        """
        if len(silhouettes) < self.min_sequence_frames:
            raise ValueError(
                f"Insufficient frames for GEI: got {len(silhouettes)}, "
                f"need >= {self.min_sequence_frames}."
            )

        # Use at most target_sequence_frames frames (last N frames of walk cycle)
        if len(silhouettes) > self.target_sequence_frames:
            silhouettes = silhouettes[-self.target_sequence_frames:]

        return generate_gei(silhouettes, target_hw=self.gei_size)

    # ------------------------------------------------------------------
    # Enrollment
    # ------------------------------------------------------------------

    def enroll(self, person_id: str, silhouette_sequences: List[List[np.ndarray]], is_background: bool = False) -> None:
        """
        Enrol a resident from one or more silhouette sequences.

        Each sequence is converted to a GEI independently.  All GEIs are
        forwarded to the gallery for PCA fitting and storage.

        Parameters
        ----------
        person_id : str
            Unique identifier for this resident (e.g., "resident_001").
        silhouette_sequences : list of list of np.ndarray
            One or more silhouette sequences, each meeting min_sequence_frames.
        is_background : bool
            If True, data is used to fit PCA but not added to the match gallery.

        Raises
        ------
        ValueError
            If no sequences or all sequences are too short.
        """
        if not silhouette_sequences:
            raise ValueError(f"No sequences provided for enrollment of '{person_id}'.")

        geis = []
        for i, seq in enumerate(silhouette_sequences):
            if len(seq) < self.min_sequence_frames:
                logger.warning(
                    "Skipping enrollment sequence %d for '%s': only %d frames (need %d).",
                    i, person_id, len(seq), self.min_sequence_frames,
                )
                continue
            gei = self.generate_gei(seq)
            geis.append(gei)

        if not geis:
            raise ValueError(
                f"All sequences for '{person_id}' were too short to generate a GEI."
            )

        self.gallery.enroll(person_id, geis, is_background=is_background)
        self._save_gallery()

    # ------------------------------------------------------------------
    # Matching
    # ------------------------------------------------------------------

    def match(self, silhouettes: List[np.ndarray]) -> Tuple[Optional[str], float]:
        """
        Match a silhouette sequence against the enrolled gait gallery.

        Computes the GEI for the query sequence and runs cosine-similarity
        matching against all enrolled gallery entries via PCA projection.

        Parameters
        ----------
        silhouettes : list of np.ndarray
            Query silhouette sequence.

        Returns
        -------
        person_id : str or None
            Best-match resident ID, or None if rejected as unknown.
        score : float
            Cosine similarity of the best match (0 if gallery empty or rejected).

        Raises
        ------
        ValueError
            If the query sequence has insufficient frames.
        """
        query_gei = self.generate_gei(silhouettes)
        return self.gallery.match(query_gei, threshold=self.similarity_threshold)

    def match_gei(self, gei: np.ndarray) -> Tuple[Optional[str], float]:
        """
        Match a pre-computed GEI against the gallery.

        Convenience method when the GEI has already been generated externally.

        Parameters
        ----------
        gei : np.ndarray
            Pre-computed 2-D float32 GEI of shape (H, W).

        Returns
        -------
        person_id : str or None
            Best-match resident ID, or None if score < threshold.
        score : float
            Cosine similarity score.
        """
        return self.gallery.match(gei, threshold=self.similarity_threshold)

    # ------------------------------------------------------------------
    # Gallery Persistence
    # ------------------------------------------------------------------

    def _save_gallery(self) -> None:
        """Persist the gallery to disk at gallery_path."""
        try:
            self.gallery.save(self.gallery_path)
        except Exception as e:
            logger.error("Failed to save gait gallery: %s", e)

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "GaitRecogniser":
        """
        Construct a GaitRecogniser from the DualGuard config dict.

        Parameters
        ----------
        config : dict
            Full parsed config.yaml dictionary.  Reads the 'gait_recognition'
            section.

        Returns
        -------
        GaitRecogniser
        """
        gr_cfg = config.get("gait_recognition", {})
        gei_size_raw = gr_cfg.get("gei_size", [128, 88])
        return cls(
            gei_size=tuple(gei_size_raw),  # type: ignore[arg-type]
            pca_components=gr_cfg.get("pca_components", 128),
            similarity_threshold=gr_cfg.get("similarity_threshold", 0.60),
            gallery_path=gr_cfg.get("gallery_path", "./data/galleries/gait_gallery.pkl"),
            min_sequence_frames=gr_cfg.get("min_sequence_frames", 15),
            target_sequence_frames=gr_cfg.get("target_sequence_frames", 30),
        )
