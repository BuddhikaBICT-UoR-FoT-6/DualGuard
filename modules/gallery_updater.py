"""
Module 9: Gallery Updater

Manages the passive enrollment of biometric templates to counter temporal drift.
If the CZIC is highly confident about an identity, the Gallery Updater pushes
the latest face embeddings and/or gait sequences into the permanent galleries.
It employs a FIFO pruning strategy to prevent gallery bloat.
"""

import logging
from typing import Optional, List
import numpy as np

from modules.face_recogniser import FaceRecogniser
from modules.gait_recogniser import GaitRecogniser

logger = logging.getLogger(__name__)

class GalleryUpdater:
    def __init__(self, config: dict, face_rec: FaceRecogniser, gait_rec: GaitRecogniser):
        self.face_rec = face_rec
        self.gait_rec = gait_rec
        
        czic_config = config.get("czic", {})
        self.min_czic_fused_score = czic_config.get("gallery_update_min_czic", 0.85)
        self.min_modality_score = czic_config.get("gallery_update_min_confidence", 0.70)
        
        # Max templates before pruning
        self.max_templates_per_person = config.get("enrollment", {}).get("max_templates_per_person", 50)
        self.passive_enrollment_enabled = config.get("enrollment", {}).get("passive_enrollment_enabled", True)

    def update_if_confident(
        self,
        top_id: str,
        fused_score: float,
        face_score: float,
        gait_score: float,
        face_embedding: Optional[np.ndarray],
        gait_sequence: Optional[List[np.ndarray]]
    ) -> bool:
        """
        Evaluate if the current identification is confident enough to warrant
        a passive gallery update, and if so, perform the update and prune.
        
        Returns: True if an update occurred, False otherwise.
        """
        if not self.passive_enrollment_enabled:
            return False

        if top_id is None or fused_score < self.min_czic_fused_score:
            return False

        updated = False

        # Update Face Gallery
        if face_embedding is not None and face_score >= self.min_modality_score:
            self.face_rec.register_face(top_id, face_embedding)
            self._prune_face_gallery(top_id)
            self.face_rec.save_gallery()
            updated = True
            logger.info(f"Passively enrolled new Face for {top_id} (Score: {face_score:.2f})")

        # Update Gait Gallery
        if gait_sequence is not None and gait_score >= self.min_modality_score:
            try:
                self.gait_rec.enroll(top_id, [gait_sequence])
                self._prune_gait_gallery(top_id)
                # enroll() implicitly calls save_gallery inside GaitRecogniser, 
                # but we call it explicitly just in case.
                self.gait_rec._save_gallery()
                updated = True
                logger.info(f"Passively enrolled new Gait GEI for {top_id} (Score: {gait_score:.2f})")
            except ValueError as e:
                logger.warning(f"Failed to passively enroll gait for {top_id}: {e}")

        return updated

    def _prune_face_gallery(self, person_id: str):
        """Keep only the most recent N templates in the face gallery (FIFO)."""
        if person_id in self.face_rec.gallery:
            templates = self.face_rec.gallery[person_id]
            if len(templates) > self.max_templates_per_person:
                # Remove the oldest (first) elements
                self.face_rec.gallery[person_id] = templates[-self.max_templates_per_person:]
                logger.debug(f"Pruned Face gallery for {person_id} to {self.max_templates_per_person} templates.")

    def _prune_gait_gallery(self, person_id: str):
        """Keep only the most recent N GEIs in the raw_geis array and refit."""
        if person_id in self.gait_rec.gallery.raw_geis:
            raw_geis = self.gait_rec.gallery.raw_geis[person_id]
            if len(raw_geis) > self.max_templates_per_person:
                self.gait_rec.gallery.raw_geis[person_id] = raw_geis[-self.max_templates_per_person:]
                # Must refit PCA after pruning to reflect the changes
                self.gait_rec.gallery._refit_pca()
                logger.debug(f"Pruned Gait gallery for {person_id} to {self.max_templates_per_person} GEIs.")
