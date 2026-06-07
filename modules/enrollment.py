"""
Module 10: Enrollment Manager

Handles the deliberate onboarding of new residents. 
Applies strict quality controls to ensure that only high-quality
Face embeddings and complete Gait sequences are added to the gallery.
"""

import logging
from typing import List
import numpy as np

from modules.face_recogniser import FaceRecogniser
from modules.gait_recogniser import GaitRecogniser
from modules.zone_classifier import ZoneClassifier

logger = logging.getLogger(__name__)


class LowQualityEnrollmentError(Exception):
    pass


class EnrollmentManager:
    def __init__(
        self,
        config: dict,
        face_rec: FaceRecogniser,
        gait_rec: GaitRecogniser,
        zone_classifier: ZoneClassifier
    ):
        self.face_rec = face_rec
        self.gait_rec = gait_rec
        self.zone_classifier = zone_classifier
        
        en_cfg = config.get("enrollment", {})
        self.min_face_images = en_cfg.get("min_face_images", 1) # relaxed for demo
        self.min_gait_seqs = en_cfg.get("min_gait_sequences", 1)
        self.min_fqs = en_cfg.get("enrollment_min_fqs", 0.70)
        self.min_sss = en_cfg.get("enrollment_min_sss", 0.60)
        self.min_frames_gait = config.get("gait_recognition", {}).get("min_sequence_frames", 15)

    def enroll_resident(
        self,
        person_id: str,
        face_crops: List[np.ndarray],
        silhouette_sequences: List[List[np.ndarray]]
    ):
        """
        Manually enroll a new resident, applying quality gates.
        
        Raises LowQualityEnrollmentError if the data is insufficient.
        """
        logger.info(f"Starting enrollment for {person_id}")
        
        # 1. Evaluate Face Quality
        valid_face_embeddings = []
        for face_crop in face_crops:
            fqs, _ = self.zone_classifier.compute_fqs(face_crop)
            if fqs >= self.min_fqs:
                emb = self.face_rec.get_embedding(face_crop)
                if emb is not None:
                    valid_face_embeddings.append(emb)
                    
        if len(valid_face_embeddings) < self.min_face_images:
            raise LowQualityEnrollmentError(
                f"Failed face enrollment for {person_id}. Need {self.min_face_images} high-quality faces, got {len(valid_face_embeddings)}."
            )
            
        # 2. Evaluate Gait Quality
        valid_gait_seqs = []
        for seq in silhouette_sequences:
            if len(seq) < self.min_frames_gait:
                continue
            
            # Check SSS on the middle frame as a proxy for the whole sequence quality
            mid_frame = seq[len(seq)//2]
            sss = self.zone_classifier.compute_sss(mid_frame)
            if sss >= self.min_sss:
                valid_gait_seqs.append(seq)
                
        if len(valid_gait_seqs) < self.min_gait_seqs:
            raise LowQualityEnrollmentError(
                f"Failed gait enrollment for {person_id}. Need {self.min_gait_seqs} valid sequences, got {len(valid_gait_seqs)}. (Check SSS quality)."
            )

        # 3. Commit to Galleries
        logger.info(f"Quality checks passed. Committing {len(valid_face_embeddings)} faces and {len(valid_gait_seqs)} gait sequences for {person_id}.")
        
        for emb in valid_face_embeddings:
            self.face_rec.register_face(person_id, emb)
        self.face_rec.save_gallery()
        
        self.gait_rec.enroll(person_id, valid_gait_seqs)
        # gait_rec.enroll auto-saves internally.
        
        logger.info(f"Successfully enrolled {person_id}.")
        return True
