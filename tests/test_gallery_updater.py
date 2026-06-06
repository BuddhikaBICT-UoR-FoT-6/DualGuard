import pytest
import numpy as np
from unittest.mock import MagicMock

from modules.gallery_updater import GalleryUpdater
from modules.face_recogniser import FaceRecogniser
from modules.gait_recogniser import GaitRecogniser

@pytest.fixture
def face_rec():
    fr = MagicMock(spec=FaceRecogniser)
    fr.gallery = {"ID_A": [np.zeros(512) for _ in range(50)]}
    return fr

@pytest.fixture
def gait_rec():
    gr = MagicMock(spec=GaitRecogniser)
    gr.gallery = MagicMock()
    gr.gallery.raw_geis = {"ID_A": [np.zeros(128*88) for _ in range(50)]}
    return gr

@pytest.fixture
def updater(face_rec, gait_rec):
    config = {
        "czic": {
            "gallery_update_min_czic": 0.85,
            "gallery_update_min_confidence": 0.70
        },
        "enrollment": {
            "max_templates_per_person": 5,
            "passive_enrollment_enabled": True
        }
    }
    return GalleryUpdater(config, face_rec, gait_rec)


def test_update_rejected_if_fused_score_low(updater, face_rec, gait_rec):
    # Fused score 0.80 < 0.85
    updated = updater.update_if_confident(
        "ID_A", 0.80, 0.90, 0.90, np.zeros(512), [np.zeros((128,88))]
    )
    assert not updated
    face_rec.register_face.assert_not_called()


def test_update_face_only(updater, face_rec, gait_rec):
    # Fused 0.90 (high), face 0.80 (high), gait 0.50 (low)
    updated = updater.update_if_confident(
        "ID_A", 0.90, 0.80, 0.50, np.zeros(512), [np.zeros((128,88))]
    )
    assert updated
    face_rec.register_face.assert_called_once()
    gait_rec.enroll.assert_not_called()


def test_update_gait_only(updater, face_rec, gait_rec):
    # Fused 0.90 (high), face 0.50 (low), gait 0.80 (high)
    updated = updater.update_if_confident(
        "ID_A", 0.90, 0.50, 0.80, np.zeros(512), [np.zeros((128,88))]
    )
    assert updated
    face_rec.register_face.assert_not_called()
    gait_rec.enroll.assert_called_once()


def test_pruning_limits_gallery_size(updater, face_rec, gait_rec):
    # ID_A currently has 50 templates in both galleries
    # The config says max_templates_per_person is 5
    # Let's trigger a face update and verify it gets pruned down to 5
    
    # First, mock register_face to just append to the dict
    def mock_register(person_id, emb):
        face_rec.gallery[person_id].append(emb)
    
    face_rec.register_face.side_effect = mock_register
    
    updater.update_if_confident(
        "ID_A", 0.90, 0.90, 0.0, np.zeros(512), None
    )
    
    # It had 50, we added 1 (51), then pruned to 5
    assert len(face_rec.gallery["ID_A"]) == 5
