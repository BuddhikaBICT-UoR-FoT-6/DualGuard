import pytest
from modules.czic import CrossZoneIdentityCorrelator

@pytest.fixture
def czic():
    config = {
        "czic": {
            "agreement_threshold": 0.80,
            "conflict_threshold": 0.40
        }
    }
    return CrossZoneIdentityCorrelator(config)

def test_zone1_weighting(czic):
    """Zone 1 should strongly favor face scores."""
    face_scores = {"ID_A": 0.9}
    gait_scores = {"ID_B": 0.8}
    
    # fqs and sss shouldn't matter as much in Zone 1
    top_id, top_score, fused, conflict = czic.fuse_scores(
        face_scores, gait_scores, zone=1, fqs=0.9, sss=0.9
    )
    
    assert top_id == "ID_A"
    assert fused["ID_A"] == 0.9 * 0.9 + 0.1 * 0.0  # 0.81
    assert fused["ID_B"] == 0.9 * 0.0 + 0.1 * 0.8  # 0.08
    assert conflict is True # Because both were > 0.40 but different

def test_zone3_weighting(czic):
    """Zone 3 should strongly favor gait scores."""
    face_scores = {"ID_A": 0.9}
    gait_scores = {"ID_B": 0.8}
    
    top_id, top_score, fused, conflict = czic.fuse_scores(
        face_scores, gait_scores, zone=3, fqs=0.2, sss=0.9
    )
    
    assert top_id == "ID_B"
    assert fused["ID_A"] == 0.1 * 0.9 + 0.9 * 0.0  # 0.09
    assert fused["ID_B"] == 0.1 * 0.0 + 0.9 * 0.8  # 0.72

def test_zone2_dynamic_weighting(czic):
    """Zone 2 should dynamically weight based on FQS and SSS."""
    face_scores = {"ID_A": 0.8}
    gait_scores = {"ID_B": 0.8}
    
    # High FQS, Low SSS -> favors face
    top_id, top_score, fused, _ = czic.fuse_scores(
        face_scores, gait_scores, zone=2, fqs=0.8, sss=0.2
    )
    assert top_id == "ID_A"
    
    # Low FQS, High SSS -> favors gait
    top_id, top_score, fused, _ = czic.fuse_scores(
        face_scores, gait_scores, zone=2, fqs=0.2, sss=0.8
    )
    assert top_id == "ID_B"
    
    # Equal FQS and SSS -> falls back to equal weighting (0.5, 0.5)
    # But because they are perfectly tied, python's max/sort will just pick one stably.
    _, _, fused_equal, _ = czic.fuse_scores(
        {"ID_A": 1.0}, {"ID_B": 1.0}, zone=2, fqs=0.5, sss=0.5
    )
    assert fused_equal["ID_A"] == 0.5
    assert fused_equal["ID_B"] == 0.5

def test_conflict_detection(czic):
    """Detect conflicts when both modalities are highly confident but disagree."""
    face_scores = {"ID_A": 0.9}
    gait_scores = {"ID_B": 0.85}
    
    _, _, _, conflict = czic.fuse_scores(face_scores, gait_scores, zone=2, fqs=0.5, sss=0.5)
    assert conflict is True
    
    # If one is low confidence, no conflict
    gait_scores_low = {"ID_B": 0.3}
    _, _, _, conflict_low = czic.fuse_scores(face_scores, gait_scores_low, zone=2, fqs=0.5, sss=0.5)
    assert conflict_low is False
