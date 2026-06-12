import pytest
import math
import copy
from modules.sbca import SequentialBiometricConfidenceAccumulator, SBCAResult

@pytest.fixture
def base_config():
    return {
        "sbca": {
            "target_fsr": 0.05,
            "target_far": 0.15,
            "min_frames": 10,
            "max_frames": 150,
            "evidence_weights": {
                "gait_similarity": 0.35,
                "face_similarity": 0.50,
                "sss_match": 0.10,
                "fqs_trend": 0.05
            },
            "likelihood_models": {
                "resident_gait_mean": 0.72,
                "resident_gait_std": 0.08,
                "unknown_gait_mean": 0.31,
                "unknown_gait_std": 0.12,
                "resident_face_mean": 0.81,
                "resident_face_std": 0.07,
                "unknown_face_mean": 0.28,
                "unknown_face_std": 0.11,
                "resident_sss_mean": 0.68,
                "resident_sss_std": 0.10,
                "unknown_sss_mean": 0.52,
                "unknown_sss_std": 0.14
            }
        }
    }

def test_suppress_threshold_crossed(base_config):
    sbca = SequentialBiometricConfidenceAccumulator(base_config)
    track_id = "test_suppress"
    
    result = None
    for i in range(15):
        evidence = {
            "gait_similarity": 0.82,  # Strong resident
            "face_similarity": 0.88,  # Strong resident
            "sss_value": 0.75,
            "fqs_value": 0.80,
            "zone": 1,
            "candidate_resident": "Buddhika"
        }
        res = sbca.update(track_id, evidence)
        if res:
            result = res
            break
            
    assert result is not None
    assert isinstance(result, SBCAResult)
    assert result.decision == "SUPPRESS"
    assert result.frames_to_decision <= 15
    assert result.alert_level == "STANDARD"

def test_alert_threshold_crossed(base_config):
    sbca = SequentialBiometricConfidenceAccumulator(base_config)
    track_id = "test_alert"
    
    result = None
    for i in range(15):
        evidence = {
            "gait_similarity": 0.21,  # Strong unknown
            "face_similarity": 0.19,  # Strong unknown
            "sss_value": 0.40,
            "fqs_value": 0.20,
            "zone": 2,
            "candidate_resident": "UNKNOWN"
        }
        res = sbca.update(track_id, evidence)
        if res:
            result = res
            break
            
    assert result is not None
    assert result.decision == "ALERT"
    assert result.frames_to_decision <= 15
    assert result.alert_level == "STANDARD"

def test_impersonation_evidence_reversal(base_config):
    # Widen thresholds so it doesn't suppress immediately on gait
    config = copy.deepcopy(base_config)
    config["sbca"]["target_fsr"] = 0.0001
    config["sbca"]["target_far"] = 0.0001
    
    sbca = SequentialBiometricConfidenceAccumulator(config)
    track_id = "test_impersonator"
    
    result = None
    
    # Phase 1: 10 frames of resident-matching gait (looks like resident at Zone 3)
    for i in range(10):
        evidence = {
            "gait_similarity": 0.55,  # Slightly favors resident
            "face_similarity": None,  # No face yet
            "sss_value": 0.60,
            "fqs_value": 0.10,
            "zone": 3,
            "candidate_resident": "Buddhika"
        }
        res = sbca.update(track_id, evidence)
        if res:
            result = res
            
    assert result is None, "Should not make decision on gait alone"
    
    # Verify we accumulated positive evidence
    assert sbca.tracks[track_id]["lambda_running"] > 0
    
    # Phase 2: contradictory face evidence (Impersonator gets close)
    for i in range(5):
        evidence = {
            "gait_similarity": 0.65,
            "face_similarity": 0.18,  # Sudden strong unknown face!
            "sss_value": 0.60,
            "fqs_value": 0.85,
            "zone": 1,
            "candidate_resident": "Buddhika"
        }
        res = sbca.update(track_id, evidence)
        if res:
            result = res
            break
            
    assert result is not None
    assert result.decision == "ALERT"
    assert result.alert_level == "HIGH_PRIORITY"
    assert result.evidence_reversal is True
    assert result.frames_to_decision <= 15

def test_minimum_frames_respected(base_config):
    sbca = SequentialBiometricConfidenceAccumulator(base_config)
    track_id = "test_min_frames"
    
    result = None
    # Feed 5 frames of overwhelmingly strong evidence
    for i in range(5):
        evidence = {
            "gait_similarity": 0.99,
            "face_similarity": 0.99,
            "sss_value": 0.99,
            "fqs_value": 0.99,
            "zone": 1,
            "candidate_resident": "Buddhika"
        }
        result = sbca.update(track_id, evidence)
        
    assert result is None, "Should not decide before min_frames (10)"

def test_max_frames_forces_decision(base_config):
    # Set min frames to 10, max to 20 for faster test
    config = copy.deepcopy(base_config)
    config["sbca"]["max_frames"] = 20
    # Set weights to 0 so lambda never grows, forcing timeout
    for key in config["sbca"]["evidence_weights"]:
        config["sbca"]["evidence_weights"][key] = 0.0
        
    sbca = SequentialBiometricConfidenceAccumulator(config)
    track_id = "test_max_frames"
    
    result = None
    for i in range(21):
        evidence = {
            "gait_similarity": 0.50,
            "face_similarity": 0.50,
            "sss_value": 0.60,
            "fqs_value": 0.50,
            "zone": 2,
            "candidate_resident": "Buddhika"
        }
        res = sbca.update(track_id, evidence)
        if res:
            result = res
            break
            
    assert result is not None
    assert result.frames_to_decision == 20
    assert result.alert_level == "LOW_CONFIDENCE"

def test_asymmetric_thresholds(base_config):
    sbca = SequentialBiometricConfidenceAccumulator(base_config)
    # A > |B| because FSR(0.05) < FAR(0.15)
    assert sbca.threshold_suppress > abs(sbca.threshold_alert)

def test_threshold_calculation(base_config):
    sbca = SequentialBiometricConfidenceAccumulator(base_config)
    
    # Expected A = ln(0.85/0.05) = ln(17) ≈ 2.833
    expected_suppress = math.log((1 - 0.15) / 0.05)
    # Expected B = ln(0.15/0.95) = ln(0.15789) ≈ -1.845
    expected_alert = math.log(0.15 / (1 - 0.05))
    
    assert abs(sbca.threshold_suppress - expected_suppress) < 0.001
    assert abs(sbca.threshold_alert - expected_alert) < 0.001

def test_fqs_trend_reward(base_config):
    sbca = SequentialBiometricConfidenceAccumulator(base_config)
    
    # 1. Rising trend
    sbca._init_track("rising")
    sbca.tracks["rising"]["fqs_history"].extend([0.1, 0.2, 0.3])
    # Provide resident mean for sss to avoid negative penalty
    evidence_rising = {"fqs_value": 0.4, "sss_value": 0.68}
    lambda_rising = sbca.compute_frame_likelihood(evidence_rising, sbca.tracks["rising"])
    
    # 2. Flat trend
    sbca._init_track("flat")
    sbca.tracks["flat"]["fqs_history"].extend([0.5, 0.5, 0.5])
    evidence_flat = {"fqs_value": 0.5, "sss_value": 0.68}
    lambda_flat = sbca.compute_frame_likelihood(evidence_flat, sbca.tracks["flat"])
    
    assert lambda_rising > lambda_flat
    assert lambda_rising > 0  # Should reward rising FQS
    # The trend is fqs_hist[-1] - fqs_hist[-3] = 0.3 - 0.1 = 0.2
    # FQS Reward = w_fqs * (trend * 2.0) = 0.05 * 0.2 * 2.0 = 0.02
    assert abs((lambda_rising - lambda_flat) - (0.2 * 2.0 * 0.05)) < 0.001

def test_reset_clears_state(base_config):
    sbca = SequentialBiometricConfidenceAccumulator(base_config)
    track_id = "test_reset"
    
    evidence = {
        "gait_similarity": 0.50,
        "face_similarity": 0.50,
        "sss_value": 0.60,
        "fqs_value": 0.50,
        "zone": 2
    }
    
    # Feed 5 frames
    for _ in range(5):
        sbca.update(track_id, evidence)
        
    assert track_id in sbca.tracks
    assert sbca.tracks[track_id]["frame_count"] == 5
    
    # Reset
    sbca.reset(track_id)
    
    assert track_id not in sbca.tracks
    assert len(sbca.get_trajectory(track_id)) == 0
