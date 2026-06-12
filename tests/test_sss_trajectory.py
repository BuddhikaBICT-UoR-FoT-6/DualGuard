import pytest
import numpy as np
from modules.sss_trajectory import SSSTrajectoryAnomalyDetector

@pytest.fixture
def base_config():
    return {
        "sss_trajectory": {
            "enabled": True,
            "sigmoid_k": 0.15,
            "sigmoid_midpoint_frame": 40,
            "sss_far": 0.20,
            "sss_near": 0.85,
            "anomaly_thresholds": {
                "stationary_min_frames": 30,
                "stationary_sss_variance": 0.05,
                "erratic_std_threshold": 0.15,
                "face_not_rising_fqs_max": 0.20,
                "face_not_rising_min_frames": 15,
                "sudden_drop_magnitude": 0.15,
                "sudden_drop_window": 5
            }
        }
    }

def test_anomaly1_stationary_detected(base_config):
    detector = SSSTrajectoryAnomalyDetector(base_config)
    track_id = "test_stat"
    
    result = None
    # Feed 35 frames of completely flat SSS
    for i in range(35):
        sss = 0.22 if i % 2 == 0 else 0.21
        res = detector.update(track_id, sss_value=sss, fqs_value=0.10, zone=3)
        if res:
            result = res
            
    assert result is not None
    assert result.anomaly_type == "ANOMALY_1"
    assert result.sbca_modifier == 0.8
    assert result.alert_override is False

def test_anomaly3_face_not_rising(base_config):
    detector = SSSTrajectoryAnomalyDetector(base_config)
    track_id = "test_face"
    
    result = None
    # Feed 20 frames where SSS > 0.45 but FQS < 0.20
    for i in range(20):
        res = detector.update(track_id, sss_value=0.55, fqs_value=0.10, zone=2)
        if res:
            result = res
            
    assert result is not None
    assert result.anomaly_type == "ANOMALY_3"
    assert result.severity == "HIGH"
    assert result.alert_override is True

def test_anomaly4_sudden_drop(base_config):
    detector = SSSTrajectoryAnomalyDetector(base_config)
    track_id = "test_drop"
    
    result = None
    # 10 rising frames (0.2 -> 0.6)
    sss = np.linspace(0.2, 0.6, 10)
    for s in sss:
        detector.update(track_id, sss_value=s, fqs_value=0.10, zone=3)
        
    # 5 dropping frames (0.6 -> 0.35)
    drop_sss = np.linspace(0.6, 0.35, 5)
    for s in drop_sss:
        res = detector.update(track_id, sss_value=s, fqs_value=0.10, zone=3)
        if res:
            result = res
            
    assert result is not None
    assert result.anomaly_type == "ANOMALY_4"

def test_no_anomaly_normal_approach(base_config):
    detector = SSSTrajectoryAnomalyDetector(base_config)
    track_id = "test_normal"
    
    result = None
    # Sigmoid approach 0.2 -> 0.8 smoothly
    for i in range(30):
        # A simple linear slope also passes as long as no sudden drops or flatlines > 30 frames
        sss = 0.2 + (i / 30.0) * 0.6
        fqs = 0.1 + (i / 30.0) * 0.6
        res = detector.update(track_id, sss_value=sss, fqs_value=fqs, zone=2)
        if res:
            result = res
            
    assert result is None

def test_dual_blob_detection(base_config):
    detector = SSSTrajectoryAnomalyDetector(base_config)
    track_id = "test_dual"
    
    # Create a dummy mask 128x88
    mask = np.zeros((128, 88), dtype=np.uint8)
    
    # Blob 1: area = 20x20 = 400 pixels (>150 threshold)
    mask[20:40, 20:40] = 255
    
    # Blob 2: area = 20x20 = 400 pixels (>150 threshold)
    mask[80:100, 60:80] = 255
    
    result = detector.update(track_id, sss_value=0.5, fqs_value=0.5, zone=2, silhouette_mask=mask)
    
    assert result is not None
    assert result.anomaly_type == "ANOMALY_5"
    assert result.alert_override is True
