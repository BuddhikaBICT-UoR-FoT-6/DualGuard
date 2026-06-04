import pytest
from modules.open_set import OpenSetRecognizer, AlertManager

class MockAlertManager(AlertManager):
    def __init__(self):
        super().__init__({})
        self.alerts = []
        self.suppressions = []

    def trigger_alert(self, reason, details, high_priority=False):
        self.alerts.append({"reason": reason, "high_priority": high_priority})

    def suppress_alert(self, identity, confidence):
        self.suppressions.append(identity)


@pytest.fixture
def osr():
    config = {
        "open_set": {
            "face_alert_threshold": 0.50,
            "gait_alert_threshold": 0.60,
            "uncertain_band_width": 0.05,
            "always_alert_when_uncertain": True
        }
    }
    am = MockAlertManager()
    return OpenSetRecognizer(config, am), am


def test_conflict_triggers_high_priority_alarm(osr):
    recognizer, am = osr
    result = recognizer.evaluate_identity("ID_A", 0.90, is_conflict=True, zone=2)
    
    assert result == "IMPERSONATOR_RISK"
    assert len(am.alerts) == 1
    assert am.alerts[0]["high_priority"] is True
    assert len(am.suppressions) == 0


def test_stranger_alert(osr):
    recognizer, am = osr
    # Score below threshold (0.3 < 0.5)
    result = recognizer.evaluate_identity("ID_A", 0.30, is_conflict=False, zone=1)
    
    assert result == "STRANGER"
    assert len(am.alerts) == 1
    assert am.alerts[0]["high_priority"] is False


def test_resident_suppression(osr):
    recognizer, am = osr
    # Score above threshold (0.8 > 0.5)
    result = recognizer.evaluate_identity("ID_A", 0.80, is_conflict=False, zone=1)
    
    assert result == "RESIDENT"
    assert len(am.alerts) == 0
    assert len(am.suppressions) == 1
    assert am.suppressions[0] == "ID_A"


def test_uncertain_band(osr):
    recognizer, am = osr
    # Score in uncertain band (0.47 is between 0.45 and 0.50)
    result = recognizer.evaluate_identity("ID_A", 0.47, is_conflict=False, zone=1)
    
    assert result == "UNCERTAIN"
    assert len(am.alerts) == 1  # Because always_alert_uncertain is True
    assert "Uncertain" in am.alerts[0]["reason"]
