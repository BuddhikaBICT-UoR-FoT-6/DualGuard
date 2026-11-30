import copy
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from modules.data_loaders import EmpiricalScoreBank
from modules.sbca import SequentialBiometricConfidenceAccumulator
from modules.trajectory_stitcher import SyntheticTrajectoryStitcher
from evaluate import threshold_at_fsr, error_rates, t_interval


@pytest.fixture
def score_archive(tmp_path):
    path = tmp_path / "scores.npz"
    np.savez(
        path,
        resident_face=np.full(50, 0.9), unknown_face=np.full(50, 0.1),
        resident_face_dist2=np.full(50, 0.7), unknown_face_dist2=np.full(50, 0.2),
        resident_gait=np.full(50, 0.8), unknown_gait=np.full(50, 0.3),
    )
    return path


@pytest.fixture
def sbca_config():
    return {"sbca": {
        "target_fsr": 0.05, "target_far": 0.15, "min_frames": 10, "max_frames": 150,
        "evidence_weights": {"gait_similarity": 0.35, "face_similarity": 0.50,
                             "sss_match": 0.10, "fqs_trend": 0.05},
        "likelihood_models": {
            "resident_gait_mean": 0.72, "resident_gait_std": 0.08,
            "unknown_gait_mean": 0.31, "unknown_gait_std": 0.12,
            "resident_face_mean": 0.81, "resident_face_std": 0.07,
            "unknown_face_mean": 0.28, "unknown_face_std": 0.11,
            "resident_sss_mean": 0.68, "resident_sss_std": 0.10,
            "unknown_sss_mean": 0.52, "unknown_sss_std": 0.14,
        },
    }}


def test_score_bank_draws_genuine_and_impostor_pools(score_archive):
    bank = EmpiricalScoreBank(score_archive, rng=np.random.default_rng(0))
    assert bank.get_face_similarity("a", "a", "dist2") == pytest.approx(0.7)
    assert bank.get_face_similarity("a", "b", "dist2") == pytest.approx(0.2)
    # Missing zone pool falls back to the all-zone pool
    assert bank.get_face_similarity("a", "a", "dist3") == pytest.approx(0.9)
    assert bank.get_gait_similarity("a", "b") == pytest.approx(0.3)


def test_score_bank_missing_modality_raises(score_archive):
    bank = EmpiricalScoreBank(score_archive)
    with pytest.raises(KeyError):
        bank.sample("sss", True)


def test_stitcher_uses_bank_and_hides_face_when_evasive(score_archive):
    bank = EmpiricalScoreBank(score_archive, rng=np.random.default_rng(0))
    stitcher = SyntheticTrajectoryStitcher(bank, bank, score_bank=bank)
    frames = list(stitcher.generate_walkup("a", "a", "a", "b", is_evasive=True))
    assert all(abs(f["gait_similarity"] - 0.8) < 0.1 for f in frames)
    assert all(f.get("face_similarity") is None for f in frames)


def test_threshold_and_error_rates():
    impostor = np.linspace(0.0, 1.0, 101)
    thr = threshold_at_fsr(impostor, 0.05)
    _, fsr = error_rates([1.0], impostor, thr)
    assert fsr <= 0.06
    far, _ = error_rates([0.1, 0.99], impostor, thr)
    assert far == pytest.approx(0.5)


def test_t_interval_is_clipped_to_unit_range():
    lo, hi = t_interval([0.0, 0.0, 0.3])
    assert lo == 0.0 and hi <= 1.0
    assert t_interval([0.5]) is None


def _gait_only_frame():
    return {"gait_similarity": 0.80, "sss_value": 0.68, "fqs_value": 0.1, "zone": 3}


def test_gait_alone_suppresses_without_gating(sbca_config):
    sbca = SequentialBiometricConfidenceAccumulator(sbca_config)
    results = [sbca.update("t", _gait_only_frame()) for _ in range(40)]
    assert any(r and r.decision == "SUPPRESS" for r in results)


def test_zone_gating_blocks_gait_only_suppression(sbca_config):
    cfg = copy.deepcopy(sbca_config)
    cfg["sbca"]["require_face_for_suppress"] = True
    sbca = SequentialBiometricConfidenceAccumulator(cfg)
    results = [sbca.update("t", _gait_only_frame()) for _ in range(40)]
    assert not any(r and r.decision == "SUPPRESS" for r in results)

    # One face observation unlocks suppression
    frame = dict(_gait_only_frame(), face_similarity=0.85, zone=1)
    result = sbca.update("t", frame)
    assert result is not None and result.decision == "SUPPRESS"
