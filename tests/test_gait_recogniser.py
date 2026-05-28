"""
Tests for Module 6: GaitRecogniser
===================================
Covers GEI generation, PCA feature projection, gallery enrollment,
identity matching, open-set rejection, and config-based construction.

All tests use synthetically generated silhouette sequences (random uint8
arrays) so no dataset download is required.
"""

from __future__ import annotations

import numpy as np
import pytest

from modules.gait_recogniser import GaitRecogniser, GaitGallery, generate_gei


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_silhouettes(
    n: int,
    h: int = 60,
    w: int = 40,
    seed: int = 0,
) -> list:
    """Create a list of `n` random uint8 binary-ish silhouette arrays."""
    rng = np.random.default_rng(seed)
    return [
        (rng.integers(0, 2, size=(h, w), dtype=np.uint8) * 255)
        for _ in range(n)
    ]


def _make_gait_recogniser(tmp_path, **kwargs) -> GaitRecogniser:
    """Factory: GaitRecogniser with a temp gallery path and small seq requirements."""
    gallery_path = str(tmp_path / "gait_gallery.pkl")
    defaults = dict(
        gei_size=(32, 24),          # small for fast tests
        pca_components=8,
        similarity_threshold=0.60,
        gallery_path=gallery_path,
        min_sequence_frames=5,
        target_sequence_frames=10,
    )
    defaults.update(kwargs)
    return GaitRecogniser(**defaults)


# ---------------------------------------------------------------------------
# generate_gei() unit tests
# ---------------------------------------------------------------------------

class TestGenerateGEI:
    """Unit tests for the standalone generate_gei() function."""

    def test_output_shape(self):
        """GEI must have the exact target shape."""
        silhouettes = _make_silhouettes(10)
        gei = generate_gei(silhouettes, target_hw=(128, 88))
        assert gei.shape == (128, 88), f"Expected (128, 88), got {gei.shape}"

    def test_output_dtype_float32(self):
        """GEI must be float32."""
        silhouettes = _make_silhouettes(10)
        gei = generate_gei(silhouettes, target_hw=(64, 44))
        assert gei.dtype == np.float32

    def test_values_in_range(self):
        """GEI pixel values must be in [0, 1]."""
        silhouettes = _make_silhouettes(15)
        gei = generate_gei(silhouettes, target_hw=(32, 24))
        assert gei.min() >= 0.0, "GEI has negative values"
        assert gei.max() <= 1.0, "GEI has values above 1.0"

    def test_single_frame(self):
        """generate_gei() must work with a single silhouette (no averaging)."""
        silhouettes = _make_silhouettes(1)
        gei = generate_gei(silhouettes, target_hw=(32, 24))
        assert gei.shape == (32, 24)

    def test_empty_raises(self):
        """generate_gei() must raise ValueError if given an empty list."""
        with pytest.raises(ValueError, match="empty"):
            generate_gei([], target_hw=(32, 24))

    def test_custom_size(self):
        """GEI output honours custom target_hw."""
        silhouettes = _make_silhouettes(8)
        gei = generate_gei(silhouettes, target_hw=(64, 48))
        assert gei.shape == (64, 48)

    def test_consistency(self):
        """Identical inputs must produce identical GEIs."""
        silhouettes = _make_silhouettes(10, seed=42)
        gei_a = generate_gei(silhouettes, target_hw=(32, 24))
        gei_b = generate_gei(silhouettes, target_hw=(32, 24))
        np.testing.assert_array_equal(gei_a, gei_b)


# ---------------------------------------------------------------------------
# GaitRecogniser.generate_gei() tests
# ---------------------------------------------------------------------------

class TestGaitRecogniserGenerateGEI:
    """Tests for GaitRecogniser.generate_gei() with sequence length gating."""

    def test_generate_gei_correct_shape(self, tmp_path):
        """GEI shape must match configured gei_size."""
        gr = _make_gait_recogniser(tmp_path)
        silhouettes = _make_silhouettes(10, h=60, w=40)
        gei = gr.generate_gei(silhouettes)
        assert gei.shape == (32, 24)

    def test_generate_gei_too_few_frames_raises(self, tmp_path):
        """Should raise ValueError when fewer than min_sequence_frames are given."""
        gr = _make_gait_recogniser(tmp_path, min_sequence_frames=5)
        silhouettes = _make_silhouettes(3)  # 3 < 5
        with pytest.raises(ValueError, match="Insufficient frames"):
            gr.generate_gei(silhouettes)

    def test_generate_gei_exactly_min_frames(self, tmp_path):
        """Exactly min_sequence_frames should succeed."""
        gr = _make_gait_recogniser(tmp_path, min_sequence_frames=5)
        silhouettes = _make_silhouettes(5)
        gei = gr.generate_gei(silhouettes)
        assert gei.shape == gr.gei_size

    def test_generate_gei_trims_long_sequence(self, tmp_path):
        """Sequences longer than target_sequence_frames are trimmed."""
        gr = _make_gait_recogniser(tmp_path, target_sequence_frames=10)
        silhouettes = _make_silhouettes(25)
        gei = gr.generate_gei(silhouettes)
        # Should succeed and produce the right shape
        assert gei.shape == gr.gei_size


# ---------------------------------------------------------------------------
# Enrollment & Matching
# ---------------------------------------------------------------------------

class TestEnrollAndMatch:
    """End-to-end enrollment and matching tests."""

    def test_enroll_single_person(self, tmp_path):
        """Enrolling a single resident populates the gallery."""
        gr = _make_gait_recogniser(tmp_path)
        seq = _make_silhouettes(10, seed=1)
        gr.enroll("alice", [seq])
        assert "alice" in gr.gallery.entries

    def test_enroll_and_match_known_resident(self, tmp_path):
        """A query very similar to the enrolled GEI should match."""
        gr = _make_gait_recogniser(tmp_path, similarity_threshold=0.0)
        seq = _make_silhouettes(10, seed=7)
        gr.enroll("bob", [seq])

        # Query with the same sequence -> should match at any non-zero threshold
        identity, score = gr.match(seq)
        assert identity == "bob", f"Expected 'bob', got '{identity}'"
        assert 0.0 <= score <= 1.0

    def test_match_unknown_person(self, tmp_path):
        """Query significantly different from enrolled residents should return None."""
        gr = _make_gait_recogniser(tmp_path, similarity_threshold=0.999)  # very strict
        seq_enroll = _make_silhouettes(10, seed=0)
        seq_query = _make_silhouettes(10, seed=999)  # different random seed

        gr.enroll("carol", [seq_enroll])
        identity, score = gr.match(seq_query)
        assert identity is None, f"Expected None (unknown), got '{identity}'"

    def test_match_returns_best_of_multiple_residents(self, tmp_path):
        """When multiple residents are enrolled, match returns the best."""
        gr = _make_gait_recogniser(tmp_path, similarity_threshold=0.0)

        seq_alice = _make_silhouettes(10, seed=10)
        seq_bob = _make_silhouettes(10, seed=20)

        gr.enroll("alice", [seq_alice])
        gr.enroll("bob", [seq_bob])

        # Query with alice's sequence; alice should be the best match
        identity, score = gr.match(seq_alice)
        assert identity == "alice", f"Expected 'alice', got '{identity}'"
        assert score > 0.0

    def test_enroll_multiple_sequences(self, tmp_path):
        """Multiple sequences per person should all be accepted."""
        gr = _make_gait_recogniser(tmp_path)
        seqs = [_make_silhouettes(10, seed=s) for s in range(3)]
        gr.enroll("dave", seqs)
        assert "dave" in gr.gallery.entries

    def test_enroll_empty_sequences_raises(self, tmp_path):
        """Enrolling with an empty list of sequences should raise ValueError."""
        gr = _make_gait_recogniser(tmp_path)
        with pytest.raises(ValueError, match="No sequences"):
            gr.enroll("eve", [])

    def test_enroll_too_short_sequences_raises(self, tmp_path):
        """All-too-short sequences should raise ValueError."""
        gr = _make_gait_recogniser(tmp_path, min_sequence_frames=10)
        short_seq = _make_silhouettes(3)  # 3 < 10
        with pytest.raises(ValueError, match="too short"):
            gr.enroll("frank", [short_seq])


# ---------------------------------------------------------------------------
# match_gei() convenience method
# ---------------------------------------------------------------------------

class TestMatchGEI:
    """Tests for the match_gei() convenience method."""

    def test_match_gei_with_precomputed(self, tmp_path):
        """match_gei() should accept a pre-computed GEI and return a match."""
        gr = _make_gait_recogniser(tmp_path, similarity_threshold=0.0)
        seq = _make_silhouettes(10, seed=5)
        gr.enroll("grace", [seq])

        gei = gr.generate_gei(seq)
        identity, score = gr.match_gei(gei)
        assert identity == "grace"
        assert score >= 0.0

    def test_match_gei_empty_gallery(self, tmp_path):
        """match_gei() on an empty gallery returns (None, 0.0)."""
        gr = _make_gait_recogniser(tmp_path)
        gei = np.random.rand(32, 24).astype(np.float32)
        identity, score = gr.match_gei(gei)
        assert identity is None
        assert score == 0.0


# ---------------------------------------------------------------------------
# Gallery Persistence
# ---------------------------------------------------------------------------

class TestGalleryPersistence:
    """Tests for gallery serialisation and deserialisation."""

    def test_gallery_saves_and_loads(self, tmp_path):
        """Gallery persisted after enrollment must reload correctly."""
        gallery_path = str(tmp_path / "gait_gallery.pkl")
        gr = _make_gait_recogniser(tmp_path, gallery_path=gallery_path)
        seq = _make_silhouettes(10, seed=3)
        gr.enroll("henry", [seq])

        # Load a fresh GaitRecogniser pointing at the same gallery file
        gr2 = _make_gait_recogniser(tmp_path, gallery_path=gallery_path)
        assert "henry" in gr2.gallery.entries, "Resident not found after reload"

    def test_gallery_match_after_reload(self, tmp_path):
        """Matches should remain consistent after gallery reload."""
        gallery_path = str(tmp_path / "gait_gallery.pkl")
        gr = _make_gait_recogniser(
            tmp_path, gallery_path=gallery_path, similarity_threshold=0.0
        )
        seq = _make_silhouettes(10, seed=8)
        gr.enroll("iris", [seq])

        gr2 = _make_gait_recogniser(
            tmp_path, gallery_path=gallery_path, similarity_threshold=0.0
        )
        identity, score = gr2.match(seq)
        assert identity == "iris"


# ---------------------------------------------------------------------------
# from_config() factory
# ---------------------------------------------------------------------------

class TestFromConfig:
    """Tests for GaitRecogniser.from_config()."""

    _config = {
        "gait_recognition": {
            "gei_size": [128, 88],
            "pca_components": 64,
            "similarity_threshold": 0.55,
            "gallery_path": "/tmp/test_gait_gallery.pkl",
            "min_sequence_frames": 20,
            "target_sequence_frames": 40,
        }
    }

    def test_from_config_reads_gei_size(self, tmp_path):
        cfg = dict(self._config)
        cfg["gait_recognition"] = dict(cfg["gait_recognition"])
        cfg["gait_recognition"]["gallery_path"] = str(tmp_path / "g.pkl")
        gr = GaitRecogniser.from_config(cfg)
        assert gr.gei_size == (128, 88)

    def test_from_config_reads_pca_components(self, tmp_path):
        cfg = dict(self._config)
        cfg["gait_recognition"] = dict(cfg["gait_recognition"])
        cfg["gait_recognition"]["gallery_path"] = str(tmp_path / "g.pkl")
        gr = GaitRecogniser.from_config(cfg)
        assert gr.pca_components == 64

    def test_from_config_reads_threshold(self, tmp_path):
        cfg = dict(self._config)
        cfg["gait_recognition"] = dict(cfg["gait_recognition"])
        cfg["gait_recognition"]["gallery_path"] = str(tmp_path / "g.pkl")
        gr = GaitRecogniser.from_config(cfg)
        assert gr.similarity_threshold == pytest.approx(0.55)

    def test_from_config_reads_min_sequence_frames(self, tmp_path):
        cfg = dict(self._config)
        cfg["gait_recognition"] = dict(cfg["gait_recognition"])
        cfg["gait_recognition"]["gallery_path"] = str(tmp_path / "g.pkl")
        gr = GaitRecogniser.from_config(cfg)
        assert gr.min_sequence_frames == 20

    def test_from_config_defaults_when_section_missing(self, tmp_path):
        """from_config() with empty config uses sensible defaults."""
        gr = GaitRecogniser.from_config(
            {"gait_recognition": {"gallery_path": str(tmp_path / "g.pkl")}}
        )
        assert gr.gei_size == (128, 88)
        assert gr.pca_components == 128
        assert gr.similarity_threshold == pytest.approx(0.60)
