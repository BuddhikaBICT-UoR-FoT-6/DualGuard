"""
DualGuard — Face Recogniser Unit Tests
======================================
Research Context
----------------
This test suite verifies the functionality of the FaceRecogniser module.
It checks:
  1. Face embedding extraction, including coordinate boundaries, sorting multiple
     detected faces by area, and manual L2 normalisation fallback.
  2. Safe handling of empty crops or frames with no faces.
  3. Resident gallery registration and binary persistence (saving/loading pkl database).
  4. Query recognition logic using cosine similarity against enrolled templates,
     correctly identifying known residents above threshold and rejecting unknown
     subjects.

All tests completely mock InsightFace's FaceAnalysis tool to run deterministically
without network downloads or model weight dependencies.
"""

from pathlib import Path
from unittest.mock import MagicMock
import numpy as np
import pytest
from modules.face_recogniser import FaceRecogniser


class MockFace:
    """Mock representing InsightFace Face output structure."""
    def __init__(self, bbox: list, normed_embedding: np.ndarray) -> None:
        self.bbox = bbox
        self.normed_embedding = normed_embedding


class MockFaceWithRawEmbedding:
    """Mock representing InsightFace Face output without pre-normalised embedding."""
    def __init__(self, bbox: list, embedding: np.ndarray) -> None:
        self.bbox = bbox
        self.embedding = embedding


@pytest.fixture
def mock_app() -> MagicMock:
    """Fixture providing a mock FaceAnalysis app."""
    return MagicMock()


@pytest.fixture
def recogniser(mock_app: MagicMock, tmp_path: Path) -> FaceRecogniser:
    """Fixture providing a FaceRecogniser configured with a temporary gallery path."""
    gallery_file = tmp_path / "face_gallery.pkl"
    r = FaceRecogniser(gallery_path=str(gallery_file))
    r._app = mock_app
    return r


def test_get_embedding(recogniser: FaceRecogniser, mock_app: MagicMock) -> None:
    """Should extract L2-normalised face embedding correctly from largest face."""
    face_crop = np.zeros((100, 100, 3), dtype=np.uint8)
    
    # Mock multiple faces: a small one and a larger one
    small_face = MockFace(bbox=[10, 10, 20, 20], normed_embedding=np.zeros(512))
    large_emb = np.random.randn(512).astype(np.float32)
    large_emb /= np.linalg.norm(large_emb)
    large_face = MockFace(bbox=[30, 20, 80, 70], normed_embedding=large_emb)
    
    mock_app.get.return_value = [small_face, large_face]

    emb = recogniser.get_embedding(face_crop)

    assert emb is not None
    assert emb.shape == (512,)
    # Verify the largest face embedding is selected
    assert np.array_equal(emb, large_emb)
    assert np.allclose(np.linalg.norm(emb), 1.0, atol=1e-5)


def test_get_embedding_fallback(recogniser: FaceRecogniser, mock_app: MagicMock) -> None:
    """Should manually L2-normalise the embedding if normed_embedding is missing."""
    face_crop = np.zeros((100, 100, 3), dtype=np.uint8)
    
    # Create an unnormalised raw embedding: [3.0, 4.0, 0, ..., 0] -> magnitude is 5.0
    raw_emb = np.zeros(512, dtype=np.float32)
    raw_emb[0] = 3.0
    raw_emb[1] = 4.0
    
    mock_face = MockFaceWithRawEmbedding(bbox=[10, 10, 90, 90], embedding=raw_emb)
    mock_app.get.return_value = [mock_face]

    emb = recogniser.get_embedding(face_crop)

    assert emb is not None
    # Normalized: [3/5, 4/5, 0, ...] -> [0.6, 0.8, 0, ...]
    assert np.allclose(emb[0], 0.6)
    assert np.allclose(emb[1], 0.8)
    assert np.allclose(np.linalg.norm(emb), 1.0, atol=1e-5)


def test_get_embedding_no_face(recogniser: FaceRecogniser, mock_app: MagicMock) -> None:
    """Should return None if no face is detected in the crop."""
    face_crop = np.zeros((100, 100, 3), dtype=np.uint8)
    mock_app.get.return_value = []

    emb = recogniser.get_embedding(face_crop)
    assert emb is None


def test_get_embedding_empty_crop(recogniser: FaceRecogniser) -> None:
    """Should return None immediately for an empty or None crop."""
    assert recogniser.get_embedding(None) is None
    assert recogniser.get_embedding(np.empty((0, 0, 3), dtype=np.uint8)) is None


def test_register_face(recogniser: FaceRecogniser) -> None:
    """Should L2-normalise and add the face template to the gallery."""
    raw_emb = np.zeros(512, dtype=np.float32)
    raw_emb[0] = 10.0
    
    recogniser.register_face("resident_a", raw_emb)

    assert "resident_a" in recogniser.gallery
    assert len(recogniser.gallery["resident_a"]) == 1
    # Check normalization: [10.0, 0, ...] becomes [1.0, 0, ...]
    assert recogniser.gallery["resident_a"][0][0] == 1.0


def test_gallery_load_save(recogniser: FaceRecogniser, tmp_path: Path) -> None:
    """Should successfully serialize and deserialize the gallery pickle database."""
    emb = np.zeros(512, dtype=np.float32)
    emb[0] = 1.0
    recogniser.register_face("resident_b", emb)
    recogniser.save_gallery()

    # Re-initialise a fresh FaceRecogniser sharing the same pickle path
    new_recogniser = FaceRecogniser(gallery_path=str(recogniser.gallery_path))
    
    assert "resident_b" in new_recogniser.gallery
    assert len(new_recogniser.gallery["resident_b"]) == 1
    assert np.array_equal(new_recogniser.gallery["resident_b"][0], emb)


def test_recognise_known(recogniser: FaceRecogniser, mock_app: MagicMock) -> None:
    """Should recognize a resident if cosine similarity exceeds threshold."""
    # Register template: [1.0, 0.0, ...]
    template = np.zeros(512, dtype=np.float32)
    template[0] = 1.0
    recogniser.register_face("resident_1", template)

    # Query: [0.98, 0.1, 0, ...] (similarity = 0.98, threshold is 0.50)
    query_emb = np.zeros(512, dtype=np.float32)
    query_emb[0] = 0.98
    query_emb[1] = 0.1
    query_emb /= np.linalg.norm(query_emb)
    
    mock_face = MockFace(bbox=[10, 10, 90, 90], normed_embedding=query_emb)
    mock_app.get.return_value = [mock_face]

    result = recogniser.recognise(np.zeros((100, 100, 3), dtype=np.uint8))

    expected_similarity = float(np.dot(template, query_emb))
    assert result["identity"] == "resident_1"
    assert result["is_known"] is True
    assert np.allclose(result["similarity"], expected_similarity, atol=1e-5)
    assert np.array_equal(result["embedding"], query_emb)


def test_recognise_unknown(recogniser: FaceRecogniser, mock_app: MagicMock) -> None:
    """Should match as 'unknown' if best similarity falls below threshold."""
    # Register template: [1.0, 0.0, ...]
    template = np.zeros(512, dtype=np.float32)
    template[0] = 1.0
    recogniser.register_face("resident_1", template)

    # Query: [0.3, 0.9, 0, ...] (similarity = 0.3 < 0.50 threshold)
    query_emb = np.zeros(512, dtype=np.float32)
    query_emb[0] = 0.3
    query_emb[1] = 0.9
    query_emb /= np.linalg.norm(query_emb)
    
    mock_face = MockFace(bbox=[10, 10, 90, 90], normed_embedding=query_emb)
    mock_app.get.return_value = [mock_face]

    result = recogniser.recognise(np.zeros((100, 100, 3), dtype=np.uint8))

    expected_similarity = float(np.dot(template, query_emb))
    assert result["identity"] == "unknown"
    assert result["is_known"] is False
    assert np.allclose(result["similarity"], expected_similarity, atol=1e-5)
