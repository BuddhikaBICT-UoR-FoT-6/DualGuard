"""
DualGuard — Super-Resolution Enhancer Unit Tests
================================================
Research Context
----------------
This test suite verifies the functionality of the SREnhancer module, focusing on:
  1. Gating logic: FQS >= threshold bypasses heavy deep learning inference and uses
     fast bicubic upscaling.
  2. Deep spatial super-resolution: FQS < threshold calls the PyTorch generator model
     to upscale the face crop.
  3. Multiframe temporal fusion fallback: sequences shorter than 3 frames fallback
     correctly to single-frame enhancement.
  4. Multiframe temporal fusion: a sequence of 3+ frames undergoes pixel-wise averaging
     to reduce temporal noise before spatial upscaling.

All PyTorch forward passes and weight downloads are completely mocked to run
deterministically and fast on CPU without network dependencies.
"""

from unittest.mock import MagicMock
import cv2
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from modules.sr_enhancer import SREnhancer


@pytest.fixture
def enhancer() -> SREnhancer:
    """Fixture providing an SREnhancer configured with a mock model."""
    enh = SREnhancer(
        model_name="RealESRGAN_x4plus",
        upscale_factor=4,
        min_frames_multiframe=3,
        apply_below_fqs=0.60,
        weights_path="dummy_weights.pth",
    )
    # Mock download_weights to prevent actual file downloads
    enh._download_weights = MagicMock()
    
    # Mock the internal model to execute a 4x nearest upsampling (simulating ESRGAN)
    mock_model = MagicMock()
    mock_model.side_effect = lambda x: F.interpolate(x, scale_factor=4, mode="nearest")
    
    enh._model = mock_model
    return enh


def test_enhance_bypass(enhancer: SREnhancer) -> None:
    """FQS >= threshold must bypass deep SR and apply standard bicubic interpolation."""
    # 10x10 input crop
    crop = np.ones((10, 10, 3), dtype=np.uint8) * 128
    
    # FQS is 0.70 >= apply_below_fqs (0.60)
    output = enhancer.enhance(crop, fqs=0.70)
    
    # Size must be scaled by 4x to 40x40
    assert output.shape == (40, 40, 3)
    # Average pixel value remains similar
    assert np.allclose(output, 128)
    
    # Model should NOT be called
    enhancer._model.assert_not_called()


def test_enhance_deep_sr(enhancer: SREnhancer) -> None:
    """FQS < threshold must trigger deep SR model inference."""
    # 10x10 input crop
    crop = np.ones((10, 10, 3), dtype=np.uint8) * 128
    
    # FQS is 0.30 < apply_below_fqs (0.60)
    output = enhancer.enhance(crop, fqs=0.30)
    
    # Size must be scaled by 4x to 40x40
    assert output.shape == (40, 40, 3)
    
    # Model SHOULD be called
    assert enhancer._model.call_count == 1


def test_enhance_multiframe_fallback(enhancer: SREnhancer) -> None:
    """If crops list is too short, falls back to single frame SR on best frame."""
    # Create two crops (fewer than min_frames_multiframe = 3)
    crop_1 = np.ones((10, 10, 3), dtype=np.uint8) * 50
    crop_2 = np.ones((10, 10, 3), dtype=np.uint8) * 100
    
    # FQS scores: crop_2 is higher quality
    fqs_scores = [0.20, 0.40]
    
    # Run multiframe enhancement
    output = enhancer.enhance_multiframe([crop_1, crop_2], fqs_scores)
    
    # Output size is 40x40
    assert output.shape == (40, 40, 3)
    
    # Fallback should select crop_2 (highest FQS = 0.40) and super-resolve it.
    # Given nearest interpolation model, output pixels will be 100
    assert np.allclose(output, 100)


def test_enhance_multiframe_fusion(enhancer: SREnhancer) -> None:
    """If crops list is >= 3, averages them to reduce noise and then upscales."""
    # 3 crops (>= min_frames_multiframe) with varying pixel intensities
    crop_1 = np.ones((10, 10, 3), dtype=np.uint8) * 100
    crop_2 = np.ones((10, 10, 3), dtype=np.uint8) * 110
    crop_3 = np.ones((10, 10, 3), dtype=np.uint8) * 120
    
    # All FQS scores below threshold to force deep SR
    fqs_scores = [0.20, 0.20, 0.20]
    
    # Run multiframe enhancement
    output = enhancer.enhance_multiframe([crop_1, crop_2, crop_3], fqs_scores)
    
    # Output size is 40x40
    assert output.shape == (40, 40, 3)
    
    # Average pixel intensity should be (100 + 110 + 120) / 3 = 110
    assert np.allclose(output, 110, atol=2)
