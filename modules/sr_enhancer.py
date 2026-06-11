"""
DualGuard — Module 5: Super-Resolution Enhancer
================================================
Research Context
----------------
Residential CCTV cameras suffer from severe resolution degradation when subjects are
at mid-range distances (Zone 2, 5–10 m). The face crop contains fewer pixels and is
often corrupted by sensor noise and video compression artifacts, making standard facial
recognition (ArcFace) unreliable.

DualGuard resolves this by introducing the Super-Resolution Enhancer. When the Face Quality
Score (FQS) falls below the threshold (apply_below_fqs = 0.60), this module upscales the face
crop by 4x using Real-ESRGAN (xinntao et al., 2021). Real-ESRGAN improves upon the original
ESRGAN by using a U-Net discriminator and a more realistic degradation pipeline during training.

Furthermore, this module implements a novel multi-frame super-resolution fusion:
  - When a sequence of consecutive face crops is available (min_frames_multiframe >= 3),
    the crops are aligned and averaged in float32 space. This temporal averaging acts
    as a high-frequency denoising filter, removing transient compression artifacts.
  - The fused denoised crop is then passed to the spatial super-resolution generator (RRDBNet),
    producing a high-fidelity upscaled crop that significantly improves face recognition accuracy.

To bypass the build/compilation issues of the broken `basicsr` package on Python 3.13, this
module implements the standard ESRGAN generator network (RRDBNet) in pure PyTorch, loading
the official pretrained Real-ESRGAN weights.

References:
  - Wang, X. et al. (2021). Real-ESRGAN: Training Real-World Blind Image Super-Resolution
    with Pure Synthetic Data. ICCVW 2021.
  - Wang, X. et al. (2018). ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks.
    ECCVW 2018.
"""

from __future__ import annotations

import functools
import logging
import os
import urllib.request
from pathlib import Path
from typing import Dict, List, Any, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Pure-PyTorch RRDBNet Architecture Definition (Standard ESRGAN/Real-ESRGAN)
# ----------------------------------------------------------------------

def make_layer(block, n_layers):
    """Helper to stack sequential layers."""
    layers = []
    for _ in range(n_layers):
        layers.append(block())
    return nn.Sequential(*layers)


class ResidualDenseBlock_5C(nn.Module):
    """Residual Dense Block with 5 convolutional layers."""

    def __init__(self, nf=64, gc=32, bias=True):
        super(ResidualDenseBlock_5C, self).__init__()
        # gc: growth channel, i.e. intermediate channels
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1, bias=bias)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1, bias=bias)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1, bias=bias)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1, bias=bias)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1, bias=bias)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    """Residual in Residual Dense Block."""

    def __init__(self, nf, gc=32):
        super(RRDB, self).__init__()
        self.RDB1 = ResidualDenseBlock_5C(nf, gc)
        self.RDB2 = ResidualDenseBlock_5C(nf, gc)
        self.RDB3 = ResidualDenseBlock_5C(nf, gc)

    def forward(self, x):
        out = self.RDB1(x)
        out = self.RDB2(out)
        out = self.RDB3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """
    Residual-in-Residual Dense Block Network (RRDBNet) generator.
    
    This is the standard ESRGAN and Real-ESRGAN x4 generator architecture.
    """

    def __init__(self, in_nc=3, out_nc=3, nf=64, nb=23, gc=32):
        super(RRDBNet, self).__init__()
        RRDB_block_f = functools.partial(RRDB, nf=nf, gc=gc)

        self.conv_first = nn.Conv2d(in_nc, nf, 3, 1, 1, bias=True)
        self.RRDB_trunk = make_layer(RRDB_block_f, nb)
        self.trunk_conv = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        
        # Upsampling layers
        self.upconv1 = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.upconv2 = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.HRconv = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.conv_last = nn.Conv2d(nf, out_nc, 3, 1, 1, bias=True)

        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        fea = self.conv_first(x)
        trunk = self.trunk_conv(self.RRDB_trunk(fea))
        fea = fea + trunk

        # 4x Upscaling (two stages of 2x nearest-neighbor interpolation + conv)
        fea = self.lrelu(self.upconv1(F.interpolate(fea, scale_factor=2, mode="nearest")))
        fea = self.lrelu(self.upconv2(F.interpolate(fea, scale_factor=2, mode="nearest")))
        out = self.conv_last(self.lrelu(self.HRconv(fea)))

        return out


# ----------------------------------------------------------------------
# SREnhancer Wrapper Class
# ----------------------------------------------------------------------

class SREnhancer:
    """
    Real-ESRGAN based face crop super-resolution enhancer.
    
    Provides spatial upscaling (enhance) and temporal multiframe fusion
    denoising (enhance_multiframe) for Zone 2 CCTV facial crops.
    """

    def __init__(
        self,
        model_name: str = "RealESRGAN_x4plus",
        upscale_factor: int = 4,
        min_frames_multiframe: int = 3,
        apply_below_fqs: float = 0.60,
        weights_path: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        """
        Initialise the SREnhancer.

        Parameters
        ----------
        model_name : str
            Name of the super resolution model (defaults to RealESRGAN_x4plus).
        upscale_factor : int
            Scaling factor of the model (defaults to 4).
        min_frames_multiframe : int
            Minimum number of frames required to trigger multiframe fusion.
        apply_below_fqs : float
            FQS threshold. If FQS is below this, deep SR is applied.
        weights_path : str, optional
            Local path to the model weights. Defaults to weights/RealESRGAN_x4plus.pth.
        device : str, optional
            Torch inference device ('cpu', 'cuda', etc.). Defaults to GPU if available.
        """
        self.model_name = model_name
        self.upscale_factor = upscale_factor
        self.min_frames_multiframe = min_frames_multiframe
        self.apply_below_fqs = apply_below_fqs

        # Configure weights path inside the repository structure
        if weights_path:
            self.weights_path = Path(weights_path)
        else:
            project_root = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            self.weights_path = project_root / "weights" / f"{model_name}.pth"

        # Determine Torch device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self._model: Optional[nn.Module] = None
        self._model_failed: bool = False  # set True if weights load fails; triggers bicubic fallback

        logger.info(
            "SREnhancer initialised | model=%s | apply_below_fqs=%.2f | "
            "min_frames_multiframe=%d | device=%s",
            self.model_name,
            self.apply_below_fqs,
            self.min_frames_multiframe,
            self.device,
        )

    def _download_weights(self) -> None:
        """Download pre-trained Real-ESRGAN weights if they do not exist locally.
        
        Also removes corrupted partial files (< 50 MB) before re-downloading.
        """
        MIN_VALID_BYTES = 50 * 1024 * 1024  # 67 MB expected; reject anything < 50 MB
        if self.weights_path.exists() and self.weights_path.stat().st_size < MIN_VALID_BYTES:
            logger.warning(
                "Corrupted/partial weights file detected (%d bytes). Removing and re-downloading.",
                self.weights_path.stat().st_size,
            )
            self.weights_path.unlink()

        if not self.weights_path.exists():
            self.weights_path.parent.mkdir(parents=True, exist_ok=True)
            logger.info("Downloading Real-ESRGAN weights to %s...", self.weights_path)
            url = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
            try:
                urllib.request.urlretrieve(url, str(self.weights_path))
                logger.info("Real-ESRGAN weights downloaded successfully.")
            except Exception as e:
                logger.error("Failed to download Real-ESRGAN weights: %s", e)
                raise RuntimeError("Failed to retrieve weights for SREnhancer.") from e

    @staticmethod
    def _remap_state_dict(state_dict: dict) -> dict:
        """Remap official Real-ESRGAN checkpoint keys to match the RRDBNet class attribute names.

        The official checkpoint uses:
            body.X.rdb1/rdb2/rdb3  →  RRDB_trunk.X.RDB1/RDB2/RDB3
            conv_body               →  trunk_conv
            conv_up1 / conv_up2     →  upconv1 / upconv2
            conv_hr                 →  HRconv

        This remapping allows strict loading without altering the architecture.
        """
        key_map = {
            "conv_body": "trunk_conv",
            "conv_up1": "upconv1",
            "conv_up2": "upconv2",
            "conv_hr": "HRconv",
        }
        new_sd = {}
        for k, v in state_dict.items():
            new_k = k
            # body.X.rdbY  →  RRDB_trunk.X.RDBY
            if new_k.startswith("body."):
                parts = new_k.split(".")
                # parts: ['body', 'X', 'rdbY', ...]
                if len(parts) >= 3 and parts[2].startswith("rdb"):
                    parts[0] = "RRDB_trunk"
                    parts[2] = parts[2].upper()  # rdb1 → RDB1
                    new_k = ".".join(parts)
            # apply flat key remaps
            for old, new in key_map.items():
                if new_k == old or new_k.startswith(old + "."):
                    new_k = new + new_k[len(old):]
                    break
            new_sd[new_k] = v
        return new_sd

    def _get_model(self) -> Optional[nn.Module]:
        """Lazy-load the PyTorch RRDBNet model and load the pre-trained weights.
        
        Returns None if the model cannot be loaded (triggers bicubic fallback).
        """
        if self._model_failed:
            return None

        if self._model is None:
            try:
                # Ensure the weights are available locally
                self._download_weights()

                # Instantiate RRDBNet for RealESRGAN_x4plus: 3 channels, 64 features, 23 blocks
                model = RRDBNet(in_nc=3, out_nc=3, nf=64, nb=23, gc=32)
                
                # Load state dict
                state_dict = torch.load(self.weights_path, map_location=self.device,
                                        weights_only=True)
                
                # Official checkpoints often wrap parameters under 'params' or 'params_ema'
                if "params_ema" in state_dict:
                    state_dict = state_dict["params_ema"]
                elif "params" in state_dict:
                    state_dict = state_dict["params"]

                # Remap checkpoint key names to match RRDBNet class attributes
                state_dict = self._remap_state_dict(state_dict)

                model.load_state_dict(state_dict, strict=True)
                model.eval().to(self.device)
                self._model = model
                logger.info("Real-ESRGAN model loaded successfully on %s", self.device)
            except Exception as e:
                logger.error(
                    "Failed to load Real-ESRGAN model: %s. "
                    "Super-resolution disabled — falling back to bicubic upscaling.", e
                )
                self._model_failed = True
                return None
                
        return self._model

    def enhance(self, face_crop: np.ndarray, fqs: float = 0.0) -> np.ndarray:
        """
        Enhance a low-resolution BGR face crop.

        If FQS is below apply_below_fqs, applies deep Real-ESRGAN super-resolution.
        Otherwise, bypasses deep inference and applies standard bicubic upscaling
        to maintain spatial resolution consistency.

        Parameters
        ----------
        face_crop : np.ndarray
            BGR image crop of the face.
        fqs : float
            Face Quality Score from ZoneClassifier.

        Returns
        -------
        upscaled_crop : np.ndarray
            4x upscaled BGR image crop.
        """
        if face_crop is None or face_crop.size == 0:
            return face_crop

        h, w = face_crop.shape[:2]

        # Gating check: if quality is already high, bypass heavy deep model inference
        if fqs >= self.apply_below_fqs:
            logger.debug(
                "Super-resolution bypassed | FQS %.2f >= threshold %.2f. "
                "Applying bicubic interpolation.",
                fqs,
                self.apply_below_fqs,
            )
            return cv2.resize(
                face_crop,
                (w * self.upscale_factor, h * self.upscale_factor),
                interpolation=cv2.INTER_CUBIC,
            )

        # Apply deep super-resolution (falls back to bicubic if model unavailable)
        model = self._get_model()

        if model is None:
            # Model failed to load — use bicubic as graceful degradation
            return cv2.resize(
                face_crop,
                (w * self.upscale_factor, h * self.upscale_factor),
                interpolation=cv2.INTER_CUBIC,
            )

        # Preprocessing: convert BGR to RGB, normalize to [0, 1], and transpose to (1, C, H, W)
        img_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        img_tensor = torch.from_numpy(img_rgb.transpose(2, 0, 1)).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0).to(self.device)

        try:
            with torch.no_grad():
                output_tensor = model(img_tensor)

            # Postprocessing: squeeze, clamp to [0, 1], transpose, scale, and convert to BGR
            output_tensor = output_tensor.squeeze(0).clamp(0, 1).cpu().numpy()
            output_rgb = (output_tensor.transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
            output_bgr = cv2.cvtColor(output_rgb, cv2.COLOR_RGB2BGR)
            return output_bgr
            
        except Exception as e:
            logger.error("Real-ESRGAN inference failed: %s. Falling back to bicubic.", e)
            return cv2.resize(
                face_crop,
                (w * self.upscale_factor, h * self.upscale_factor),
                interpolation=cv2.INTER_CUBIC,
            )

    def enhance_multiframe(
        self,
        face_crops: List[np.ndarray],
        fqs_scores: Optional[List[float]] = None,
    ) -> np.ndarray:
        """
        Apply multiframe super-resolution to a sequence of face crops.

        Aligns/resizes the crops, averages them to filter temporal sensor/compression
        noise, and applies spatial super-resolution on the fused crop.

        Parameters
        ----------
        face_crops : list of np.ndarray
            Sequence of BGR face crop frames.
        fqs_scores : list of float, optional
            FQS scores corresponding to each frame.

        Returns
        -------
        upscaled_crop : np.ndarray
            4x upscaled BGR image crop.
        """
        if not face_crops:
            raise ValueError("face_crops list cannot be empty.")

        # Clean list to handle None inputs
        valid_crops = [c for c in face_crops if c is not None and c.size > 0]
        if not valid_crops:
            raise ValueError("No valid face crops in the provided sequence.")

        # Fallback: if sequence is too short, perform single-frame enhancement on the best frame
        if len(valid_crops) < self.min_frames_multiframe:
            logger.debug(
                "Multiframe bypassed | Sequence length %d < min %d. "
                "Falling back to single-frame SR.",
                len(valid_crops),
                self.min_frames_multiframe,
            )
            if fqs_scores and len(fqs_scores) == len(face_crops):
                # Pick the crop with the highest FQS
                best_idx = int(np.argmax(fqs_scores))
                return self.enhance(face_crops[best_idx], fqs_scores[best_idx])
            else:
                return self.enhance(valid_crops[-1], 0.0)

        # Temporal Average Fusion: resize all crops to match the dimensions of the target frame
        target_h, target_w = valid_crops[-1].shape[:2]
        
        resized_crops = []
        for crop in valid_crops:
            if crop.shape[:2] != (target_h, target_w):
                resized_crops.append(
                    cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
                )
            else:
                resized_crops.append(crop)

        # Average crops element-wise in float32 space to act as a noise reduction filter
        fused_float = np.mean(resized_crops, axis=0)
        fused_bgr = fused_float.round().astype(np.uint8)

        # Determine the quality score to pass: the average FQS of the sequence
        avg_fqs = float(np.mean(fqs_scores)) if fqs_scores else 0.0

        logger.info(
            "Applying multiframe SR | Fused %d frames | Average FQS: %.2f",
            len(valid_crops),
            avg_fqs,
        )
        return self.enhance(fused_bgr, avg_fqs)

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "SREnhancer":
        """
        Construct an SREnhancer from a DualGuard config dict.

        Parameters
        ----------
        config : dict
            Full parsed config.yaml dict. Reads 'super_resolution' section.

        Returns
        -------
        SREnhancer
        """
        sr_cfg = config.get("super_resolution", {})
        return cls(
            model_name=sr_cfg.get("model", "RealESRGAN_x4plus"),
            upscale_factor=sr_cfg.get("upscale_factor", 4),
            min_frames_multiframe=sr_cfg.get("min_frames_multiframe", 3),
            apply_below_fqs=sr_cfg.get("apply_below_fqs", 0.60),
        )
