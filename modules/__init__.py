# DualGuard Modules Package
# Dual-mode person recognition system for residential CCTV alert suppression.
#
# Architecture:
#   Zone 1 (<5m)  : Face recognition via ArcFace
#   Zone 2 (5-10m): Super-resolution enhanced face recognition
#   Zone 3 (>10m) : Gait recognition via GEI + PCA
#
# Novel Contributions:
#   1. Multi-signal zone classifier (FQS + BBH + SSS)
#   2. Silhouette Shape Score (SSS) as distance proxy AND identity feature
#   3. Cross-Zone Identity Consistency (CZIC) for impersonation detection

from modules.person_detector import PersonDetector, Detection
from modules.background_subtractor import SilhouetteExtractor
from modules.zone_classifier import ZoneClassifier
from modules.face_recogniser import FaceRecogniser
from modules.sr_enhancer import SREnhancer
from modules.gait_recogniser import GaitRecogniser

__all__ = [
    "PersonDetector",
    "Detection",
    "SilhouetteExtractor",
    "ZoneClassifier",
    "FaceRecogniser",
    "SREnhancer",
    "GaitRecogniser",
]

