# DualGuard Architecture Documentation

This document provides a technical overview of the DualGuard pipeline and how the multi-modal modules interconnect.

## The Pipeline

1. **Person Detection (`PersonDetector`)**:
   Uses `yolov8n-seg.pt` to detect individuals in the frame. It extracts pixel-perfect segmentation masks, avoiding issues with overlapping bounding boxes when multiple people approach together.

2. **Silhouette Extraction (`SilhouetteExtractor`)**:
   Applies MOG2 background subtraction. The raw output is masked by the YOLOv8-seg mask to cleanly disentangle "side-by-side" walkers, resulting in high-fidelity silhouettes for Gait Recognition.

3. **Zone Classification (`ZoneClassifier`)**:
   Classifies the detection into one of three Zones based on:
   - Bounding Box Height Ratio (BBH)
   - Face Quality Score (FQS)
   - Silhouette Shape Score (SSS)

4. **Gait Recognition (`GaitRecogniser`)**:
   Aggregates up to 30 frames of silhouettes into a Gait Energy Image (GEI). Extracts features via PCA (Principal Component Analysis) and compares them against the known resident gallery using Cosine Distance.

5. **Face Recognition (`FaceRecogniser`)**:
   Extracts 512-dimensional face embeddings using InsightFace (ArcFace). It operates primarily in Zone 1 (and Zone 2 if the image quality is high enough). Faces are first validated by the `LivenessDetector` (Laplacian variance) to prevent photo/screen spoofing.

6. **Cross-Zone Identity Correlator (`CZIC`)**:
   Fuses the outputs of the Gait and Face recognizers. Weights dynamically shift from Gait-heavy (Zone 3) to Face-heavy (Zone 1) based on distance and quality metrics.

7. **Sequential Biometric Confidence Accumulator (`SBCA`)**:
   The mathematical core of DualGuard. Instead of making single-frame decisions, it aggregates fused scores over time using Wald's Sequential Probability Ratio Test (SPRT). It updates a log-likelihood ratio ($\lambda$) until it crosses the upper threshold (Resident Verified) or lower threshold (Stranger Alert).

8. **Anomaly Detectors (`OcclusionDetector` & `AngleEstimator`)**:
   - The **Occlusion Detector** pauses GEI generation if a person carries a large object.
   - The **Angle Estimator** penalizes the CZIC fusion score if the person approaches diagonally, requiring more frames for verification.

9. **Passive Enrollment (`GalleryUpdater`)**:
   When SBCA reaches absolute mathematical certainty (SUPPRESS threshold), the newest Face and Gait data is automatically pushed into the system's gallery, combating template aging.
