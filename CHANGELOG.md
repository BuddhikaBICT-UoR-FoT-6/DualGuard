# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added
- **Empirical Score Extraction:** `scripts/extract_empirical_scores.py` measures ArcFace similarities on the QMUL-SurvFace verification protocol and PCA-GEI similarities on BUAA-Duke-Gait (PCA fitted on the identity-disjoint `train` split), and writes identity-disjoint calibration/test score archives.
- **EmpiricalScoreBank:** serves measured score pools through the `FaceDataLoader` interface so the ablation harness runs on real data.
- **Zone-Gated Suppression:** `sbca.require_face_for_suppress` prevents SBCA from clearing a subject on gait evidence alone.
- **Empirical ROC/DET:** curves are now computed from stored per-trial scores instead of a curve fitted through a single operating point.
- Unit tests for the score bank, zone gating, and evaluation helpers (`tests/test_empirical_evaluation.py`).
- **Silhouette Disentanglement:** Upgraded YOLOv8 to `yolov8n-seg.pt` to isolate pixel-perfect masks, preventing MOG2 from merging side-by-side walkers.
- **Occlusion Detection:** Analyzes bounding box aspect ratio and silhouette solidity to pause GEI accumulation when a resident carries large objects.
- **Liveness Detection (Anti-Spoofing):** Uses Laplacian Variance on Zone 1 faces to reject 2D printed photos and digital screens.
- **Approach Angle Estimator:** Evaluates tracking trajectories and dynamically penalizes the CZIC fusion score for diagonal approaches.
- **Continuous Passive Learning:** Wired the `GalleryUpdater` to silently aggregate Face/Gait templates upon successful SBCA `SUPPRESS` decisions.
- **Night Vision Enhancer:** Built a low-light preprocessing module using CLAHE and gamma correction.
- **Architecture Documentation:** Added comprehensive `README.md`, `LICENSE`, and `CHANGELOG.md`.

### Changed
- `scripts/evaluate.py` fixes every threshold on the calibration split at the target FSR and reports the test split once, with bootstrap (C1–C3) or repeat-based (C4–C7) 95% confidence intervals. `--source simulated` keeps the prototype distributions.
- C5 now ablates the face stream (gait-only sequential accumulation), so it is no longer identical to C6.
- Evasive walk-ups now withhold face similarity (obfuscated face) instead of supplying an impostor face score.
- `scripts/calibrate_sbca.py` requires an empirical NPZ instead of synthesising Gaussian scores.
- Evaluated and optimized the SBCA logic via MLE calibration.
- Replaced hardcoded SSS weights with a learned Random Forest classifier.
- Disabled the learned Random Forest SSS classifier again (renamed to `models/sss_classifier_rf.pkl.disabled`). It was trained on CASIA-B silhouettes against artificially cropped copies; the zone classifier now uses the documented weighted sum of five silhouette measures.
- SBCA likelihood models re-calibrated from empirical QMUL-SurvFace and BUAA-Duke-Gait scores, replacing the earlier synthetic calibration.
- `.gitignore` rewritten as UTF-8 (the `Video samples/` rule had been appended in UTF-16 and was ignored by git); images, video, score archives and model files are now excluded, except the architecture diagrams in `Docs/Diagrams/`.

### Fixed
- SBCA suppressed every gait-matching impersonator in Zone 3 (FSR = 1.0 for C5–C7) because it reached `min_frames` before face evidence arrived.
- CZIC evaluation passed different FQS/SSS values to genuine and impostor trials, leaking the label into the fusion weights.
- Walk-ups that ended without a threshold crossing were silently dropped from FAR/FSR; they are now force-decided and reported as `forced_decision_rate`.
- Resolved UTF-8 encoding issues in the calibration report generator.
- Fixed an issue where the `plot_roc_curves.py` script crashed due to NumPy 2.0 deprecations (replaced `np.trapz` with `np.trapezoid`).
