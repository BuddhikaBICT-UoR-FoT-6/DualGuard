# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added
- **Silhouette Disentanglement:** Upgraded YOLOv8 to `yolov8n-seg.pt` to isolate pixel-perfect masks, preventing MOG2 from merging side-by-side walkers.
- **Occlusion Detection:** Analyzes bounding box aspect ratio and silhouette solidity to pause GEI accumulation when a resident carries large objects.
- **Liveness Detection (Anti-Spoofing):** Uses Laplacian Variance on Zone 1 faces to reject 2D printed photos and digital screens.
- **Approach Angle Estimator:** Evaluates tracking trajectories and dynamically penalizes the CZIC fusion score for diagonal approaches.
- **Continuous Passive Learning:** Wired the `GalleryUpdater` to silently aggregate Face/Gait templates upon successful SBCA `SUPPRESS` decisions.
- **Night Vision Enhancer:** Built a low-light preprocessing module using CLAHE and gamma correction.
- **Architecture Documentation:** Added comprehensive `README.md`, `LICENSE`, and `CHANGELOG.md`.

### Changed
- Evaluated and optimized the SBCA logic via MLE calibration.
- Replaced hardcoded SSS weights with a learned Random Forest classifier.

### Fixed
- Resolved UTF-8 encoding issues in the calibration report generator.
- Fixed an issue where the `plot_roc_curves.py` script crashed due to NumPy 2.0 deprecations (replaced `np.trapz` with `np.trapezoid`).
