# DualGuard: Advanced Multi-Modal Biometric Security

DualGuard is a research-grade residential CCTV security system designed to eliminate "alert fatigue" by intelligently filtering out known residents while instantly flagging strangers and impersonators. 

It achieves this through a robust, multi-modal biometric pipeline that combines **Gait Recognition** (at a distance) with **Face Recognition** (close-up), fused together using a Sequential Biometric Confidence Accumulator (SBCA) based on Abraham Wald's Sequential Probability Ratio Test (SPRT).

## Core Architecture

DualGuard operates across three distinct distance zones:
* **Zone 3 (Far Distance, >10m):** Relies entirely on Gait Energy Images (GEI) via PCA projection.
* **Zone 2 (Mid Distance, 5-10m):** Uses a Cross-Zone Identity Correlator (CZIC) to fuse early Face Quality Scores with Gait Similarity.
* **Zone 1 (Close Distance, <5m):** Relies heavily on high-resolution Face Recognition (InsightFace) combined with Liveness Detection.

### Key Defenses
* **Silhouette Disentanglement:** Uses YOLOv8-seg masks to cleanly separate side-by-side walkers, preventing GEI corruption.
* **Occlusion Detection:** Dynamically pauses gait aggregation if a resident is carrying a large box or umbrella.
* **Night Vision Enhancer:** Employs CLAHE and Gamma correction to maintain Face and Gait reliability in low-light environments.
* **Trajectory Anomaly Detection:** Flags evasive maneuvers (crawling, lingering) by tracking Silhouette Shape Scores (SSS) against expected mathematical sigmoids.
* **Anti-Spoofing:** Utilizes Laplacian Variance in Zone 1 to flag 2D printed photos and digital screens.

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/DualGuard.git
   cd DualGuard
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *Note: DualGuard requires PyTorch and Ultralytics (YOLOv8).*

## Usage

DualGuard is designed to process offline CCTV footage or live camera streams.

```bash
# Run the central pipeline on a video file
python main.py

# Run systematic ablation evaluation
python scripts/evaluate.py

# Generate ROC and DET curves for the research report
python scripts/plot_roc_curves.py
```

Check `config.yaml` to adjust thresholds for the background subtractor, zone classifier, and biometric correlators.

## Technical Documentation

See [DualGuard Technical and Scientific Reference](Docs/DUALGUARD_TECHNICAL_DOCUMENT.md)
for the complete system architecture, algorithms, equations, module inventory,
evaluation protocol, dataset status, limitations, and reproducibility procedure.
