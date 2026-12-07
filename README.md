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
   git clone https://github.com/BuddhikaBICT-UoR-FoT-6/DualGuard.git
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

# Score every local benchmark (CASIA-A/B/C, SCface, QMUL-SurvFace open-set)
python scripts/run_benchmarks.py
python scripts/run_benchmarks.py --only scface --no-sr   # one stage, skip super-resolution

# Measure end-to-end frames per second on a clip
python scripts/benchmark_throughput.py --video path/to/clip.mp4 [--no-sr]
```

Check `config.yaml` to adjust thresholds for the background subtractor, zone classifier, and biometric correlators.

## Measured Results

All figures come from real InsightFace ArcFace embeddings and PCA-GEI gait
signatures. Identities are split once into calibration and test halves by an
md5 hash; every threshold is fixed on the calibration half for a 5% false
suppression rate (FSR, strangers wrongly cleared) and applied to the test half.
FAR is the share of residents wrongly alerted. Full numbers are in
`data/benchmark_summary.json`, `output/ablation_results.json` (not tracked) and
`data/throughput_summary.json`.

| Benchmark | Condition | Rank-1 | AUC | FAR | FSR |
|---|---|---|---|---|---|
| SCface visible | 1.0 m / 2.6 m / 4.2 m | 1.000 / 0.997 / 0.831 | 1.000 / 1.000 / 0.974 | 0.000 / 0.000 / 0.083 | 0.048 / 0.050 / 0.047 |
| SCface visible + Real-ESRGAN | 2.6 m / 4.2 m | 0.974 / 0.505 | 0.999 / 0.943 | 0.008 / 0.233 | 0.043 / 0.043 |
| SCface infrared | 1.0 m / 2.6 m / 4.2 m | 0.977 / 0.808 / 0.269 | 0.999 / 0.986 / 0.797 | 0.007 / 0.076 / 0.556 | 0.043 / 0.047 / 0.039 |
| QMUL-SurvFace | open-set, 300 gallery ids | 0.168 | 0.567 | 0.913 | 0.054 |
| CASIA-A gait | 3 views | 0.908 | 0.979 | 0.381 | 0.016 |
| CASIA-B gait | normal / bag / coat | 0.963 / 0.569 / 0.128 | 0.978 / 0.780 / 0.668 | 0.084 / 0.594 / 0.837 | 0.065 / 0.085 / 0.059 |
| CASIA-C gait (IR, night) | normal / fast / slow / bag | 0.997 / 0.889 / 0.879 / 0.408 | 1.000 / 0.993 / 0.997 / 0.927 | 0.000 / 0.043 / 0.012 / 0.401 | 0.042 / 0.047 / 0.041 / 0.047 |

Ablation (`scripts/evaluate.py --seed 42 --pairs 100`; C5 to C7 are simulated
walk-ups whose FSR counts gait-matched impersonators suppressed):

| Condition | FAR | FSR | Median frames |
|---|---|---|---|
| C1 face, largest SurvFace faces | 0.673 | 0.074 | – |
| C2 face, mid-size SurvFace faces | 0.753 | 0.030 | – |
| C3 gait (BUAA-Duke-Gait) | 0.554 | 0.051 | – |
| C4 CZIC fusion | 0.536 | 0.052 | – |
| C5 SBCA, gait only | 0.376 | 0.608 | 35 |
| C6 CZIC + SBCA | 0.364 | 0.548 | 16 |
| C7 full system | 0.416 | 0.000* | 16 |

\* C7 gives every impersonator a synthetic evasive trajectory, so the
trajectory rules always fire; read C6 for normal-walking impersonators.

Throughput on an Intel Core i5-10210U laptop (CPU only): 4.1 fps on an
848 × 508 clip and 1.3 fps on a 1280 × 720 clip, against a 15 fps target.
With super-resolution disabled (`--no-sr`) the figures are 4.2 and 2.2 fps and the
worst single frame drops from 15 s to 1.2 s, so Real-ESRGAN causes the stalls
but the other stages still keep the pipeline below real time.

Known weaknesses shown by these runs: Real-ESRGAN lowers ArcFace accuracy,
gait fails for subjects in coats, surveillance-size faces are too weak to stop
gait-matched impersonators, and the pipeline is not yet real-time on a CPU.

## Data and Privacy

Datasets, embeddings, model weights, images and video are git-ignored and must
be obtained separately (see `HUGGINGFACE_DATASETS_GUIDE.md`). The local
`Video samples/` folder contains personal recordings and must never be
committed or uploaded.

## Technical Documentation

See [DualGuard Technical and Scientific Reference](Docs/DUALGUARD_TECHNICAL_DOCUMENT.md)
for the complete system architecture, algorithms, equations, module inventory,
evaluation protocol, dataset status, limitations, and reproducibility procedure.
