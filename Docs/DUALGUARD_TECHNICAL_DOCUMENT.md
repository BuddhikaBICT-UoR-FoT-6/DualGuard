# DualGuard: Complete Technical and Scientific Reference

**Version:** 1.0  
**System:** Advanced Multi-Modal Biometric Security for Residential CCTV  
**Document scope:** Architecture, algorithms, implementation, evaluation, datasets, limitations, and operational procedure

## 1. Executive Summary

DualGuard is a research-grade residential CCTV system that combines person detection, tracking, silhouette processing, face recognition, gait recognition, liveness analysis, trajectory analysis, and sequential statistical decision making. Its central goal is to suppress alerts for enrolled residents while detecting strangers and impersonation attempts.

The project does not treat biometric recognition as a single independent classification event. Instead, it progressively accumulates evidence over time. A tracked person moves between three distance zones, and the available modalities change by zone:

- **Zone 3 — Far range:** gait is dominant.
- **Zone 2 — Mid range:** face and gait are fused dynamically.
- **Zone 1 — Close range:** face is dominant.

The implementation uses Wald's Sequential Probability Ratio Test (SPRT) to implement the Sequential Biometric Confidence Accumulator (SBCA). The resulting system aims to make a decision with the smallest number of observations consistent with user-defined false-suppression and false-alert targets.

## 2. Research Motivation

Conventional biometric systems generally make one decision from one fixed modality and one image. In CCTV environments this approach is vulnerable to:

- low face resolution,
- poor illumination,
- motion blur,
- occlusion,
- camera pose variation,
- clothing and carrying objects,
- spoofed photographs or screens,
- an approaching person's changing visual quality,
- cross-modal disagreement,
- alert fatigue caused by repeated false alarms.

DualGuard addresses these problems with adaptive modality selection and cross-modal evidence accumulation. This shifts the security decision from "which modality is strongest in this frame?" to "what does the complete sequence of evidence support?"

## 3. System Goals

### 3.1 Functional Goals

1. Detect people in each CCTV frame.
2. Track each person consistently over time.
3. Extract person silhouettes and reject contaminated silhouettes.
4. Estimate the person's recognition zone.
5. Recognise close-range faces with InsightFace ArcFace embeddings.
6. Recognise far-range gait using GEI and PCA.
7. Fuse face and gait evidence dynamically.
8. Detect liveness failures and occlusion.
9. Detect suspicious trajectories and face-obfuscation behaviour.
10. Accumulate evidence using SPRT.
11. Suppress known-resident alerts or raise stranger/impersonator alerts.
12. Produce live findings and recorded annotated output.

### 3.2 Research Goals

The research measures seven operating conditions:

| Condition | Modalities | Purpose |
|---|---|---|
| C1 | Close-range face | Face-only near-range baseline |
| C2 | Mid-range face with super-resolution | Test SR benefit |
| C3 | Gait | Far-range baseline |
| C4 | CZIC | Single-frame face-gait fusion |
| C5 | SBCA | Sequential statistical decisioning |
| C6 | CZIC + SBCA | Fusion with sequential accumulation |
| C7 | Full DualGuard with SSS | Complete defense model |

## 4. Software Architecture

The central controller is [main.py](../main.py). It initializes the modules and processes the video frame-by-frame.

### 4.1 Processing Stages

1. Load YAML configuration.
2. Initialize all models and detectors.
3. Warm up InsightFace and Real-ESRGAN.
4. Open the configured live or offline video source.
5. Enhance low-light frames.
6. Run person detection.
7. Run MOG2 background subtraction.
8. Update SORT tracking state.
9. Extract the detected person's silhouette.
10. Filter overlapping silhouettes using segmentation masks.
11. Classify the subject's distance zone.
12. Recognise face, gait, or both, depending on zone.
13. Fuse modality evidence with CZIC.
14. Detect trajectory anomalies.
15. Add evidence to SBCA.
16. Emit suppress, stranger, uncertain, or impersonator decisions.
17. Draw the findings panel and write the output video.

### 4.2 Module Inventory

| Module | Scientific role |
|---|---|
| `person_detector.py` | YOLOv8-seg person detection and segmentation |
| `tracker.py` | SORT-style temporal track association |
| `background_subtractor.py` | MOG2 foreground/silhouette extraction |
| `zone_classifier.py` | FQS, BBH, and SSS-based zone assignment |
| `face_recogniser.py` | InsightFace face embeddings and gallery matching |
| `sr_enhancer.py` | Real-ESRGAN or bicubic fallback super-resolution |
| `gait_recogniser.py` | GEI generation, PCA projection, cosine matching |
| `czic.py` | Quality-dependent cross-zone score fusion |
| `open_set.py` | Open-set stranger and alert decisions |
| `gallery_updater.py` | Confidence-gated gallery updates |
| `sbca.py` | Wald SPRT sequential evidence accumulation |
| `sss_trajectory.py` | Anomaly and evasive-trajectory detection |
| `night_vision.py` | Luminance detection and low-light enhancement |
| `occlusion_detector.py` | Skip contaminated gait observations |
| `liveness_detector.py` | Laplacian-variance spoof screening |
| `angle_estimator.py` | Pose-angle confidence penalty |
| `data_loaders.py` | Gait, face, and GEI data utilities |
| `trajectory_stitcher.py` | Synthetic zone-to-zone trajectory generation |

## 5. Person Detection

The detection module uses YOLOv8-seg to locate people and generate optional instance masks. Detection is represented by a bounding box, confidence, track ID, and person crop.

The use of segmentation instead of bounding boxes alone is important. Segmentation supplies pixel-level foreground masks that can be separated from the silhouette returned by background subtraction.

### 5.1 Detection Thresholds

The detector applies:

- a confidence threshold,
- a minimum person bounding-box height,
- object class filtering for persons,
- optional mask extraction.

The configurable defaults are stored in `config.yaml`.

## 6. SORT Tracking

The tracker associates detections between frames using motion prediction and intersection-over-union (IoU). A SORT-style Kalman-filtered track maintains:

- a bounding-box state,
- track identity,
- missed-frame count,
- hit count,
- track age.

Tracks are created only after a minimum number of detections, preventing unstable short detections from generating biometric decisions.

### 6.1 Temporal Identity

A persistent track ID provides:

- silhouette history,
- trajectory history,
- SBCA state,
- face/gait score history,
- anomaly history,
- evidence reversal monitoring.

## 7. Silhouette Extraction and Disentanglement

The background subtraction module uses MOG2 foreground segmentation. The detector crop is passed to the subtraction routine to create a binary silhouette.

Morphological opening or closing can remove noise, and the silhouette is resized and aligned for gait processing.

### 7.1 Overlapping-Person Filtering

The system uses YOLO's pixel mask as a filter:

\[
S_f = S_{MOG2} \cap S_{YOLO}
\]

Here, \(S_f\) is the cleaned silhouette. This prevents a neighboring person or object from contaminating the walking sequence.

### 7.2 Occlusion Filtering

An observation is rejected if it has:

- an extreme silhouette aspect ratio,
- low solidity,
- excessive object occupancy.

Rejected silhouettes are not added to the gait sequence.

## 8. Silhouette Shape Score

The Silhouette Shape Score (SSS) is a composite measure of silhouette shape quality and perspective. It combines:

- convex hull convexity,
- compactness,
- head separability,
- leg separation,
- aspect ratio.

The weighted sum is:

\[
SSS = \sum_{i=1}^{5} w_i m_i
\]

where \(w_i\) is the configured weight and \(m_i\) is a normalized silhouette metric.

SSS is used for:

- Zone 2 transition decisions,
- expected approach-trajectory modeling,
- gait quality confidence,
- SBCA evidence,
- anomaly detection.

## 9. Zone Classification

The zone classifier combines:

1. **FQS — Face Quality Score**
2. **BBH — normalized bounding-box height**
3. **SSS — silhouette shape score**

### 9.1 Face Quality Score

Face quality is calculated from:

- MTCNN face detection area,
- face area relative to person crop,
- Laplacian variance as a blur metric.

A possible conceptual form is:

\[
FQS = \alpha A_{face} + \beta V_{Laplace}
\]

where \(A_{face}\) is relative detected face area and \(V_{Laplace}\) is sharpness.

### 9.2 Bounding-Box Height

Bounding-box height is normalized by frame height:

\[
BBH = \frac{y_2-y_1}{H_{frame}}
\]

### 9.3 Three-Zone Policy

- **Zone 1:** high face quality and person height.
- **Zone 2:** medium quality or intermediate size.
- **Zone 3:** low face quality or distant subject.

Night vision adds a configurable FQS offset so that dim frames are not prematurely pushed toward Zone 3.

## 10. Face Recognition

Close and mid-range face recognition uses InsightFace's `buffalo_l` model group. The face crop is converted to a 512-dimensional normalized embedding.

The cosine similarity between query and gallery embeddings is:

\[
s(q,g)=\frac{q^\top g}{\|q\|\|g\|}
\]

Because both vectors are normalized, this becomes the dot product.

An identity is recognized if its highest gallery-template score is at or above the configured threshold. Otherwise the result is `unknown`.

Face recognition is only active in Zones 1 and 2. The gallery is stored as a pickle file containing multiple embeddings per person.

## 11. Liveness Detection

The liveness module estimates whether a face is a real subject or a 2D print/screen replay. It applies Laplacian-variance-based texture analysis.

If variance is below the configured threshold, the face is considered potentially spoofed. Zone 1 spoof detections receive a high-priority alert and prevent normal identity matching.

This is a lightweight anti-spoofing screen, not a replacement for multi-spectral or multi-frame presentation-attack detection.

## 12. Gait Recognition

Gait recognition operates in Zones 2 and 3.

### 12.1 Gait Energy Image

A sequence of binary silhouettes is resized to a canonical \(H \times W\) size and averaged:

\[
GEI(x,y)=\frac{1}{T}\sum_{t=1}^{T}S_t(x,y)
\]

GEI summarizes walking motion across time into a single texture-like image.

The implementation supports a configured `min_sequence_frames` and `target_sequence_frames`.

### 12.2 PCA Projection

The flattened GEI is projected into a PCA feature space:

\[
z=P^\top(x-\mu)
\]

The fitted PCA is combined with gallery enrollment. New samples update PCA and re-project existing gallery entries.

### 12.3 Gallery Matching

The query PCA vector is compared with each resident mean vector using cosine similarity. A match is accepted only above the configured gait threshold.

## 13. Super-Resolution

The system can enhance low-quality face crops using Real-ESRGAN. It activates when FQS is below the configured threshold and the crop is large enough for processing.

If the model is unavailable or enhancement fails, the system uses an image-resize bicubic fallback or retains the original crop.

The intended benefit is an increased usable face area and reduced blur at Zone 2 distances. It does not recover features that are absent from the original frame.

## 14. Night Vision Enhancement

Night mode activates when mean luminance is below a threshold.

The enhancement pipeline is:

1. convert grayscale or IR data to 3-channel BGR,
2. apply CLAHE in CIE-Lab luminance space,
3. optionally denoise,
4. apply gamma correction,
5. increase FQS in the zone classifier.

CLAHE improves local contrast, while gamma correction with \(\gamma<1\) brightens dark pixels. Denoising is configurable because it may reduce real-time throughput.

## 15. Cross-Zone Identity Correlator

CZIC fuses face and gait candidate scores.

For a candidate identity \(i\), the fused score is:

\[
F_i=w_f s^f_i+w_g s^g_i
\]

where \(w_f+w_g=1\).

### 15.1 Dynamic Weights

- **Zone 1:** face 0.9, gait 0.1.
- **Zone 3:** face 0.1, gait 0.9.
- **Zone 2:** weights vary according to FQS and SSS:

\[
w_f=\frac{FQS}{FQS+SSS},\qquad w_g=\frac{SSS}{FQS+SSS}
\]

Zone 2 applies 0.2–0.8 floors to avoid complete modality dependence.

### 15.2 Conflict Detection

CZIC flags conflict when the strongest face identity and strongest gait identity are different and both exceed a confidence threshold. This is important for impersonation detection.

## 16. Open-Set Recognition

Open-set recognition separates known enrolled identities from unknown strangers. It uses:

- a face threshold,
- a gait threshold,
- a borderline uncertain band,
- a cross-modal conflict override.

Possible outputs are:

- `RESIDENT`,
- `UNCERTAIN`,
- `STRANGER`,
- `IMPERSONATOR_RISK`.

## 17. Sequential Biometric Confidence Accumulation

SBCA is the central statistical decision engine.

At frame \(t\), a running log-likelihood ratio is updated:

\[
\Lambda_t=\Lambda_{t-1}+\lambda_t
\]

where \(\lambda_t\) is the weighted evidence contribution of the current frame.

### 17.1 SPRT Thresholds

Let \(\alpha=FSR\) and \(\beta=FAR\). Wald's thresholds are:

\[
A=\log\left(\frac{1-\beta}{\alpha}\right)
\]

\[
B=\log\left(\frac{\beta}{1-\alpha}\right)
\]

The default configuration is:

- \(\alpha=0.05\),
- \(\beta=0.15\).

Therefore:

- \(A\approx2.833\),
- \(B\approx-1.845\).

### 17.2 Decisions

- If \(\Lambda_t\ge A\): **SUPPRESS** as resident.
- If \(\Lambda_t\le B\): **ALERT** as unknown.
- Otherwise: continue accumulating evidence.

This is a sequential test because no fixed number of frames is required. Strong evidence may decide rapidly, while ambiguous evidence extends collection.

### 17.3 Gaussian Likelihood Ratios

For each similarity signal \(x\), the implementation calculates:

\[
\log L=\log f_R(x)-\log f_U(x)
\]

where resident and unknown densities are fitted normal distributions:

\[
f_R(x)=N(\mu_R,\sigma_R^2)
\]

\[
f_U(x)=N(\mu_U,\sigma_U^2)
\]

This log-likelihood ratio is calculated for gait, face, and SSS. FQS trend can add a weighted reward.

### 17.4 Evidence Reversal

The system monitors a contradiction where:

- gait earlier indicates a resident,
- face evidence suddenly indicates unknown.

This raises `evidence_reversal=True` and moves the decision to high-priority alert level.

## 18. Trajectory Anomaly Detection

The SSS trajectory module compares the path of SSS and FQS against expected motion.

### 18.1 Anomaly 1 — Stationary at Distance

Detects little SSS or FQS change for at least the configured stationary frame count. It hardens SBCA rather than raising an immediate alert.

### 18.2 Anomaly 2 — Erratic Approach

Detects high variance in recent SSS changes. The expected approach should be progressively smooth.

### 18.3 Anomaly 3 — Face Obfuscation

Triggers when SSS suggests proximity but FQS remains low for many frames. This may indicate:

- head turned away,
- face hidden,
- face mask or scarf,
- poor low-light conditions,
- incorrect face localization.

### 18.4 Anomaly 4 — Sudden Trajectory Drop

Compares a rising SSS phase with a subsequent rapid drop. It can indicate evasive movement or sudden withdrawal.

### 18.5 Anomaly 5 — Dual Silhouette Blob

Counts connected components in a person mask. Multiple significant blobs can indicate tailgating or overlapping persons.

## 19. Gallery Update and Enrollment

Passive gallery update stores a biometric template only when fusion confidence and minimum CZIC confidence are exceeded.

Enrollment limits templates per person and validates:

- minimum face images,
- minimum gait sequences,
- silhouette completeness,
- walking-speed constraints,
- face quality.

This prevents low-quality observations from gradually replacing reliable gallery samples.

## 20. Night-Vision and Low-Light Method

Night mode uses global luminance rather than only face brightness. The default threshold is 60 on an 0–255 scale.

CLAHE is applied in Lab space so that color chroma is preserved while local luminance contrast is improved. Gamma correction supplies a nonlinear final brightness transformation:

\[
I' = I^{1/\gamma}
\]

for normalized intensity and \(\gamma<1\).

## 21. Live Findings Interface

The interface combines the video view and findings panel. For each track it displays:

- track ID,
- assigned zone,
- person bounding-box height,
- FQS,
- SSS,
- SBCA lambda,
- resident/stranger/status,
- diagnostic reason,
- anomaly status.

The interface supports pause/resume and quit controls.

## 22. Research Evaluation

The evaluation script [evaluate.py](../scripts/evaluate.py) executes ablation conditions, writes JSON metrics, and supports deterministic seeding and pair counts.

### 22.1 Metrics

**False Alert Rate**

\[
FAR=\frac{N_{\text{resident trials incorrectly alerted}}}{N_{\text{resident trials}}}
\]

In the DualGuard report terminology, FAR represents the rate at which resident trials are incorrectly alerted.

**False Suppression Rate**

\[
FSR=\frac{N_{strangers\text{ suppressed}}}{N_{strangers}}
\]

**Frames to Decision**

Median number of frames required for SBCA to cross A or B.

**Evasion Detection Rate**

Fraction of evasive impersonator sequences detected by trajectory anomaly override.

### 22.2 ROC Interpretation

The ROC curve plots false-alert rate against true-suppression rate or true-recognition rate depending on the implementation/report convention. The plot code should be interpreted consistently with the JSON metric definitions.

### 22.3 DET Interpretation

The DET curve plots FAR and FSR on normal-deviation axes. Lower and closer-to-origin operating points indicate better tradeoffs.

### 22.4 Ablation Interpretation

Each condition removes or adds a subsystem:

- C1 to C3 establish modality baselines.
- C4 tests static CZIC fusion.
- C5 tests sequential accumulation.
- C6 tests fusion plus accumulation.
- C7 tests trajectory defense and evidence reversal.

### 22.5 Measured Results

Thresholds are fixed on the calibration half of an md5 identity split for a
target FSR of 0.05 and applied once to the test half. Face scores are
InsightFace ArcFace (`w600k_r50`) cosine similarities; gait scores are PCA-GEI
cosine similarities. Source files: `data/benchmark_summary.json`
(`scripts/run_benchmarks.py`), `output/ablation_results.json`
(`scripts/evaluate.py --seed 42 --pairs 100`) and
`data/throughput_summary.json` (`scripts/benchmark_throughput.py`).

| Benchmark and condition | Rank-1 | AUC | FAR | FSR |
|---|---|---|---|---|
| SCface visible, 1.0 m | 1.000 | 1.000 | 0.000 | 0.048 |
| SCface visible, 2.6 m | 0.997 | 1.000 | 0.000 | 0.050 |
| SCface visible, 4.2 m | 0.831 | 0.974 | 0.083 | 0.047 |
| SCface visible, 2.6 m, Real-ESRGAN | 0.974 | 0.999 | 0.008 | 0.043 |
| SCface visible, 4.2 m, Real-ESRGAN | 0.505 | 0.943 | 0.233 | 0.043 |
| SCface infrared, 1.0 / 2.6 / 4.2 m | 0.977 / 0.808 / 0.269 | 0.999 / 0.986 / 0.797 | 0.007 / 0.076 / 0.556 | 0.043 / 0.047 / 0.039 |
| QMUL-SurvFace verification, faces ≥ 24 px (C1) | – | 0.760 | 0.673 | 0.074 |
| QMUL-SurvFace verification, faces 16–24 px (C2) | – | 0.766 | 0.753 | 0.030 |
| QMUL-SurvFace open-set, 300 gallery ids | 0.168 | 0.567 | 0.913 | 0.054 |
| CASIA-A, 3 views | 0.908 | 0.979 | 0.381 | 0.016 |
| CASIA-B normal / bag / coat | 0.963 / 0.569 / 0.128 | 0.978 / 0.780 / 0.668 | 0.084 / 0.594 / 0.837 | 0.065 / 0.085 / 0.059 |
| CASIA-C (IR, night) normal / fast / slow / bag | 0.997 / 0.889 / 0.879 / 0.408 | 1.000 / 0.993 / 0.997 / 0.927 | 0.000 / 0.043 / 0.012 / 0.401 | 0.042 / 0.047 / 0.041 / 0.047 |
| BUAA-Duke-Gait (C3) | – | 0.764 | 0.554 | 0.051 |

| Ablation | FAR [95% CI] | FSR [95% CI] | Median frames | Notes |
|---|---|---|---|---|
| C4 CZIC fusion | 0.536 [0.49, 0.58] | 0.052 [0.01, 0.09] | – | |
| C5 SBCA, gait only | 0.376 [0.35, 0.40] | 0.608 [0.54, 0.68] | 35 | forced-decision rate 0.642 |
| C6 CZIC + SBCA | 0.364 [0.28, 0.45] | 0.548 [0.50, 0.59] | 16 | forced-decision rate 0.014 |
| C7 full system | 0.416 [0.36, 0.47] | 0.000 [0.00, 0.00] | 16 | evasion detection 1.00 (synthetic trajectories) |

In C5–C7 the impostor is an impersonator whose gait matches a resident, so FSR
is the impersonator suppression rate. C7's zero FSR is an artefact: every
impersonator follows the synthetic evasive trajectory.

Throughput (Intel Core i5-10210U, 15.8 GB, Windows 11, CPU only): mean
4.1 fps on an 848 × 508 clip and 1.3 fps on a 1280 × 720 clip (5th percentile
3.0 and 0.6 fps), against the 15 fps target. With super-resolution disabled
(`--no-sr`, `data/throughput_sr_ablation.json`) the means are 4.2 and 2.2 fps
and the slowest frame on the 720p clip falls from 15.0 s to 1.2 s; the median
barely changes, so Real-ESRGAN causes the stalls but not the overall shortfall.

Reading: face recognition is reliable down to the SCface 4.2 m face size but
not at surveillance face sizes; Real-ESRGAN harms identity; gait works for
normal walking by day and at night but not with coats; SBCA lowers resident
FAR but cannot stop gait-matched impersonators while face evidence is weak.

## 23. Dataset Status

### 23.1 Gait Data

The repository includes:

- `data/BUAA-Duke-Gait/query`
- `data/BUAA-Duke-Gait/train`
- `data/BUAA-Duke-Gait/gallery`
- additional DukeMTMC and gait silhouette directories.

The data loader verified one GEI shape of \(128\times88\) and identified 699 local gait identities.

### 23.2 Face Data

Face results come from real InsightFace ArcFace embeddings of QMUL-SurvFace
(verification pairs and the open-set gallery/mated/unmated protocol) and SCface
(Hugging Face mirror `34data/scface_dataset`). The mirror's file names are
anonymised; subject, camera and distance are recovered from its fixed order
(blocks of 22 images per subject, mugshots 7021–7150 in the same order, crop
heights 224/144/100 px for 1.0/2.6/4.2 m), and the near-perfect 1.0 m rank-1
accuracy confirms the recovered labels.

The simulated 130-identity face-distance model in `FaceDataLoader` is kept only
for `scripts/evaluate.py --source simulated` regression runs and is not used for
any reported result.

### 23.3 Calibration Data

The original SBCA calibration script synthesized Gaussian distributions. It has been converted to require an empirical NPZ score archive containing:

- `resident_gait`,
- `unknown_gait`,
- `resident_face`,
- `unknown_face`,
- `resident_sss`,
- `unknown_sss`.

## 24. Reproducibility Procedure

### 24.1 Install

```bash
pip install -r requirements.txt
```

### 24.2 Run the Unit Suite

```bash
python -m pytest -q
```

### 24.3 Run the Ablation Study

```bash
python scripts/evaluate.py --pairs 100 --seed 42 --output output/ablation_results.json
```

### 24.4 Generate Curves

```bash
python scripts/plot_roc_curves.py
python scripts/plot_lambda_trajectories.py
```

### 24.5 Calibrate from Real Scores

```bash
python scripts/extract_empirical_scores.py
python scripts/calibrate_sbca.py --scores data/empirical_scores.npz
```

### 24.6 Run the Benchmarks

```bash
python scripts/run_benchmarks.py                       # all stages, several hours on a CPU
python scripts/run_benchmarks.py --only casia_c scface # selected stages
python scripts/benchmark_throughput.py --video path/to/clip.mp4 [--no-sr]
```

Embeddings and GEIs are cached in `data/score_cache/`, so reruns are fast.

## 25. Configuration Strategy

`config.yaml` centralizes:

- camera source,
- detection thresholds,
- zone thresholds,
- face threshold,
- gait threshold,
- SBCA targets,
- evidence weights,
- trajectory thresholds,
- night-vision parameters,
- gallery paths,
- output paths.

Scientific experiments should record the full configuration and random seed with each result. Threshold sweeping should never use the test set for tuning.

## 26. Scientific Limitations

1. Walk-up conditions (C5–C7) use measured scores but synthetic SSS/FQS trajectories; no real far-to-near walk-up recordings were evaluated.
2. Gait accuracy collapses with clothing change (CASIA-B coat rank-1 0.128) and degrades with carried bags.
3. Simulated trajectories are useful for algorithm testing but do not replace real CCTV walk-up sequences.
4. Liveness detection using Laplacian variance is vulnerable to replay attacks and low-quality real faces.
5. Open-set recognition is sensitive to dataset shift.
6. CLAHE and gamma enhancement can amplify noise.
7. SORT tracking can fail across long occlusions.
8. The SSS anomaly rules are heuristic and require camera-specific calibration.
9. PCA fitting is sensitive to gallery composition.
10. Camera distance labels are not physical measurements unless calibrated.
11. Multi-person and tailgating scenes require robust crop disentanglement.
12. Real-world alert rates require time-based rather than pair-based evaluation.
13. Real-ESRGAN super-resolution lowers ArcFace accuracy; a face-specific identity-preserving model is needed.
14. Throughput is 1.3–4.1 fps on a laptop CPU, well below the 15 fps target; per-stage timing has not been profiled.
15. Zone classification accuracy has not been measured on independent data with true distances.

## 27. Recommended Evaluation Protocol

To obtain defensible research results:

1. Split identities into disjoint training, calibration, and test groups.
2. Fit PCA and normalization parameters only on training data.
3. Calibrate thresholds on calibration data only.
4. Use the test set once for final reporting.
5. Build genuine pairs from same-identity samples.
6. Build impostor pairs from cross-identity samples.
7. Repeat identity splits and report mean and confidence intervals.
8. Preserve per-track rather than per-pair results.
9. Report ROC, DET, FAR, FSR, decision latency, and computational throughput.
10. Include spoof and evasive-movement subsets.
11. Test day, night, close, mid, far, and occluded conditions separately.
12. Compare C1–C7 with the same test samples.

## 28. Ethical and Privacy Considerations

Face and gait recognition are sensitive biometric technologies. Deployment should include:

- informed authorization,
- purpose limitation,
- minimum necessary retention,
- encrypted biometric gallery storage,
- access controls,
- deletion and opt-out procedures,
- audit logs,
- human review before security action,
- restrictions on secondary use,
- local processing where possible,
- bias and demographic performance assessment.

An automated alert should be treated as a decision-support signal, not as sole evidence of wrongdoing.

## 29. Security Properties

DualGuard is designed to reduce spoofing and evidence contradiction risks through:

- face liveness screening,
- dynamic modality weighting,
- cross-modal conflict detection,
- evidence reversal detection,
- trajectory anomaly detection,
- sequential accumulation,
- gallery update confidence gates,
- occlusion filtering.

However, no composition of such modules provides absolute security.

## 30. Future Extensions

- Replace heuristic liveness detection with a temporal anti-spoof model.
- Replace Real-ESRGAN with an identity-preserving face super-resolution model.
- Add an evaluation-grade DUO dataset partition.
- Add confidence calibration with isotonic or Platt scaling.
- Include uncertainty-aware thresholds.
- Add deep gait representations beyond GEI.
- Replace SORT with a re-identification-aware tracker.
- Add 3D camera calibration for physical distance estimation.
- Implement privacy-preserving gallery encryption.
- Add a formal API and web dashboard.
- Add time-based event logging and audit trail export.
- Profile per-stage latency and benchmark on GPU and edge hardware.
- Add demographic fairness and error-disparity reports.

## 31. Documented Implementation Modules

Primary implementation files:

- [main.py](../main.py)
- [config.yaml](../config.yaml)
- [person detector](../modules/person_detector.py)
- [SORT tracker](../modules/tracker.py)
- [zone classifier](../modules/zone_classifier.py)
- [face recognizer](../modules/face_recogniser.py)
- [gait recognizer](../modules/gait_recogniser.py)
- [CZIC](../modules/czic.py)
- [SBCA](../modules/sbca.py)
- [SSS trajectory detector](../modules/sss_trajectory.py)
- [night vision](../modules/night_vision.py)
- [ablation evaluator](../scripts/evaluate.py)
- [ROC/DET plots](../scripts/plot_roc_curves.py)
- [SBCA calibrator](../scripts/calibrate_sbca.py)
- [empirical score extractor](../scripts/extract_empirical_scores.py)
- [benchmark runner](../scripts/run_benchmarks.py)
- [throughput benchmark](../scripts/benchmark_throughput.py)

## 32. Conclusion

DualGuard is an adaptive multi-modal research pipeline rather than a single classifier. It combines evidence across space and time, changing recognition strategy as a subject approaches the camera. The system's strongest scientific contribution is the fusion of:

- geometric and quality-based zone estimation,
- face and gait biometric channels,
- open-set stranger detection,
- SPRT-based sequential accumulation,
- trajectory anomaly detection,
- liveness and occlusion defenses.

The implementation is suitable for prototyping and academic ablation analysis. All reported recognition figures are now measured on public benchmarks with real embeddings (Section 22.5). The remaining synthetic component is the zone trajectory used in the walk-up conditions, which must be replaced by real walk-up recordings before claims about end-to-end behaviour are made.
