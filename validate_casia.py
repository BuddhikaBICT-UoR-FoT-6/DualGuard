"""Extract and validate CASIA Gait Dataset B (tar.gz) and C (zip)."""
import tarfile, zipfile, sys
from pathlib import Path
import cv2, numpy as np
from tqdm import tqdm

base_b = Path("data/GaitDatasetB-silh/GaitDatasetB-silh")
base_c = Path("data/GaitDatasetC-silh/GaitDatasetC-silh")

# ---- EXTRACT DATASET B ----
print("=== Extracting CASIA Dataset B (124 tar.gz) ===")
tarballs = sorted(base_b.glob("*.tar.gz"))
for tb in tqdm(tarballs, desc="Dataset B", unit="subj"):
    subject_id = tb.stem  # e.g. '001'
    out_dir = base_b / subject_id
    if out_dir.exists() and any(out_dir.rglob("*.png")):
        continue  # already extracted
    out_dir.mkdir(exist_ok=True)
    with tarfile.open(tb, "r:gz") as tar:
        tar.extractall(path=base_b)

# ---- EXTRACT DATASET C ----
print("\n=== Extracting CASIA Dataset C (153 zip) ===")
zips = sorted(base_c.glob("*.zip"))
for zp in tqdm(zips, desc="Dataset C", unit="subj"):
    subject_id = zp.stem
    out_dir = base_c / subject_id
    if out_dir.exists() and any(out_dir.rglob("*.png")):
        continue
    out_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(zp, "r") as z:
        z.extractall(path=base_c)

# ---- VALIDATE DATASET B ----
print("\n=== Validating CASIA Dataset B ===")
subj_dirs_b = sorted([d for d in base_b.iterdir() if d.is_dir()])
total_seqs_b = 0; total_frames_b = 0; sample_b = None
for subj in subj_dirs_b:
    seqs = sorted([s for s in subj.rglob("*") if s.is_dir() and any(s.glob("*.png"))])
    total_seqs_b += len(seqs)
    for seq in seqs:
        frames = list(seq.glob("*.png"))
        total_frames_b += len(frames)
        if sample_b is None and frames:
            sample_b = sorted(frames)[len(frames)//2]

print(f"  Subjects   : {len(subj_dirs_b)} (expected 124)")
print(f"  Sequences  : {total_seqs_b}")
print(f"  Total frames: {total_frames_b:,}")
if sample_b:
    img = cv2.imread(str(sample_b), cv2.IMREAD_GRAYSCALE)
    if img is not None:
        print(f"  Sample     : {sample_b.name} | shape={img.shape} | binary={set(np.unique(img).tolist()).issubset({0,255})} | fg={((img>127).sum()/img.size*100):.1f}%")

# ---- VALIDATE DATASET C ----
print("\n=== Validating CASIA Dataset C ===")
subj_dirs_c = sorted([d for d in base_c.iterdir() if d.is_dir()])
total_seqs_c = 0; total_frames_c = 0; sample_c = None
for subj in subj_dirs_c:
    seqs = sorted([s for s in subj.rglob("*") if s.is_dir() and any(s.glob("*.png"))])
    total_seqs_c += len(seqs)
    for seq in seqs:
        frames = list(seq.glob("*.png"))
        total_frames_c += len(frames)
        if sample_c is None and frames:
            sample_c = sorted(frames)[len(frames)//2]

print(f"  Subjects   : {len(subj_dirs_c)} (expected 153)")
print(f"  Sequences  : {total_seqs_c}")
print(f"  Total frames: {total_frames_c:,}")
if sample_c:
    img = cv2.imread(str(sample_c), cv2.IMREAD_GRAYSCALE)
    if img is not None:
        print(f"  Sample     : {sample_c.name} | shape={img.shape} | binary={set(np.unique(img).tolist()).issubset({0,255})} | fg={((img>127).sum()/img.size*100):.1f}%")

print("\n=== SUMMARY ===")
print(f"Dataset A: 20 subj | 240 seqs | 19,135 frames  [pre-extracted] ✓")
print(f"Dataset B: {len(subj_dirs_b)} subj | {total_seqs_b} seqs | {total_frames_b:,} frames")
print(f"Dataset C: {len(subj_dirs_c)} subj | {total_seqs_c} seqs | {total_frames_c:,} frames")
print(f"TOTAL gait silhouette frames: {19135 + total_frames_b + total_frames_c:,}")
print("\n[DONE]")
