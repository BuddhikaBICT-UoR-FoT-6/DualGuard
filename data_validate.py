"""Validation script for DukeMTMC-VideoReID dataset structure."""
import os
import sys
from pathlib import Path

base = Path("data/DukeMTMC-VideoReID/DukeMTMC-VideoReID")

print("=" * 60)
print("DukeMTMC-VideoReID Dataset Validation")
print("=" * 60)

# Check root structure
print("\n[1] Root contents:")
for item in sorted(base.iterdir()):
    print("   ", item.name, "(dir)" if item.is_dir() else f"({item.stat().st_size} bytes)")

results = {}
for split in ["train", "query", "gallery"]:
    split_path = base / split
    identities = sorted([d for d in split_path.iterdir() if d.is_dir()])

    total_tracklets = 0
    total_frames = 0
    sample_identity = identities[0] if identities else None
    sample_info = {}

    for ident in identities:
        tracklets = [t for t in ident.iterdir() if t.is_dir()]
        total_tracklets += len(tracklets)
        for t in tracklets:
            frames = [f for f in t.iterdir() if f.is_file()]
            total_frames += len(frames)

    # Sample one identity in detail
    if sample_identity:
        tracklets = sorted([t for t in sample_identity.iterdir() if t.is_dir()])
        for t in tracklets[:1]:
            frames = sorted([f for f in t.iterdir() if f.is_file()])
            sample_info = {
                "identity": sample_identity.name,
                "tracklet": t.name,
                "frame_count": len(frames),
                "sample_frame": frames[0].name if frames else None,
                "sample_ext": frames[0].suffix if frames else None,
                "sample_size": frames[0].stat().st_size if frames else 0,
            }

    results[split] = {
        "identities": len(identities),
        "tracklets": total_tracklets,
        "frames": total_frames,
        "sample": sample_info,
    }

print("\n[2] Split statistics:")
print(f"{'Split':<10} {'Identities':>12} {'Tracklets':>12} {'Frames':>12}")
print("-" * 50)
for split, stats in results.items():
    print(f"{split:<10} {stats['identities']:>12,} {stats['tracklets']:>12,} {stats['frames']:>12,}")

print("\n[3] Total across all splits:")
total_ids = sum(s["identities"] for s in results.values())
total_tr  = sum(s["tracklets"]  for s in results.values())
total_fr  = sum(s["frames"]     for s in results.values())
print(f"  Identities : {total_ids:,}")
print(f"  Tracklets  : {total_tr:,}")
print(f"  Frames     : {total_fr:,}")

print("\n[4] Sample frame check (train split):")
s = results["train"]["sample"]
if s:
    print(f"  Identity   : {s['identity']}")
    print(f"  Tracklet   : {s['tracklet']}")
    print(f"  # frames   : {s['frame_count']}")
    print(f"  Sample file: {s['sample_frame']}")
    print(f"  Extension  : {s['sample_ext']}")
    print(f"  File size  : {s['sample_size']:,} bytes")

    # Try opening with OpenCV
    import cv2
    import numpy as np
    from pathlib import Path as P
    sample_path = (base / "train" / s["identity"])
    tracklet = sorted([t for t in sample_path.iterdir() if t.is_dir()])[0]
    frame_files = sorted([f for f in tracklet.iterdir() if f.is_file()])
    img = cv2.imread(str(frame_files[0]))
    if img is not None:
        print(f"  cv2 read   : OK -> shape={img.shape} dtype={img.dtype}")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        print(f"  Grayscale  : OK -> range [{gray.min()}, {gray.max()}]")
        is_color = (img.shape[2] == 3) if img.ndim == 3 else False
        print(f"  Colored    : {is_color} (RGB pedestrian frames, not silhouettes)")
    else:
        print("  cv2 read   : FAILED")

print("\n[5] BUAA-Duke-Gait compatibility assessment:")
print("  Source     : DukeMTMC-VideoReID (CC BY-NC-SA 4.0 license)")
print("  Format     : Colored RGB tracklet frames per identity per camera")
print("  Need       : Binary silhouette extraction (RealGait preprocessing)")
print("  Status     : RAW SOURCE PRESENT — silhouette extraction PENDING")

print("\n[DONE]")
