"""
DualGuard — BUAA-Duke-Gait Silhouette Extraction
=================================================
Converts DukeMTMC-VideoReID RGB tracklet frames into binary person silhouettes
suitable for the GaitRecogniser (Module 6) GEI pipeline.

DukeMTMC-VideoReID stores pre-cropped pedestrian images (not full scene frames),
so MOG2 background subtraction is ineffective here. Instead, this script uses
YOLOv8-seg (instance segmentation) to extract clean binary person masks from
each tracklet frame. This is a self-contained approach with no external preprocessing
codebase dependencies.

Pipeline per frame:
  1. Run YOLOv8-seg on the frame
  2. Take the person-class (class 0) mask with the highest confidence
  3. Resize the binary mask to the canonical GEI size (128 x 88)
  4. Save as a PNG silhouette

Output structure (mirrors DukeMTMC-VideoReID):
  data/BUAA-Duke-Gait/
    train/<identity>/<tracklet>/<frame_idx>.png
    query/<identity>/<tracklet>/<frame_idx>.png
    gallery/<identity>/<tracklet>/<frame_idx>.png

Usage:
  python extract_silhouettes.py [--split train] [--max-identities 10]

References:
  - Jocher, G. et al. (2023). Ultralytics YOLOv8.
  - Han, J., & Bhanu, B. (2006). Individual recognition using gait energy image.
"""

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent
SOURCE_ROOT  = PROJECT_ROOT / "data" / "DukeMTMC-VideoReID" / "DukeMTMC-VideoReID"
OUTPUT_ROOT  = PROJECT_ROOT / "data" / "BUAA-Duke-Gait"

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
SEG_MODEL_NAME    = "yolov8n-seg.pt"   # auto-downloads on first use (~6 MB)
PERSON_CLASS_ID   = 0                  # COCO class 0 = person
CONFIDENCE_THRESH = 0.20               # low threshold because crops are small
TARGET_SIZE       = (128, 88)          # canonical GEI (H, W)
MIN_MASK_FILL     = 0.05               # skip if <5% of pixels are foreground
MIN_FRAMES_SAVED  = 15                 # GEI requires ≥15 frames

# ---------------------------------------------------------------------------
# YOLOv8-seg Singleton
# ---------------------------------------------------------------------------
_model = None

def get_model():
    """Lazy-load YOLOv8-seg model (downloaded once, cached by ultralytics)."""
    global _model
    if _model is None:
        from ultralytics import YOLO
        logger.info("Loading YOLOv8-seg model: %s", SEG_MODEL_NAME)
        _model = YOLO(SEG_MODEL_NAME)
        logger.info("YOLOv8-seg model ready.")
    return _model


# ---------------------------------------------------------------------------
# Frame-level silhouette extraction
# ---------------------------------------------------------------------------

def extract_person_mask(img_bgr: np.ndarray) -> np.ndarray | None:
    """
    Run YOLOv8-seg on a single BGR frame and return the binary person mask,
    or None if no person is detected.

    Parameters
    ----------
    img_bgr : np.ndarray
        Input BGR image.

    Returns
    -------
    np.ndarray or None
        Binary uint8 mask (same H×W as input) with 255 = person, 0 = background.
    """
    model = get_model()
    h, w = img_bgr.shape[:2]

    results = model(
        img_bgr,
        classes=[PERSON_CLASS_ID],
        conf=CONFIDENCE_THRESH,
        verbose=False,
    )

    if not results or results[0].masks is None:
        return None

    masks_data = results[0].masks.data.cpu().numpy()   # (N, H', W')
    confs = results[0].boxes.conf.cpu().numpy()         # (N,)

    if len(confs) == 0:
        return None

    # Take the highest-confidence person mask
    best_idx = int(np.argmax(confs))
    raw_mask = masks_data[best_idx]  # float32 0..1 at model output resolution

    # Resize mask to original frame dimensions
    mask_resized = cv2.resize(raw_mask, (w, h), interpolation=cv2.INTER_LINEAR)
    _, binary = cv2.threshold(mask_resized, 0.5, 255, cv2.THRESH_BINARY)
    return binary.astype(np.uint8)


# ---------------------------------------------------------------------------
# Tracklet-level processing
# ---------------------------------------------------------------------------

def process_tracklet(
    frame_paths: list[Path],
    output_dir: Path,
) -> int:
    """
    Extract and save silhouettes for one tracklet.

    Parameters
    ----------
    frame_paths : list[Path]
        Ordered list of RGB frame paths.
    output_dir : Path
        Destination directory for binary PNG silhouettes.

    Returns
    -------
    int
        Number of valid silhouette frames saved.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for idx, frame_path in enumerate(frame_paths):
        img = cv2.imread(str(frame_path))
        if img is None:
            continue

        mask = extract_person_mask(img)

        if mask is None:
            # No person detected — save blank (contributes 0 to GEI average)
            blank = np.zeros((TARGET_SIZE[0], TARGET_SIZE[1]), dtype=np.uint8)
            cv2.imwrite(str(output_dir / f"{idx:04d}.png"), blank)
            continue

        fill_ratio = (mask > 127).sum() / mask.size
        if fill_ratio < MIN_MASK_FILL:
            continue  # too sparse, skip entirely

        # Crop to bounding box of foreground region
        ys, xs = np.where(mask > 127)
        if len(ys) == 0:
            continue
        y0, y1 = ys.min(), ys.max() + 1
        x0, x1 = xs.min(), xs.max() + 1
        cropped = mask[y0:y1, x0:x1]

        # Resize to canonical GEI dimensions
        resized = cv2.resize(
            cropped,
            (TARGET_SIZE[1], TARGET_SIZE[0]),  # cv2 takes (W, H)
            interpolation=cv2.INTER_LINEAR,
        )
        _, binary = cv2.threshold(resized, 127, 255, cv2.THRESH_BINARY)

        cv2.imwrite(str(output_dir / f"{idx:04d}.png"), binary)
        saved += 1

    return saved


# ---------------------------------------------------------------------------
# Split-level orchestration
# ---------------------------------------------------------------------------

def process_split(
    split: str,
    max_identities: int | None = None,
) -> dict:
    """Process all identities in one dataset split."""
    source_split = SOURCE_ROOT / split
    output_split = OUTPUT_ROOT / split

    identity_dirs = sorted([d for d in source_split.iterdir() if d.is_dir()])
    if max_identities:
        identity_dirs = identity_dirs[:max_identities]

    logger.info("Processing split '%s': %d identities", split, len(identity_dirs))

    stats = {
        "identities": 0,
        "tracklets_processed": 0,
        "tracklets_skipped_short": 0,
        "frames_saved": 0,
    }

    for identity_dir in tqdm(identity_dirs, desc=f"[{split}]", unit="id"):
        person_id = identity_dir.name
        tracklet_dirs = sorted([t for t in identity_dir.iterdir() if t.is_dir()])
        stats["identities"] += 1

        for tracklet_dir in tracklet_dirs:
            frame_paths = sorted(
                [f for f in tracklet_dir.iterdir() if f.suffix.lower() == ".jpg"],
                key=lambda p: p.name,
            )

            if len(frame_paths) < MIN_FRAMES_SAVED:
                stats["tracklets_skipped_short"] += 1
                continue

            output_tracklet = output_split / person_id / tracklet_dir.name
            
            # --- RESUME CHECK ---
            if output_tracklet.exists():
                existing_pngs = list(output_tracklet.glob("*.png"))
                if len(existing_pngs) >= MIN_FRAMES_SAVED:
                    stats["tracklets_processed"] += 1
                    stats["frames_saved"] += len(existing_pngs)
                    continue

            saved = process_tracklet(frame_paths, output_tracklet)

            if saved >= MIN_FRAMES_SAVED:
                stats["tracklets_processed"] += 1
                stats["frames_saved"] += saved
            else:
                stats["tracklets_skipped_short"] += 1
                logger.debug(
                    "Tracklet %s/%s produced only %d valid frames — skipped.",
                    person_id, tracklet_dir.name, saved,
                )

    return stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Extract BUAA-Duke-Gait silhouettes using YOLOv8-seg."
    )
    parser.add_argument(
        "--split",
        choices=["train", "query", "gallery", "all"],
        default="all",
        help="Dataset split to process (default: all).",
    )
    parser.add_argument(
        "--max-identities",
        type=int,
        default=None,
        help="Limit identities per split (for testing).",
    )
    args = parser.parse_args()

    if not SOURCE_ROOT.exists():
        logger.error("DukeMTMC-VideoReID not found at %s", SOURCE_ROOT)
        sys.exit(1)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    logger.info("Source : %s", SOURCE_ROOT)
    logger.info("Output : %s", OUTPUT_ROOT)

    splits = ["train", "query", "gallery"] if args.split == "all" else [args.split]
    overall = {"identities": 0, "tracklets_processed": 0,
               "tracklets_skipped_short": 0, "frames_saved": 0}

    for split in splits:
        stats = process_split(split, args.max_identities)
        for k in overall:
            overall[k] += stats[k]
        logger.info(
            "[%s] %d IDs | %d tracklets | %d frames | %d skipped",
            split, stats["identities"], stats["tracklets_processed"],
            stats["frames_saved"], stats["tracklets_skipped_short"],
        )

    logger.info("=" * 60)
    logger.info("TOTAL: %d IDs | %d tracklets | %d frames | %d skipped",
                overall["identities"], overall["tracklets_processed"],
                overall["frames_saved"], overall["tracklets_skipped_short"])
    logger.info("Output: %s", OUTPUT_ROOT)


if __name__ == "__main__":
    main()
