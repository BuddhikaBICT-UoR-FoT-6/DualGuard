"""
DualGuard — Empirical Score Extractor
=====================================
Replaces the simulated score distributions used during prototyping with
similarity scores measured on real data:

  Face : InsightFace ArcFace (buffalo_l / w600k_r50) embeddings on the
         QMUL-SurvFace verification protocol (5,320 positive + 5,320
         negative pairs). Pairs are binned into DualGuard zones by the
         smaller face height in the pair, a resolution proxy for distance.
  Gait : GEIs from BUAA-Duke-Gait. PCA is fitted on the identity-disjoint
         `train` split only; `query` tracklets are scored against `gallery`
         tracklets (same identity = genuine, different identity = impostor).
  SSS  : Mean per-frame Silhouette Shape Score of each probe tracklet,
         labelled resident/unknown by the pair it was scored in.

Identities are split into disjoint calibration and test groups. The
calibration archive feeds scripts/calibrate_sbca.py; the test archive feeds
scripts/evaluate.py. No identity used to fit thresholds is used to report.

Usage:
    python scripts/extract_empirical_scores.py
    python scripts/extract_empirical_scores.py --max-gait-ids 300 --frames 30
"""
import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

import cv2
import numpy as np
import scipy.io as sio
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.data_loaders import compute_gei
from modules.zone_classifier import ZoneClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SURVFACE_DIR = Path("data/QMUL-SurvFace/Face_Verification_Test_Set")
GAIT_DIR = Path("data/BUAA-Duke-Gait")
CACHE_DIR = Path("data/score_cache")
ARCFACE_PATH = Path.home() / ".insightface" / "models" / "buffalo_l" / "w600k_r50.onnx"

# Face-height bins (px) on the smaller face of each pair, used as a distance
# proxy. SurvFace faces are native low-resolution CCTV crops (median ~20 px),
# so the bins sit near the pair-height terciles; the tallest bin is the
# closest available approximation to Zone 1, not true close-range imagery.
ZONE_BINS = {"dist1": (0, 16), "dist2": (16, 24), "dist3": (24, 10_000)}


def is_calibration_identity(identity, calib_fraction):
    """Deterministic identity-level split so the partition is reproducible."""
    digest = hashlib.md5(str(identity).encode("utf-8")).hexdigest()
    return (int(digest[:8], 16) / 0xFFFFFFFF) < calib_fraction


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


# ---------------------------------------------------------------------------
# Face
# ---------------------------------------------------------------------------

def _pair_names(mat_path, key):
    cells = sio.loadmat(mat_path)[key]
    return [(str(row[0][0]), str(row[1][0])) for row in cells]


def embed_faces(names, cache_path, batch_size=64):
    """Embed SurvFace crops with ArcFace; results are cached by filename."""
    cache = {}
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as data:
            cache = {str(n): (e, int(h)) for n, e, h in zip(data["names"], data["emb"], data["heights"])}
    todo = [n for n in names if n not in cache]
    if todo:
        from insightface.model_zoo import get_model
        model = get_model(str(ARCFACE_PATH), providers=["CPUExecutionProvider"])
        model.prepare(ctx_id=-1)
        logger.info("Embedding %d face crops (%d cached)", len(todo), len(cache))
        for start in range(0, len(todo), batch_size):
            batch = todo[start:start + batch_size]
            imgs, kept = [], []
            for name in batch:
                img = cv2.imread(str(SURVFACE_DIR / "verification_images" / name))
                if img is None:
                    continue
                kept.append((name, img.shape[0]))
                imgs.append(cv2.resize(img, (112, 112), interpolation=cv2.INTER_CUBIC))
            if imgs:
                feats = model.get_feat(imgs)
                for (name, height), feat in zip(kept, feats):
                    cache[name] = (feat / (np.linalg.norm(feat) + 1e-9), height)
            if (start // batch_size) % 20 == 0:
                logger.info("  faces %d/%d", min(start + batch_size, len(todo)), len(todo))
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(cache)
        np.savez_compressed(cache_path, names=np.array(keys),
                            emb=np.stack([cache[k][0] for k in keys]),
                            heights=np.array([cache[k][1] for k in keys]))
    return cache


def face_scores(calib_fraction):
    pos = _pair_names(SURVFACE_DIR / "positive_pairs_names.mat", "positive_pairs_names")
    neg = _pair_names(SURVFACE_DIR / "negative_pairs_names.mat", "negative_pairs_names")
    names = sorted({n for pair in pos + neg for n in pair})
    cache = embed_faces(names, CACHE_DIR / "survface_arcface.npz")

    rows = []  # (label, score, min_height, split)
    for label, pairs in (("resident", pos), ("unknown", neg)):
        for a, b in pairs:
            if a not in cache or b not in cache:
                continue
            in_calib = {is_calibration_identity(n.split("_")[0], calib_fraction) for n in (a, b)}
            if len(in_calib) > 1:
                continue  # pair straddles the identity split
            (ea, ha), (eb, hb) = cache[a], cache[b]
            rows.append((label, cosine(ea, eb), min(ha, hb), "calib" if in_calib.pop() else "test"))
    logger.info("Scored %d split-consistent face pairs", len(rows))

    out = {"calib": {}, "test": {}}
    for split in out:
        sel = [r for r in rows if r[3] == split]
        for label in ("resident", "unknown"):
            out[split]["%s_face" % label] = np.array([r[1] for r in sel if r[0] == label])
            for zone, (lo, hi) in ZONE_BINS.items():
                out[split]["%s_face_%s" % (label, zone)] = np.array(
                    [r[1] for r in sel if r[0] == label and lo <= r[2] < hi])
    return out


# ---------------------------------------------------------------------------
# Gait
# ---------------------------------------------------------------------------

def _first_tracklet(identity_dir):
    tracklets = sorted(d for d in identity_dir.iterdir() if d.is_dir())
    return tracklets[0] if tracklets else None


def _load_frames(tracklet_dir, n_frames):
    files = sorted(tracklet_dir.glob("*.png"))
    if len(files) > n_frames:
        idx = np.linspace(0, len(files) - 1, n_frames).round().astype(int)
        files = [files[i] for i in idx]
    frames = [cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in files]
    return [f for f in frames if f is not None]


def tracklet_features(split, identities, n_frames, zone_clf):
    """Return {identity: (gei_flat, mean_sss)} using an on-disk cache."""
    cache_path = CACHE_DIR / ("gait_%s_f%d.npz" % (split, n_frames))
    cache = {}
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as data:
            cache = {str(i): (g, float(s)) for i, g, s in zip(data["ids"], data["gei"], data["sss"])}
    todo = [i for i in identities if i not in cache]
    if todo:
        logger.info("Building %d %s GEIs (%d cached)", len(todo), split, len(cache))
    for k, identity in enumerate(todo, 1):
        tracklet = _first_tracklet(GAIT_DIR / split / identity)
        frames = _load_frames(tracklet, n_frames) if tracklet else []
        gei = compute_gei(frames) if len(frames) >= 15 else None
        if gei is not None:
            sss = float(np.mean([zone_clf.compute_sss((f > 127).astype(np.uint8) * 255) for f in frames]))
            cache[identity] = (gei.astype(np.float32).ravel(), sss)
        if k % 50 == 0 or k == len(todo):
            logger.info("  %s %d/%d", split, k, len(todo))
            _save_gait_cache(cache_path, cache)
    return {i: cache[i] for i in identities if i in cache}


def _save_gait_cache(path, cache):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted(cache)
    np.savez_compressed(path, ids=np.array(keys),
                        gei=np.stack([cache[k][0] for k in keys]),
                        sss=np.array([cache[k][1] for k in keys]))


def gait_scores(calib_fraction, max_ids, n_frames, pca_components, impostors_per_probe, rng):
    zone_clf = ZoneClassifier()
    train_ids = sorted(d.name for d in (GAIT_DIR / "train").iterdir() if d.is_dir())[:max_ids]
    query_ids = sorted(d.name for d in (GAIT_DIR / "query").iterdir() if d.is_dir())[:max_ids]

    train = tracklet_features("train", train_ids, n_frames, zone_clf)
    pca = PCA(n_components=min(pca_components, len(train) - 1), random_state=0)
    pca.fit(np.stack([v[0] for v in train.values()]))
    logger.info("PCA fitted on %d train GEIs -> %d components (%.1f%% variance)",
                len(train), pca.n_components_, 100 * pca.explained_variance_ratio_.sum())

    query = tracklet_features("query", query_ids, n_frames, zone_clf)
    gallery = tracklet_features("gallery", sorted(query), n_frames, zone_clf)

    def project(feats):
        ids = sorted(feats)
        z = pca.transform(np.stack([feats[i][0] for i in ids]))
        z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-9
        return ids, z

    q_ids, q_z = project(query)
    g_ids, g_z = project(gallery)
    g_index = {i: k for k, i in enumerate(g_ids)}
    sims = q_z @ g_z.T

    out = {split: {"resident_gait": [], "unknown_gait": [], "resident_sss": [], "unknown_sss": []}
           for split in ("calib", "test")}
    for qi, identity in enumerate(q_ids):
        if identity not in g_index:
            continue
        split = "calib" if is_calibration_identity(identity, calib_fraction) else "test"
        sss = query[identity][1]
        out[split]["resident_gait"].append(sims[qi, g_index[identity]])
        out[split]["resident_sss"].append(sss)
        # Impostors come from the same split so calibration never sees test identities
        others = [g for g in g_ids if g != identity and
                  is_calibration_identity(g, calib_fraction) == (split == "calib")]
        for g in rng.choice(others, size=min(impostors_per_probe, len(others)), replace=False):
            out[split]["unknown_gait"].append(sims[qi, g_index[g]])
            out[split]["unknown_sss"].append(sss)
    meta = {"train_geis": len(train), "query_geis": len(query), "gallery_geis": len(gallery),
            "pca_components": int(pca.n_components_),
            "pca_variance": float(pca.explained_variance_ratio_.sum())}
    return {s: {k: np.array(v) for k, v in d.items()} for s, d in out.items()}, meta


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Extract empirical face/gait/SSS scores")
    parser.add_argument("--calib-fraction", type=float, default=0.5)
    parser.add_argument("--max-gait-ids", type=int, default=10_000)
    parser.add_argument("--frames", type=int, default=30, help="Frames sampled per tracklet for the GEI")
    parser.add_argument("--pca-components", type=int, default=128)
    parser.add_argument("--impostors-per-probe", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("data/empirical_scores.npz"))
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    face = face_scores(args.calib_fraction)
    gait, gait_meta = gait_scores(args.calib_fraction, args.max_gait_ids, args.frames,
                                  args.pca_components, args.impostors_per_probe, rng)

    test_path = args.output.with_name(args.output.stem + "_test.npz")
    summary = {"args": {k: str(v) for k, v in vars(args).items()}, "gait": gait_meta, "splits": {}}
    for split, path in (("calib", args.output), ("test", test_path)):
        arrays = {**face[split], **gait[split]}
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)
        summary["splits"][split] = {
            k: {"n": int(v.size), "mean": float(v.mean()) if v.size else None,
                "std": float(v.std()) if v.size else None}
            for k, v in sorted(arrays.items())
        }
        logger.info("Saved %s split -> %s", split, path)

    summary_path = args.output.with_name(args.output.stem + "_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Saved summary -> %s", summary_path)


if __name__ == "__main__":
    main()
