"""
DualGuard — Public Benchmark Evaluation
=======================================
Scores the face and gait recognisers on every public benchmark available
locally and writes data/benchmark_summary.json.

  SCface        Frontal mugshot gallery vs. surveillance probes from five
                visible cameras at 1.0 m, 2.6 m and 4.2 m, plus the two
                infrared cameras. 4.2 m and 2.6 m probes are also scored after
                Real-ESRGAN x4 super-resolution (the Zone 2 enhancement).
  SurvFace-OSR  QMUL-SurvFace open-set identification: gallery templates of
                N enrolled identities, mated probes (residents) and unmated
                probes (strangers who are not in any gallery).
  CASIA-B       124 subjects, 11 views. PCA fitted on subjects 001-074, tested
                on 075-124. Gallery nm-01..04; probes nm-05/06, bg-01/02,
                cl-01/02, matched within the same view.
  CASIA-C       153 subjects, infrared night video, lateral view. Gallery
                fn00/fn01; probes fn02/fn03 (normal), fq (fast), fs (slow),
                fb (bag).
  CASIA-A       20 subjects, three views. Gallery sequences 1-2, probes 3-4.

Every operating threshold is fixed on an identity-disjoint calibration half at
the configured target FSR and reported once on the test half, matching
scripts/evaluate.py. Rank-1 accuracy is closed-set identification over the
whole test gallery.

The SCface copy used here is the Hugging Face mirror "34data/scface_dataset",
whose filenames are anonymised. Its order is fixed: indices 2731-5590 hold one
22-image block per subject (infrared mugshot, six infrared camera crops,
fifteen visible camera crops) and 7021-7150 the frontal mugshots in the same
subject order. Distance is read from the crop size (224/144/100 px tall =
1.0/2.6/4.2 m). The alignment is checked by the rank-1 accuracy at 1.0 m.

Usage:
    python scripts/run_benchmarks.py                      # all stages
    python scripts/run_benchmarks.py --only scface casia_b
"""
import argparse
import glob
import hashlib
import io
import json
import logging
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import scipy.io as sio
import yaml
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.data_loaders import compute_gei

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("benchmarks")

CACHE = Path("data/score_cache")
ARCFACE = Path.home() / ".insightface" / "models" / "buffalo_l" / "w600k_r50.onnx"
SCFACE_GLOB = "data/hf_cache/datasets/34data___scface_dataset/default/*/*/*.arrow"
SURVFACE = Path("data/QMUL-SurvFace")
CASIA_A = Path("data/GaitDatasetA-silh/GaitDatasetA-silh")
CASIA_B = Path("data/GaitDatasetB-silh/GaitDatasetB-silh")
CASIA_C = Path("data/GaitDatasetC-silh/GaitDatasetC-silh")
GEI_FRAMES = 40
WORKERS = 4
DIST_BY_HEIGHT = {224: "1.0m", 144: "2.6m", 100: "4.2m"}


# ---------------------------------------------------------------------------
# Shared metrics
# ---------------------------------------------------------------------------

def in_calib(identity, fraction=0.5):
    digest = hashlib.md5(str(identity).encode("utf-8")).hexdigest()
    return (int(digest[:8], 16) / 0xFFFFFFFF) < fraction


def operating_point(gen_c, imp_c, gen_t, imp_t, target_fsr):
    """Threshold at target FSR on calibration impostors, applied to the test half."""
    gen_c, imp_c, gen_t, imp_t = map(np.asarray, (gen_c, imp_c, gen_t, imp_t))
    thr = float(np.quantile(imp_c, 1.0 - target_fsr))
    y = np.r_[np.ones(gen_t.size), np.zeros(imp_t.size)]
    s = np.r_[gen_t, imp_t]
    fpr, tpr, _ = roc_curve(y, s)
    eer_idx = np.nanargmin(np.abs(fpr - (1 - tpr)))
    return {
        "threshold": thr,
        "FAR": float(np.mean(gen_t < thr)),        # residents wrongly alerted
        "FSR": float(np.mean(imp_t >= thr)),       # impostors wrongly suppressed
        "AUC": float(roc_auc_score(y, s)),
        "EER": float((fpr[eer_idx] + 1 - tpr[eer_idx]) / 2),
        "n_genuine_test": int(gen_t.size), "n_impostor_test": int(imp_t.size),
        "n_genuine_calib": int(gen_c.size), "n_impostor_calib": int(imp_c.size),
    }


def verification(sim, probe_ids, gallery_ids, target_fsr):
    """sim: probes x gallery subjects. Impostors stay inside the probe's split."""
    gallery_ids = np.asarray(gallery_ids)
    g_split = np.array([in_calib(g) for g in gallery_ids])
    pools = {True: ([], []), False: ([], [])}
    correct = 0
    for row, pid in zip(sim, probe_ids):
        split = in_calib(pid)
        own = gallery_ids == pid
        others = (~own) & (g_split == split)
        pools[split][0].extend(row[own])
        pools[split][1].extend(row[others])
        correct += gallery_ids[int(np.argmax(row))] == pid
    out = operating_point(*pools[True], *pools[False], target_fsr)
    out["rank1"] = float(correct / len(probe_ids))
    out["n_probes"] = int(len(probe_ids))
    return out


def l2n(x):
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


def load_npz(path):
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as d:
        return {str(k): v for k, v in zip(d["keys"], d["vals"])}


def save_npz(path, cache):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted(cache)
    np.savez_compressed(path, keys=np.array(keys), vals=np.stack([cache[k] for k in keys]))


# ---------------------------------------------------------------------------
# Face
# ---------------------------------------------------------------------------

class FaceEmbedder:
    """InsightFace detection + ArcFace; falls back to the resized crop if no face is found."""

    def __init__(self):
        from insightface.app import FaceAnalysis
        self.app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"],
                                providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=-1, det_size=(640, 640))
        self.rec = self.app.models["recognition"]

    def __call__(self, img):
        faces = self.app.get(img)
        if faces:
            f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            return l2n(f.normed_embedding), True
        feat = self.rec.get_feat([cv2.resize(img, (112, 112), interpolation=cv2.INTER_CUBIC)])[0]
        return l2n(feat), False


def scface_images(indices):
    import pyarrow as pa
    out = {}
    for f in sorted(glob.glob(SCFACE_GLOB)):
        with pa.memory_map(f) as src:
            t = pa.ipc.open_stream(src).read_all()
            for name, blob in zip(t.column("filename").to_pylist(), t.column("image").to_pylist()):
                idx = int(re.search(r"(\d+)", name).group(1))
                if idx in indices:
                    out[idx] = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    return out


def scface_layout():
    """Return [(index, subject, kind, distance)] for the mirror's fixed order."""
    items = []
    for s in range(130):
        sid = "%03d" % (s + 1)
        base = 2731 + 22 * s
        items.append((7021 + s, sid, "mugshot", None))
        for k in range(1, 7):
            items.append((base + k, sid, "ir", None))
        for k in range(7, 22):
            items.append((base + k, sid, "visible", None))
    return items


def run_scface(target_fsr, use_sr):
    layout = scface_layout()
    imgs = scface_images({i for i, *_ in layout})
    emb_cache = load_npz(CACHE / "scface_arcface.npz")
    det_cache = load_npz(CACHE / "scface_detected.npz")
    embed = None
    sr = None
    if use_sr:
        from modules.sr_enhancer import SREnhancer
        sr = SREnhancer()

    def get(key, img):
        nonlocal embed
        if key not in emb_cache:
            embed = embed or FaceEmbedder()
            e, ok = embed(img)
            emb_cache[key], det_cache[key] = e, np.array(ok)
        return emb_cache[key], bool(det_cache[key])

    gallery, probes = {}, {}
    t0 = time.time()
    for n, (idx, sid, kind, _) in enumerate(layout, 1):
        img = imgs.get(idx)
        if img is None:
            continue
        dist = None if kind == "mugshot" else DIST_BY_HEIGHT.get(img.shape[0])
        if kind != "mugshot" and dist is None:
            continue
        e, ok = get(str(idx), img)
        if kind == "mugshot":
            gallery[sid] = e
        else:
            probes.setdefault((kind, dist), []).append((sid, e, ok))
            if sr is not None and kind == "visible" and dist in ("2.6m", "4.2m"):
                key = "%d_sr" % idx
                if key not in emb_cache:
                    up = sr.enhance(img, fqs=0.0)
                    e2, ok2 = get(key, up)
                else:
                    e2, ok2 = get(key, None)
                probes.setdefault(("visible_sr", dist), []).append((sid, e2, ok2))
        if n % 200 == 0:
            logger.info("  SCface %d/%d (%.0fs)", n, len(layout), time.time() - t0)
            save_npz(CACHE / "scface_arcface.npz", emb_cache)
            save_npz(CACHE / "scface_detected.npz", det_cache)
    save_npz(CACHE / "scface_arcface.npz", emb_cache)
    save_npz(CACHE / "scface_detected.npz", det_cache)

    g_ids = sorted(gallery)
    G = np.stack([gallery[g] for g in g_ids])
    results = {}
    for (kind, dist), rows in sorted(probes.items()):
        P = np.stack([r[1] for r in rows])
        res = verification(P @ G.T, [r[0] for r in rows], g_ids, target_fsr)
        res["face_detection_rate"] = float(np.mean([r[2] for r in rows]))
        results["%s_%s" % (kind, dist)] = res
        logger.info("SCface %-10s %s rank1=%.3f AUC=%.3f FAR=%.3f FSR=%.3f", kind, dist,
                    res["rank1"], res["AUC"], res["FAR"], res["FSR"])
    return results


def run_survface_osr(target_fsr, n_gallery_ids, n_unmated, seed):
    rng = np.random.default_rng(seed)
    ev = SURVFACE / "Face_Identification_Evaluation"
    ts = SURVFACE / "Face_Identification_Test_Set"

    def pairs(name):
        m = sio.loadmat(ev / ("%s_img_ID_pairs.mat" % name))
        return [str(x[0]) for x in m["%s_set" % name].ravel()], m["%s_ids" % name].ravel().astype(int)

    g_files, g_ids = pairs("gallery")
    m_files, m_ids = pairs("mated_probe")
    chosen = set(rng.choice(np.unique(g_ids), size=n_gallery_ids, replace=False).tolist())
    g_sel = [(f, i) for f, i in zip(g_files, g_ids) if i in chosen]
    m_sel = [(f, i) for f, i in zip(m_files, m_ids) if i in chosen]
    unmated = sorted(p.name for p in (ts / "unmated_probe").glob("*.jpg"))
    u_sel = [unmated[k] for k in rng.choice(len(unmated), size=min(n_unmated, len(unmated)), replace=False)]

    cache = load_npz(CACHE / "survface_osr_arcface.npz")
    todo = [("gallery", f) for f, _ in g_sel] + [("mated_probe", f) for f, _ in m_sel] + \
           [("unmated_probe", f) for f in u_sel]
    todo = [t for t in todo if "%s/%s" % t not in cache]
    if todo:
        from insightface.model_zoo import get_model
        model = get_model(str(ARCFACE), providers=["CPUExecutionProvider"])
        model.prepare(ctx_id=-1)
        logger.info("SurvFace-OSR: embedding %d crops (%d cached)", len(todo), len(cache))
        t0 = time.time()
        for start in range(0, len(todo), 64):
            batch = todo[start:start + 64]
            imgs, keys = [], []
            for sub, f in batch:
                img = cv2.imread(str(ts / sub / f))
                if img is not None:
                    imgs.append(cv2.resize(img, (112, 112), interpolation=cv2.INTER_CUBIC))
                    keys.append("%s/%s" % (sub, f))
            if imgs:
                for k, feat in zip(keys, model.get_feat(imgs)):
                    cache[k] = l2n(feat)
            if (start // 64) % 25 == 0:
                logger.info("  SurvFace-OSR %d/%d (%.0fs)", start + len(batch), len(todo), time.time() - t0)
                save_npz(CACHE / "survface_osr_arcface.npz", cache)
        save_npz(CACHE / "survface_osr_arcface.npz", cache)

    templates = {}
    for f, i in g_sel:
        k = "gallery/%s" % f
        if k in cache:
            templates.setdefault(i, []).append(cache[k])
    t_ids = sorted(templates)
    T = l2n(np.stack([np.mean(templates[i], axis=0) for i in t_ids]))
    t_ids = np.array(t_ids)

    def probe_scores(items, sub):
        keys = [("%s/%s" % (sub, f), i) for f, i in items if "%s/%s" % (sub, f) in cache]
        S = np.stack([cache[k] for k, _ in keys]) @ T.T
        return S.max(1), t_ids[S.argmax(1)], np.array([i for _, i in keys])

    m_max, m_top, m_true = probe_scores(m_sel, "mated_probe")
    # Unmated probes are named <id>_camX_N.jpg, except the unlabelled
    # distractors_N.jpg images; each distractor counts as its own identity.
    u_items = [(f, f.split("_")[0] if f[0].isdigit() else Path(f).stem) for f in u_sel]
    u_max, _, u_true = probe_scores(u_items, "unmated_probe")

    mc = np.array([in_calib(i) for i in m_true])
    uc = np.array([in_calib(i) for i in u_true])
    thr = float(np.quantile(u_max[uc], 1.0 - target_fsr))
    mt, ut = ~mc, ~uc
    y = np.r_[np.ones(mt.sum()), np.zeros(ut.sum())]
    s = np.r_[m_max[mt], u_max[ut]]
    res = {
        "threshold": thr,
        "FAR": float(np.mean(m_max[mt] < thr)),
        "FSR": float(np.mean(u_max[ut] >= thr)),
        "TPIR_at_threshold": float(np.mean((m_top[mt] == m_true[mt]) & (m_max[mt] >= thr))),
        "rank1": float(np.mean(m_top[mt] == m_true[mt])),
        "AUC": float(roc_auc_score(y, s)),
        "gallery_identities": int(len(t_ids)), "gallery_images": int(len(g_sel)),
        "mated_probes_test": int(mt.sum()), "unmated_probes_test": int(ut.sum()),
        "mated_probes_calib": int(mc.sum()), "unmated_probes_calib": int(uc.sum()),
    }
    logger.info("SurvFace-OSR rank1=%.3f AUC=%.3f FAR=%.3f FSR=%.3f", res["rank1"], res["AUC"],
                res["FAR"], res["FSR"])
    return {"open_set": res}


# ---------------------------------------------------------------------------
# Gait
# ---------------------------------------------------------------------------

def normalise_silhouette(mask, size=(128, 88)):
    """Crop to the silhouette, scale to the GEI height, centre on the column centroid."""
    ys, xs = np.nonzero(mask > 127)
    if ys.size < 50:
        return None
    crop = mask[ys.min():ys.max() + 1]
    h, w = crop.shape
    new_w = max(1, int(round(w * size[0] / h)))
    crop = cv2.resize(crop, (new_w, size[0]), interpolation=cv2.INTER_AREA)
    cols = np.nonzero(crop.sum(0))[0]
    cx = int(np.average(np.arange(new_w), weights=crop.sum(0))) if cols.size else new_w // 2
    out = np.zeros(size, dtype=np.uint8)
    half = size[1] // 2
    left = cx - half
    src = crop[:, max(0, left):max(0, left) + size[1]]
    dst_x = max(0, -left)
    out[:, dst_x:dst_x + src.shape[1]] = src[:, :size[1] - dst_x]
    return out


def sequence_gei(seq_dir):
    files = sorted(Path(seq_dir).glob("*.png"))
    if len(files) > GEI_FRAMES:
        files = [files[i] for i in np.linspace(0, len(files) - 1, GEI_FRAMES).round().astype(int)]
    frames = []
    for f in files:
        m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        n = normalise_silhouette(m) if m is not None else None
        if n is not None:
            frames.append(n)
    gei = compute_gei(frames)
    return None if gei is None else gei.astype(np.float32).ravel()


def gei_bank(name, entries):
    """entries: {key: seq_dir}. Returns {key: gei_flat}, cached on disk."""
    path = CACHE / ("gei_%s.npz" % name)
    cache = load_npz(path)
    missing = load_npz(CACHE / ("gei_%s_missing.npz" % name))
    todo = [k for k in entries if k not in cache and k not in missing]
    if todo:
        logger.info("%s: building %d GEIs (%d cached)", name, len(todo), len(cache))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for n, (k, g) in enumerate(zip(todo, pool.map(sequence_gei, [entries[k] for k in todo],
                                                       chunksize=16)), 1):
            if g is None:
                missing[k] = np.array(0)
            else:
                cache[k] = g
            if n % 500 == 0 or n == len(todo):
                logger.info("  %s %d/%d", name, n, len(todo))
                save_npz(path, cache)
                if missing:
                    save_npz(CACHE / ("gei_%s_missing.npz" % name), missing)
    return {k: cache[k] for k in entries if k in cache}


_PCA = {}


def casia_b_bank():
    entries = {}
    for sdir in sorted(p for p in CASIA_B.iterdir() if p.is_dir() and re.fullmatch(r"\d{3}", p.name)):
        for cdir in sorted(sdir.iterdir()):
            if not cdir.is_dir():
                continue
            for vdir in sorted(cdir.iterdir()):
                if vdir.is_dir():
                    entries["%s|%s|%s" % (sdir.name, cdir.name, vdir.name)] = vdir
    return gei_bank("casia_b", entries)


def fitted_pca(bank, n_components):
    if "pca" not in _PCA:
        train = np.stack([v for k, v in bank.items() if int(k.split("|")[0]) <= 74])
        pca = PCA(n_components=n_components, random_state=0).fit(train)
        logger.info("PCA fitted on %d CASIA-B GEIs of subjects 001-074 (%.1f%% variance)",
                    len(train), 100 * pca.explained_variance_ratio_.sum())
        _PCA["pca"] = pca
    return _PCA["pca"]


def project(pca, vecs):
    return l2n(pca.transform(np.stack(vecs)))


def gait_protocol(bank, pca, gallery_keys, probe_keys, target_fsr):
    """gallery_keys / probe_keys: {group: [(subject, key)]}; matching happens inside a group."""
    gen = {True: [], False: []}
    imp = {True: [], False: []}
    correct = total = 0
    for group in probe_keys:
        gal = {}
        for sid, k in gallery_keys.get(group, []):
            if k in bank:
                gal.setdefault(sid, []).append(bank[k])
        probes = [(sid, bank[k]) for sid, k in probe_keys[group] if k in bank and sid in gal]
        if not gal or not probes:
            continue
        g_ids = sorted(gal)
        G = l2n(np.stack([project(pca, gal[s]).mean(0) for s in g_ids]))
        P = project(pca, [v for _, v in probes])
        S = P @ G.T
        g_arr = np.array(g_ids)
        g_split = np.array([in_calib(g) for g in g_ids])
        for row, (sid, _) in zip(S, probes):
            split = in_calib(sid)
            own = g_arr == sid
            gen[split].extend(row[own])
            imp[split].extend(row[(~own) & (g_split == split)])
            correct += g_arr[int(np.argmax(row))] == sid
            total += 1
    out = operating_point(gen[True], imp[True], gen[False], imp[False], target_fsr)
    out["rank1"] = float(correct / total)
    out["n_probes"] = int(total)
    return out


def run_casia_b(target_fsr, n_components):
    bank = casia_b_bank()
    pca = fitted_pca(bank, n_components)
    test = sorted({k.split("|")[0] for k in bank if int(k.split("|")[0]) > 74})
    views = sorted({k.split("|")[2] for k in bank})
    gallery = {v: [(s, "%s|nm-0%d|%s" % (s, i, v)) for s in test for i in (1, 2, 3, 4)] for v in views}
    results = {}
    for cond, seqs in (("NM", ("nm-05", "nm-06")), ("BG", ("bg-01", "bg-02")), ("CL", ("cl-01", "cl-02"))):
        probes = {v: [(s, "%s|%s|%s" % (s, q, v)) for s in test for q in seqs] for v in views}
        results[cond] = gait_protocol(bank, pca, gallery, probes, target_fsr)
        results[cond + "_view000"] = gait_protocol(bank, pca, {"000": gallery["000"]},
                                                   {"000": probes["000"]}, target_fsr)
        logger.info("CASIA-B %s rank1=%.3f AUC=%.3f FAR=%.3f FSR=%.3f (0 deg rank1=%.3f)", cond,
                    results[cond]["rank1"], results[cond]["AUC"], results[cond]["FAR"],
                    results[cond]["FSR"], results[cond + "_view000"]["rank1"])
    return results


def run_casia_c(target_fsr, n_components):
    pca = fitted_pca(casia_b_bank(), n_components)
    entries = {}
    for sdir in sorted(p for p in CASIA_C.iterdir() if p.is_dir()):
        for q in sorted(sdir.iterdir()):
            if q.is_dir():
                entries["%s|%s" % (sdir.name, q.name)] = q
    bank = gei_bank("casia_c", entries)
    subjects = sorted({k.split("|")[0] for k in bank})
    gallery = {"all": [(s, "%s|%s" % (s, q)) for s in subjects for q in ("fn00", "fn01")]}
    results = {}
    for cond, seqs in (("normal", ("fn02", "fn03")), ("fast", ("fq00", "fq01")),
                       ("slow", ("fs00", "fs01")), ("bag", ("fb00", "fb01"))):
        probes = {"all": [(s, "%s|%s" % (s, q)) for s in subjects for q in seqs]}
        results[cond] = gait_protocol(bank, pca, gallery, probes, target_fsr)
        logger.info("CASIA-C %-6s rank1=%.3f AUC=%.3f FAR=%.3f FSR=%.3f", cond, results[cond]["rank1"],
                    results[cond]["AUC"], results[cond]["FAR"], results[cond]["FSR"])
    return results


def run_casia_a(target_fsr, n_components):
    pca = fitted_pca(casia_b_bank(), n_components)
    entries = {}
    for sdir in sorted(p for p in CASIA_A.iterdir() if p.is_dir()):
        for q in sorted(sdir.iterdir()):
            if q.is_dir():
                entries["%s|%s" % (sdir.name, q.name)] = q
    bank = gei_bank("casia_a", entries)
    subjects = sorted({k.split("|")[0] for k in bank})
    views = sorted({k.split("|")[1].split("_")[0] for k in bank})
    gallery = {v: [(s, "%s|%s_%d" % (s, v, i)) for s in subjects for i in (1, 2)] for v in views}
    probes = {v: [(s, "%s|%s_%d" % (s, v, i)) for s in subjects for i in (3, 4)] for v in views}
    res = gait_protocol(bank, pca, gallery, probes, target_fsr)
    logger.info("CASIA-A rank1=%.3f AUC=%.3f FAR=%.3f FSR=%.3f", res["rank1"], res["AUC"],
                res["FAR"], res["FSR"])
    return {"all_views": res}


# ---------------------------------------------------------------------------

def main():
    stages = ["casia_b", "casia_c", "casia_a", "scface", "survface_osr"]
    ap = argparse.ArgumentParser(description="Evaluate DualGuard recognisers on public benchmarks")
    ap.add_argument("--only", nargs="+", choices=stages, default=stages)
    ap.add_argument("--no-sr", action="store_true", help="Skip Real-ESRGAN on SCface probes")
    ap.add_argument("--osr-gallery-ids", type=int, default=300)
    ap.add_argument("--osr-unmated", type=int, default=3000)
    ap.add_argument("--pca-components", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=Path, default=Path("data/benchmark_summary.json"))
    args = ap.parse_args()

    with open("config.yaml", "r") as f:
        target_fsr = yaml.safe_load(f)["sbca"]["target_fsr"]

    summary = json.loads(args.output.read_text()) if args.output.exists() else {}
    summary["metadata"] = {"target_fsr": target_fsr, "seed": args.seed, "gei_frames": GEI_FRAMES,
                           "pca_components": args.pca_components,
                           "osr_gallery_ids": args.osr_gallery_ids, "osr_unmated": args.osr_unmated,
                           "split": "md5 identity hash, 50% calibration / 50% test"}
    runners = {
        "casia_b": lambda: run_casia_b(target_fsr, args.pca_components),
        "casia_c": lambda: run_casia_c(target_fsr, args.pca_components),
        "casia_a": lambda: run_casia_a(target_fsr, args.pca_components),
        "scface": lambda: run_scface(target_fsr, not args.no_sr),
        "survface_osr": lambda: run_survface_osr(target_fsr, args.osr_gallery_ids, args.osr_unmated, args.seed),
    }
    for stage in args.only:
        t0 = time.time()
        logger.info("=== %s ===", stage)
        summary[stage] = runners[stage]()
        summary[stage + "_seconds"] = round(time.time() - t0, 1)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2))
        logger.info("Saved %s after %s", args.output, stage)


if __name__ == "__main__":
    main()
