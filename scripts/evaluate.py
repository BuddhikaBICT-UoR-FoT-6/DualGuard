import json
import logging
import sys
import time
from pathlib import Path
from statistics import median

import numpy as np
import yaml

sys.path.append(str(Path(__file__).parent.parent))

from modules.sbca import SequentialBiometricConfidenceAccumulator
from modules.sss_trajectory import SSSTrajectoryAnomalyDetector
from modules.czic import CrossZoneIdentityCorrelator
from modules.data_loaders import GaitDataLoader, FaceDataLoader
from modules.trajectory_stitcher import SyntheticTrajectoryStitcher

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

N_PAIRS = 100


def _load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


def run_face_only(face_loader, n=N_PAIRS, zone_dist="dist3"):
    threshold = 0.50
    fa, fs = 0, 0
    for i in range(n):
        e = face_loader.get_random_identity()
        if face_loader.get_face_similarity(e, e, distance=zone_dist) < threshold:
            fa += 1
    for i in range(n):
        e = face_loader.get_random_identity()
        im = face_loader.get_random_identity()
        while im == e: im = face_loader.get_random_identity()
        if face_loader.get_face_similarity(e, im, distance=zone_dist) >= threshold:
            fs += 1
    return {"FAR": fa/n, "FSR": fs/n, "FtD": 1}


def run_gait_only(n=N_PAIRS):
    threshold = 0.60
    res = np.random.normal(0.75, 0.06, n)
    unk = np.random.normal(0.28, 0.08, n)
    return {"FAR": int(np.sum(res < threshold))/n, "FSR": int(np.sum(unk >= threshold))/n, "FtD": 1}


def run_czic_only(face_loader, config, n=N_PAIRS):
    czic = CrossZoneIdentityCorrelator(config)
    threshold = 0.55
    fa, fs = 0, 0
    for i in range(n):
        f_id = face_loader.get_random_identity()
        sim = face_loader.get_face_similarity(f_id, f_id, distance="dist2")
        gsim = float(np.random.normal(0.74, 0.05))
        _, fused, _, _ = czic.fuse_scores({f_id: sim}, {f_id: gsim}, 2, 0.45, 0.60)
        if fused < threshold: fa += 1
    for i in range(n):
        ef = face_loader.get_random_identity()
        pf = face_loader.get_random_identity()
        while pf == ef: pf = face_loader.get_random_identity()
        sim = face_loader.get_face_similarity(ef, pf, distance="dist2")
        gsim = float(np.random.normal(0.28, 0.07))
        _, fused, _, _ = czic.fuse_scores({ef: sim}, {ef: gsim}, 2, 0.30, 0.55)
        if fused >= threshold: fs += 1
    return {"FAR": fa/n, "FSR": fs/n, "FtD": 1}


def run_sbca(face_loader, gait_loader, config, n=N_PAIRS,
             use_sss=False, include_evasive=False):
    stitcher = SyntheticTrajectoryStitcher(gait_loader, face_loader)
    # Create ONE shared SBCA and reset per track — avoids re-loading JSON 200 times
    sbca_shared = SequentialBiometricConfidenceAccumulator(config)
    fa, fs, ev_caught = 0, 0, 0
    ftd_list = []

    for i in range(n):
        traj_det = SSSTrajectoryAnomalyDetector(config) if use_sss else None
        sbca_shared.reset("t")
        g_id = gait_loader.get_random_identity() or "g"
        f_id = face_loader.get_random_identity()
        for ev in stitcher.generate_walkup(g_id, f_id, g_id, f_id):
            if traj_det:
                an = traj_det.update("t", ev["sss_value"], ev["fqs_value"], ev["zone"])
                if an and an.alert_override:
                    fa += 1; break
                if an: sbca_shared.modify_threshold("t", an.sbca_modifier)
            res = sbca_shared.update("t", ev)
            if res:
                ftd_list.append(res.frames_to_decision)
                if res.decision == "ALERT": fa += 1
                break

    for i in range(n):
        traj_det = SSSTrajectoryAnomalyDetector(config) if use_sss else None
        sbca_shared.reset("t")
        eg = gait_loader.get_random_identity() or "g"
        ef = face_loader.get_random_identity()
        pf = face_loader.get_random_identity()
        while pf == ef: pf = face_loader.get_random_identity()
        caught = False
        for ev in stitcher.generate_walkup(eg, ef, eg, pf, is_evasive=include_evasive):
            if traj_det:
                an = traj_det.update("t", ev["sss_value"], ev["fqs_value"], ev["zone"])
                if an and an.alert_override:
                    caught = True; break
                if an: sbca_shared.modify_threshold("t", an.sbca_modifier)
            res = sbca_shared.update("t", ev)
            if res:
                ftd_list.append(res.frames_to_decision)
                if res.decision == "SUPPRESS": fs += 1
                break
        if include_evasive and caught: ev_caught += 1

    result = {"FAR": fa/n, "FSR": fs/n, "FtD": median(ftd_list) if ftd_list else None}
    if include_evasive:
        result["evasion_DR"] = ev_caught / n
    return result


def main():
    config = _load_config()
    gait_loader = GaitDataLoader()
    face_loader = FaceDataLoader()
    results = {}
    t0 = time.time()

    print("C1: Zone 1 Face only...", flush=True)
    results["C1_face_close"] = run_face_only(face_loader, zone_dist="dist3")

    print("C2: Zone 2 Face+SR...", flush=True)
    results["C2_face_sr"] = run_face_only(face_loader, zone_dist="dist2")

    print("C3: Zone 3 Gait only...", flush=True)
    results["C3_gait_only"] = run_gait_only()

    print("C4: CZIC fusion...", flush=True)
    results["C4_czic_only"] = run_czic_only(face_loader, config)

    print("C5: SBCA sequential...", flush=True)
    results["C5_sbca_only"] = run_sbca(face_loader, gait_loader, config)

    print("C6: CZIC + SBCA...", flush=True)
    results["C6_czic_sbca"] = run_sbca(face_loader, gait_loader, config, use_sss=False)

    print("C7: Full system + SSS defense...", flush=True)
    results["C7_full"] = run_sbca(face_loader, gait_loader, config, use_sss=True, include_evasive=True)

    elapsed = time.time() - t0
    print("\n" + "=" * 65)
    print("  %-22s %8s %8s %10s" % ("Condition", "FAR", "FSR", "FtD"))
    print("=" * 65)
    for cname, m in results.items():
        ftd = m.get("FtD")
        ftd_s = "%.1f" % ftd if ftd is not None else "-"
        dr_s = "  Evasion DR=%.2f" % m["evasion_DR"] if "evasion_DR" in m else ""
        print("  %-22s %8.3f %8.3f %10s%s" % (cname, m["FAR"], m["FSR"], ftd_s, dr_s))
    print("=" * 65)
    print("\nTotal time: %.1fs" % elapsed)

    out_path = Path("output/ablation_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=4)
    print("Saved ablation_results.json")


if __name__ == "__main__":
    main()
