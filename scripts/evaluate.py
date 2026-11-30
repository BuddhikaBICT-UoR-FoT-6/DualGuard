"""
DualGuard — Seven-Condition Ablation Evaluation
===============================================
Runs conditions C1–C7 and writes output/ablation_results.json.

Protocol (``--source empirical``, the default):
  * Scores come from scripts/extract_empirical_scores.py, which measures
    ArcFace similarities on QMUL-SurvFace and PCA-GEI similarities on
    BUAA-Duke-Gait and splits identities into disjoint calibration/test sets.
  * Every operating threshold is fixed on the calibration split at the
    configured target FSR (sbca.target_fsr) and applied once to the test split.
  * C1–C3 are scored on the full test pools with bootstrap 95% CIs.
  * C4–C7 are trial-based and repeated; CIs are t-intervals over repeats.
  * Per-trial scores are stored so plot_roc_curves.py can draw empirical ROCs.

``--source simulated`` reproduces the original prototype distributions.
"""
import json
import logging
import sys
import time
import argparse
import random
from pathlib import Path
from statistics import median

import numpy as np
import yaml
from scipy import stats

sys.path.append(str(Path(__file__).parent.parent))

from modules.sbca import SequentialBiometricConfidenceAccumulator
from modules.sss_trajectory import SSSTrajectoryAnomalyDetector
from modules.czic import CrossZoneIdentityCorrelator
from modules.data_loaders import FaceDataLoader, EmpiricalScoreBank
from modules.trajectory_stitcher import SyntheticTrajectoryStitcher

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

N_PAIRS = 100
RANDOM_SEED = 42
# Score assigned to a trial ended by a trajectory alert override (for ROC ranking)
OVERRIDE_SCORE = -1e3
# Fixed thresholds of the original prototype, used only with --source simulated
SIMULATED_THRESHOLDS = {"C1": 0.50, "C2": 0.50, "C3": 0.60, "C4": 0.55}


def _load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


class SimulatedScoreBank(EmpiricalScoreBank):
    """Prototype Gaussian score pools exposed through the EmpiricalScoreBank API."""

    def __init__(self, rng, n=5000):
        face = FaceDataLoader()
        self.identities = face.identities
        self.rng = rng
        self.pools = {
            "resident_gait": rng.normal(0.75, 0.06, n),
            "unknown_gait": rng.normal(0.28, 0.08, n),
        }
        for dist in ("dist1", "dist2", "dist3"):
            self.pools["resident_face_%s" % dist] = np.array(
                [face.get_face_similarity("a", "a", dist) for _ in range(n)])
            self.pools["unknown_face_%s" % dist] = np.array(
                [face.get_face_similarity("a", "b", dist) for _ in range(n)])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def threshold_at_fsr(impostor_scores, target_fsr):
    """Smallest threshold whose impostor acceptance rate is <= target_fsr."""
    return float(np.quantile(np.asarray(impostor_scores), 1.0 - target_fsr))


def error_rates(genuine, impostor, threshold):
    genuine, impostor = np.asarray(genuine), np.asarray(impostor)
    return float(np.mean(genuine < threshold)), float(np.mean(impostor >= threshold))


def bootstrap_ci(genuine, impostor, threshold, rng, n_boot):
    genuine, impostor = np.asarray(genuine), np.asarray(impostor)
    fars, fsrs = [], []
    for _ in range(n_boot):
        g = rng.choice(genuine, genuine.size)
        i = rng.choice(impostor, impostor.size)
        far, fsr = error_rates(g, i, threshold)
        fars.append(far)
        fsrs.append(fsr)
    return {"FAR": [float(np.percentile(fars, 2.5)), float(np.percentile(fars, 97.5))],
            "FSR": [float(np.percentile(fsrs, 2.5)), float(np.percentile(fsrs, 97.5))]}


def t_interval(values):
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if values.size < 2:
        return None
    half = stats.t.ppf(0.975, values.size - 1) * values.std(ddof=1) / np.sqrt(values.size)
    return [float(max(values.mean() - half, 0.0)), float(min(values.mean() + half, 1.0))]


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------

def run_single_modality(calib, test, modality, distance, target_fsr, rng, n_boot, fixed_threshold=None):
    """C1–C3: one-shot verification on the full test pool."""
    thr = fixed_threshold if fixed_threshold is not None else \
        threshold_at_fsr(calib.pool(modality, False, distance), target_fsr)
    genuine = test.pool(modality, True, distance)
    impostor = test.pool(modality, False, distance)
    far, fsr = error_rates(genuine, impostor, thr)
    return {
        "FAR": far, "FSR": fsr, "FtD": 1, "threshold": thr,
        "genuine_samples": int(genuine.size), "impostor_samples": int(impostor.size),
        "ci95": bootstrap_ci(genuine, impostor, thr, rng, n_boot),
        "scores": {"genuine": genuine.tolist(), "impostor": impostor.tolist()},
    }


def _czic_scores(bank, czic, genuine, n):
    """Zone-2 CZIC fusion; FQS/SSS are identical for both classes to avoid label leakage."""
    out = []
    for _ in range(n):
        face = bank.sample("face", genuine, "dist2")
        gait = bank.sample("gait", genuine)
        _, fused, _, _ = czic.fuse_scores({"c": face}, {"c": gait}, 2, 0.40, 0.60)
        out.append(fused)
    return np.array(out)


def run_czic(calib, test, config, n, target_fsr, fixed_threshold=None):
    czic = CrossZoneIdentityCorrelator(config)
    thr = fixed_threshold if fixed_threshold is not None else \
        threshold_at_fsr(_czic_scores(calib, czic, False, max(n, 2000)), target_fsr)
    genuine = _czic_scores(test, czic, True, n)
    impostor = _czic_scores(test, czic, False, n)
    far, fsr = error_rates(genuine, impostor, thr)
    return {"FAR": far, "FSR": fsr, "FtD": 1, "threshold": thr,
            "scores": {"genuine": genuine.tolist(), "impostor": impostor.tolist()}}


def _run_walkup(stitcher, sbca, traj_det, ids, is_evasive, use_face=True):
    """Run one walk-up; returns (decision, frames, score, caught_by_trajectory, forced)."""
    sbca.reset("t")
    lam, frames = 0.0, 0
    for ev in stitcher.generate_walkup(*ids, is_evasive=is_evasive):
        frames += 1
        if not use_face:
            ev = {k: v for k, v in ev.items() if k != "face_similarity"}
        if traj_det:
            an = traj_det.update("t", ev["sss_value"], ev["fqs_value"], ev["zone"])
            if an and an.alert_override:
                return "ALERT", frames, OVERRIDE_SCORE, True, False
            if an:
                sbca.modify_threshold("t", an.sbca_modifier)
        res = sbca.update("t", ev)
        trajectory = sbca.get_trajectory("t")
        lam = trajectory[-1] if trajectory else lam
        if res:
            return res.decision, res.frames_to_decision, res.lambda_final, False, False
    # Walk-up ended before a threshold crossing: forced decision on the sign of
    # lambda, matching the SBCA max_frames rule.
    return ("SUPPRESS" if lam > 0 else "ALERT"), frames, lam, False, True


def run_sbca(bank, config, n, use_sss=False, include_evasive=False, use_face=True):
    """C5–C7: sequential accumulation over stitched Zone 3→2→1 walk-ups."""
    stitcher = SyntheticTrajectoryStitcher(bank, bank, score_bank=bank)
    sbca = SequentialBiometricConfidenceAccumulator(config)
    fa = fs = caught = by_trajectory = forced = 0
    ftd, genuine, impostor = [], [], []

    for _ in range(n):
        rid = bank.get_random_identity()
        det = SSSTrajectoryAnomalyDetector(config) if use_sss else None
        decision, frames, score, _, was_forced = _run_walkup(
            stitcher, sbca, det, (rid, rid, rid, rid), False, use_face)
        fa += decision == "ALERT"
        forced += was_forced
        ftd.append(frames)
        genuine.append(score)

    for _ in range(n):
        eid = bank.get_random_identity()
        pid = bank.get_random_identity()
        while pid == eid:
            pid = bank.get_random_identity()
        det = SSSTrajectoryAnomalyDetector(config) if use_sss else None
        # Impersonator: matching gait, different face
        decision, frames, score, by_traj, was_forced = _run_walkup(
            stitcher, sbca, det, (eid, eid, eid, pid), include_evasive, use_face)
        fs += decision == "SUPPRESS"
        caught += decision == "ALERT"
        by_trajectory += by_traj
        forced += was_forced
        ftd.append(frames)
        impostor.append(score)

    result = {"FAR": fa / n, "FSR": fs / n, "FtD": float(median(ftd)) if ftd else None,
              "forced_decision_rate": forced / (2 * n),
              "scores": {"genuine": genuine, "impostor": impostor}}
    if include_evasive:
        # Evasive impersonators alerted by any mechanism, and the share caught
        # by the trajectory override alone
        result["evasion_DR"] = caught / n
        result["trajectory_override_rate"] = by_trajectory / n
    return result


# ---------------------------------------------------------------------------

def evaluate_once(calib, test, config, args, rng, simulated):
    target_fsr = config["sbca"]["target_fsr"]
    fixed = SIMULATED_THRESHOLDS if simulated else {}
    results = {}
    print("C1: Zone 1 Face only...", flush=True)
    results["C1_face_close"] = run_single_modality(calib, test, "face", "dist3", target_fsr, rng,
                                                   args.bootstrap, fixed.get("C1"))
    print("C2: Zone 2 Face+SR...", flush=True)
    results["C2_face_sr"] = run_single_modality(calib, test, "face", "dist2", target_fsr, rng,
                                                args.bootstrap, fixed.get("C2"))
    print("C3: Zone 3 Gait only...", flush=True)
    results["C3_gait_only"] = run_single_modality(calib, test, "gait", None, target_fsr, rng,
                                                  args.bootstrap, fixed.get("C3"))
    print("C4: CZIC fusion...", flush=True)
    results["C4_czic_only"] = run_czic(calib, test, config, args.pairs, target_fsr, fixed.get("C4"))
    print("C5: SBCA sequential (gait stream only)...", flush=True)
    results["C5_sbca_only"] = run_sbca(test, config, args.pairs, use_face=False)
    print("C6: CZIC + SBCA...", flush=True)
    results["C6_czic_sbca"] = run_sbca(test, config, args.pairs, use_sss=False)
    print("C7: Full system + SSS defense...", flush=True)
    results["C7_full"] = run_sbca(test, config, args.pairs, use_sss=True, include_evasive=True)
    return results


def main():
    parser = argparse.ArgumentParser(description="Run DualGuard ablation evaluation")
    parser.add_argument("--source", choices=["empirical", "simulated"], default="empirical")
    parser.add_argument("--calib-scores", type=Path, default=Path("data/empirical_scores.npz"))
    parser.add_argument("--test-scores", type=Path, default=Path("data/empirical_scores_test.npz"))
    parser.add_argument("--pairs", type=int, default=N_PAIRS)
    parser.add_argument("--repeats", type=int, default=5, help="Repeats for trial-based conditions C4–C7")
    parser.add_argument("--bootstrap", type=int, default=1000, help="Bootstrap resamples for C1–C3")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--output", type=Path, default=Path("output/ablation_results.json"))
    args = parser.parse_args()

    config = _load_config()
    simulated = args.source == "simulated"
    if not simulated and not (args.calib_scores.exists() and args.test_scores.exists()):
        sys.exit("Empirical score archives not found. Run scripts/extract_empirical_scores.py "
                 "first, or pass --source simulated.")

    t0 = time.time()
    runs = []
    for r in range(args.repeats):
        seed = args.seed + r
        np.random.seed(seed)
        random.seed(seed)
        rng = np.random.default_rng(seed)
        if simulated:
            calib, test = SimulatedScoreBank(rng), SimulatedScoreBank(rng)
        else:
            calib = EmpiricalScoreBank(args.calib_scores, rng=rng)
            test = EmpiricalScoreBank(args.test_scores, rng=rng)
        print("--- repeat %d/%d (seed %d) ---" % (r + 1, args.repeats, seed), flush=True)
        runs.append(evaluate_once(calib, test, config, args, rng, simulated))

    # Aggregate: report the mean over repeats; keep repeat-0 scores for ROC plotting
    results = {}
    for cname, first in runs[0].items():
        merged = dict(first)
        for metric in ("FAR", "FSR", "FtD", "evasion_DR", "trajectory_override_rate",
                       "forced_decision_rate"):
            values = [run[cname].get(metric) for run in runs if run[cname].get(metric) is not None]
            if values:
                merged[metric] = float(np.mean(values))
        if "ci95" not in first:
            merged["ci95"] = {m: t_interval([run[cname].get(m) for run in runs])
                              for m in ("FAR", "FSR", "evasion_DR") if m in first}
        results[cname] = merged

    elapsed = time.time() - t0
    print("\n" + "=" * 78)
    print("  %-16s %16s %16s %8s" % ("Condition", "FAR [95% CI]", "FSR [95% CI]", "FtD"))
    print("-" * 78)

    def fmt(m, key):
        ci = (m.get("ci95") or {}).get(key)
        return "%.3f" % m[key] + (" [%.2f,%.2f]" % tuple(ci) if ci else "")

    for cname, m in results.items():
        dr = "  EvasionDR=%.2f" % m["evasion_DR"] if "evasion_DR" in m else ""
        ftd = "%.1f" % m["FtD"] if m.get("FtD") is not None else "-"
        print("  %-16s %16s %16s %8s%s" % (cname, fmt(m, "FAR"), fmt(m, "FSR"), ftd, dr))
    print("=" * 78)
    print("\nTotal time: %.1fs" % elapsed)

    if simulated:
        face_src = gait_src = "Simulated Gaussian distributions (prototype)"
    else:
        face_src = "QMUL-SurvFace verification pairs, InsightFace ArcFace (w600k_r50), zone = face-height bin"
        gait_src = "BUAA-Duke-Gait query vs gallery, GEI + PCA fitted on disjoint train split"
    payload = {
        "metadata": {
            "source": args.source, "seed": args.seed, "pairs": args.pairs,
            "repeats": args.repeats, "bootstrap": args.bootstrap,
            "target_fsr": config["sbca"]["target_fsr"],
            "face_source": face_src, "gait_source": gait_src,
            "trajectory_source": "Stitched Zone 3->2->1 walk-up; SSS/FQS trajectories remain synthetic",
            "calib_scores": str(args.calib_scores), "test_scores": str(args.test_scores),
        },
        "conditions": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("Saved %s" % args.output)


if __name__ == "__main__":
    main()
