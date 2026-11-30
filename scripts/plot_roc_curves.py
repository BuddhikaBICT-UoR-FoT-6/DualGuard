"""
DualGuard - ROC and DET Curve Plotter
======================================
Loads output/ablation_results.json and plots:
  1. Empirical ROC curves for all 7 conditions (from stored per-trial scores)
  2. DET (Detection Error Tradeoff) curve
  3. Frames-to-decision histogram
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats as sp_stats
from sklearn.metrics import roc_curve, roc_auc_score

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

RESULTS_PATH = Path("output/ablation_results.json")
OUT_DIR = Path("output")

CONDITION_LABELS = {
    "C1_face_close":  "C1: Face only (Z1)",
    "C2_face_sr":     "C2: Face+SR (Z2)",
    "C3_gait_only":   "C3: Gait only (Z3)",
    "C4_czic_only":   "C4: CZIC fusion",
    "C5_sbca_only":   "C5: SBCA sequential",
    "C6_czic_sbca":   "C6: CZIC + SBCA",
    "C7_full":        "C7: Full system",
}

COLORS = ["#e74c3c", "#e67e22", "#f1c40f", "#2ecc71", "#1abc9c", "#3498db", "#9b59b6"]


def empirical_roc(metrics):
    """
    Empirical ROC from per-trial scores (resident = positive class).
    Returns (fsr_arr, tsr_arr, auc) or None when the condition stored no scores.
    """
    scores = metrics.get("scores") or {}
    genuine = np.asarray(scores.get("genuine", []), dtype=float)
    impostor = np.asarray(scores.get("impostor", []), dtype=float)
    if genuine.size == 0 or impostor.size == 0:
        return None
    y = np.concatenate([np.ones(genuine.size), np.zeros(impostor.size)])
    s = np.concatenate([genuine, impostor])
    fsr_arr, tsr_arr, _ = roc_curve(y, s)
    return fsr_arr, tsr_arr, float(roc_auc_score(y, s))


def _style(ax, fig):
    ax.set_facecolor("#0d1117")
    fig.patch.set_facecolor("#0d1117")
    ax.tick_params(colors="white")
    for sp in ax.spines.values():
        sp.set_color("#444")
    ax.grid(True, alpha=0.15, color="white")


def plot_roc_curves(results):
    fig, ax = plt.subplots(figsize=(9, 7))
    _style(ax, fig)
    ax.plot([0, 1], [0, 1], "w--", linewidth=0.8, alpha=0.4)

    handles = [mpatches.Patch(color="#888", label="Random (AUC=0.50)")]
    for idx, (cname, metrics) in enumerate(results.items()):
        label = CONDITION_LABELS.get(cname, cname)
        color = COLORS[idx % len(COLORS)]
        far, fsr = metrics.get("FAR"), metrics.get("FSR")
        roc = empirical_roc(metrics)
        if roc is not None:
            fsr_arr, tsr_arr, auc = roc
            ax.plot(fsr_arr, tsr_arr, color=color, linewidth=2.0, alpha=0.9)
            label = f"{label}  AUC={auc:.3f}"
        if far is not None and fsr is not None:
            # Operating point chosen on the calibration split
            ax.scatter([fsr], [1 - far], color=color, s=70, zorder=5, marker="D", edgecolors="white")
        handles.append(mpatches.Patch(color=color, label=label))

    ax.set_xlabel("False Suppression Rate (stranger accepted as resident)", color="white", fontsize=11)
    ax.set_ylabel("True Suppression Rate (1 - FAR)", color="white", fontsize=11)
    ax.set_title("DualGuard Empirical ROC — 7-Condition Ablation (test split)",
                 color="white", fontsize=13, fontweight="bold")
    ax.legend(handles=handles, loc="lower right", facecolor="#1a1a2e", labelcolor="white", fontsize=9)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)

    out = OUT_DIR / "roc_curves.png"
    plt.tight_layout()
    plt.savefig(out, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info("ROC plot saved to %s", out)


def plot_det_curve(results):
    """DET curve: FAR vs FSR on normal-deviate axes, swept over each condition's scores."""
    fig, ax = plt.subplots(figsize=(8, 7))
    _style(ax, fig)
    clip = lambda p: np.clip(p, 1e-3, 1 - 1e-3)

    for idx, (cname, metrics) in enumerate(results.items()):
        label = CONDITION_LABELS.get(cname, cname)
        color = COLORS[idx % len(COLORS)]
        roc = empirical_roc(metrics)
        if roc is not None:
            fsr_arr, tsr_arr, _ = roc
            ax.plot(sp_stats.norm.ppf(clip(1 - tsr_arr)), sp_stats.norm.ppf(clip(fsr_arr)),
                    color=color, linewidth=1.8, alpha=0.85)
        far, fsr = metrics.get("FAR"), metrics.get("FSR")
        if far is not None and fsr is not None:
            ax.scatter([sp_stats.norm.ppf(clip(far))], [sp_stats.norm.ppf(clip(fsr))],
                       color=color, s=90, zorder=5, label=label, marker="D", edgecolors="white")

    ticks_p = [0.001, 0.01, 0.05, 0.10, 0.20, 0.50, 0.80]
    tick_locs = [sp_stats.norm.ppf(p) for p in ticks_p]
    tick_labs = [f"{p*100:g}%" for p in ticks_p]
    ax.set_xticks(tick_locs); ax.set_xticklabels(tick_labs, color="white")
    ax.set_yticks(tick_locs); ax.set_yticklabels(tick_labs, color="white")
    ax.set_xlim(tick_locs[0], tick_locs[-1])
    ax.set_ylim(tick_locs[0], tick_locs[-1])

    ax.set_xlabel("False Alert Rate (FAR)", color="white", fontsize=12)
    ax.set_ylabel("False Suppression Rate (FSR)", color="white", fontsize=12)
    ax.set_title("DET Curve — DualGuard Ablation (test split)", color="white", fontsize=12, fontweight="bold")
    ax.legend(facecolor="#1a1a2e", labelcolor="white", fontsize=9)

    out = OUT_DIR / "det_curve.png"
    plt.tight_layout()
    plt.savefig(out, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info("DET plot saved to %s", out)


def plot_ftd_histogram(results):
    """Frames-to-decision bar chart across conditions."""
    conditions = []
    ftd_vals = []
    colors = []
    for idx, (cname, metrics) in enumerate(results.items()):
        ftd = metrics.get("FtD")
        if ftd and ftd > 1:
            conditions.append(CONDITION_LABELS.get(cname, cname))
            ftd_vals.append(ftd)
            colors.append(COLORS[idx % len(COLORS)])

    if not conditions:
        logger.warning("No FtD data to plot.")
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_facecolor("#0d1117")
    fig.patch.set_facecolor("#0d1117")

    bars = ax.barh(conditions, ftd_vals, color=colors, edgecolor="#333", height=0.55)
    for bar, val in zip(bars, ftd_vals):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}", va="center", color="white", fontsize=10)

    ax.set_xlabel("Median Frames to Decision", color="white", fontsize=12)
    ax.set_title("SBCA Decision Speed — Frames to Threshold Crossing", color="white", fontsize=12, fontweight="bold")
    ax.tick_params(colors="white")
    for sp in ax.spines.values():
        sp.set_color("#444")
    ax.grid(True, axis="x", alpha=0.15, color="white")

    out = OUT_DIR / "frames_to_decision_hist.png"
    plt.tight_layout()
    plt.savefig(out, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info("FtD histogram saved to %s", out)


def main():
    if not RESULTS_PATH.exists():
        logger.error("ablation_results.json not found. Run scripts/evaluate.py first.")
        sys.exit(1)

    with open(RESULTS_PATH, encoding="utf-8") as f:
        payload = json.load(f)
    results = payload.get("conditions", payload)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_roc_curves(results)
    plot_det_curve(results)
    plot_ftd_histogram(results)
    print("All plots saved to output/")


if __name__ == "__main__":
    main()
