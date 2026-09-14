import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

TARGET_FSR = 0.05
TARGET_FAR = 0.15
A_SUPPRESS = math.log((1.0 - TARGET_FAR) / TARGET_FSR)
B_ALERT    = math.log(TARGET_FAR / (1.0 - TARGET_FSR))
OUT_DIR = Path("output")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DARK_BG = "#0d1117"
GREEN   = "#2ea043"
RED     = "#f85149"
BLUE    = "#58a6ff"
ORANGE  = "#e3b341"
PURPLE  = "#bc8cff"
MUTED   = "#8b949e"


def _style(ax, title):
    ax.set_facecolor(DARK_BG)
    ax.tick_params(colors=MUTED)
    for sp in ax.spines.values():
        sp.set_color("#30363d")
    ax.grid(True, color="#21262d", linewidth=0.8)
    ax.set_title(title, color="white", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Frames Processed", color=MUTED, fontsize=10)
    ax.set_ylabel("Accumulated Lambda (Λ_t)", color=MUTED, fontsize=10)


def _shade_zones(ax, total=60):
    z3 = int(total * 0.40)
    z2 = int(total * 0.70)
    ax.axvspan(0,   z3,    alpha=0.07, color="#3498db")
    ax.axvspan(z3,  z2,    alpha=0.07, color="#e67e22")
    ax.axvspan(z2,  total, alpha=0.07, color="#2ecc71")
    ax.text(z3/2,        A_SUPPRESS*0.85, "Z3", color="#3498db", fontsize=8, ha="center", alpha=0.8)
    ax.text((z3+z2)/2,   A_SUPPRESS*0.85, "Z2", color="#e67e22", fontsize=8, ha="center", alpha=0.8)
    ax.text((z2+total)/2,A_SUPPRESS*0.85, "Z1", color="#2ecc71", fontsize=8, ha="center", alpha=0.8)


def _thresh(ax):
    ax.axhline(A_SUPPRESS, color=GREEN, linestyle="--", linewidth=1.8,
               label="Suppress A=%.2f" % A_SUPPRESS)
    ax.axhline(B_ALERT,    color=RED,   linestyle="--", linewidth=1.8,
               label="Alert B=%.2f" % B_ALERT)
    ax.axhline(0, color=MUTED, linestyle="-", linewidth=0.6, alpha=0.5)


def gen(is_resident, n=60):
    mu = 0.38 if is_resident else -0.28
    sd = 0.32 if is_resident else 0.38
    return np.cumsum(np.random.normal(mu, sd, n))


def trunc(traj, hi=None, lo=None):
    for i, v in enumerate(traj):
        if hi is not None and v >= hi: return traj[:i+1], i
        if lo is not None and v <= lo: return traj[:i+1], i
    return traj, len(traj)-1


def plot_main():
    np.random.seed(42)
    fig, ax = plt.subplots(figsize=(11, 6))
    fig.patch.set_facecolor(DARK_BG)
    _style(ax, "SBCA SPRT Lambda Random Walk — Resident vs Impersonator Divergence")
    _shade_zones(ax, 80)
    _thresh(ax)
    for i in range(6):
        t, c = trunc(gen(True, 80), hi=A_SUPPRESS)
        ax.plot(t, color=BLUE, alpha=0.55, linewidth=1.8, label="Resident" if i==0 else "")
        ax.axvline(c, color=BLUE, linewidth=0.5, alpha=0.25, linestyle=":")
    for i in range(6):
        t, c = trunc(gen(False, 80), lo=B_ALERT)
        ax.plot(t, color=ORANGE, alpha=0.55, linewidth=1.8, label="Impersonator" if i==0 else "")
        ax.axvline(c, color=ORANGE, linewidth=0.5, alpha=0.25, linestyle=":")
    patches = [
        mpatches.Patch(color=BLUE,   label="Resident (SUPPRESS trajectory)"),
        mpatches.Patch(color=ORANGE, label="Impersonator (ALERT trajectory)"),
        mpatches.Patch(color=GREEN,  label="Suppress A = %.2f" % A_SUPPRESS),
        mpatches.Patch(color=RED,    label="Alert B = %.2f" % B_ALERT),
        mpatches.Patch(color="#3498db", alpha=0.4, label="Zone 3 phase"),
        mpatches.Patch(color="#e67e22", alpha=0.4, label="Zone 2 phase"),
        mpatches.Patch(color="#2ecc71", alpha=0.4, label="Zone 1 phase"),
    ]
    ax.legend(handles=patches, loc="upper left", facecolor="#161b22", labelcolor="white", fontsize=8)
    ax.set_xlim(0, 80)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "sbca_trajectories.png", dpi=200, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print("Saved sbca_trajectories.png")


def plot_reversal():
    np.random.seed(7)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor(DARK_BG)

    _style(ax1, "Standard Impersonator — Consistent Rejection")
    _shade_zones(ax1, 60)
    _thresh(ax1)
    for _ in range(4):
        t, _ = trunc(gen(False, 60), lo=B_ALERT)
        ax1.plot(t, color=ORANGE, alpha=0.75, linewidth=2)
    ax1.set_xlim(0, 60)

    _style(ax2, "Evidence Reversal Trap — Gait Match then Face Fails")
    _shade_zones(ax2, 60)
    _thresh(ax2)
    for i in range(3):
        resident_phase = gen(True, 18)
        drop = resident_phase[-1] + np.cumsum(np.random.normal(-1.6, 0.25, 25))
        full = np.concatenate([resident_phase, drop])
        full, c = trunc(full, lo=B_ALERT)
        ax2.plot(full, color=PURPLE, linewidth=2.4, alpha=0.85,
                 label="Evasive Impersonator" if i==0 else "")
        ax2.axvline(18, color="white", linewidth=0.8, linestyle="--", alpha=0.35)
    ax2.text(9,  A_SUPPRESS*0.75, "Gait\nMatches", color="#3498db", fontsize=9, ha="center")
    ax2.text(32, B_ALERT*1.4,    "Face Fails\n→ ALERT",  color=RED,     fontsize=9, ha="center")
    ax2.set_xlim(0, 60)
    ax2.legend(facecolor="#161b22", labelcolor="white", fontsize=9)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "sbca_evidence_reversal.png", dpi=200, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print("Saved sbca_evidence_reversal.png")


if __name__ == "__main__":
    plot_main()
    plot_reversal()
    print("All trajectory plots done.")
