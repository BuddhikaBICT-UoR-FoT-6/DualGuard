"""
DualGuard — SBCA Trajectory Visualization
=========================================
Plots the Λ_t (Log-Likelihood Ratio) random walks for simulated
residents vs impersonators to visually demonstrate SPRT divergence.
"""

import math
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Config-like parameters for simulation
TARGET_FSR = 0.05
TARGET_FAR = 0.15

# Calculate exact SPRT Thresholds
A_SUPPRESS = math.log((1.0 - TARGET_FAR) / TARGET_FSR)
B_ALERT = math.log(TARGET_FAR / (1.0 - TARGET_FSR))

def generate_trajectory(is_resident: bool, num_frames: int = 50) -> np.ndarray:
    """
    Simulates a random walk of lambda_t values.
    Residents should have a positive drift.
    Unknowns/Impersonators should have a negative drift.
    """
    if is_resident:
        # Positive drift
        step_mean = 0.4
        step_std = 0.3
    else:
        # Negative drift
        step_mean = -0.3
        step_std = 0.4
        
    steps = np.random.normal(loc=step_mean, scale=step_std, size=num_frames)
    trajectory = np.cumsum(steps)
    return trajectory

def plot_trajectories():
    plt.figure(figsize=(10, 6))
    
    # Plot Thresholds
    plt.axhline(A_SUPPRESS, color='green', linestyle='--', linewidth=2, label=f'Threshold A (Suppress) = {A_SUPPRESS:.2f}')
    plt.axhline(B_ALERT, color='red', linestyle='--', linewidth=2, label=f'Threshold B (Alert) = {B_ALERT:.2f}')
    plt.axhline(0, color='gray', linestyle='-', linewidth=1)
    
    # Generate and plot Residents
    for i in range(5):
        traj = generate_trajectory(is_resident=True)
        # Stop plotting once threshold is crossed
        cross_idx = np.where(traj >= A_SUPPRESS)[0]
        if len(cross_idx) > 0:
            traj = traj[:cross_idx[0]+1]
        plt.plot(traj, color='blue', alpha=0.6, label='Resident' if i == 0 else "")
        
    # Generate and plot Impersonators
    for i in range(5):
        traj = generate_trajectory(is_resident=False)
        # Stop plotting once threshold is crossed
        cross_idx = np.where(traj <= B_ALERT)[0]
        if len(cross_idx) > 0:
            traj = traj[:cross_idx[0]+1]
        plt.plot(traj, color='orange', alpha=0.6, label='Impersonator' if i == 0 else "")
        
    # Generate an evidence reversal impersonator
    # Looks like resident for 15 frames, then drops sharply
    traj_rev = generate_trajectory(is_resident=True, num_frames=15)
    drop_steps = np.random.normal(loc=-1.5, scale=0.2, size=10)
    traj_rev = np.concatenate([traj_rev, traj_rev[-1] + np.cumsum(drop_steps)])
    
    # Stop at B threshold
    cross_idx = np.where(traj_rev <= B_ALERT)[0]
    if len(cross_idx) > 0:
        traj_rev = traj_rev[:cross_idx[0]+1]
    
    plt.plot(traj_rev, color='purple', linewidth=2.5, label='Evasive Impersonator (Reversal)')
    
    plt.title('SBCA SPRT Λ_t Random Walk Divergence')
    plt.xlabel('Frames Processed')
    plt.ylabel('Accumulated Log-Likelihood Ratio (Λ_t)')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    
    out_path = Path('output/sbca_trajectories.png')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved to {out_path}")

if __name__ == "__main__":
    plot_trajectories()
