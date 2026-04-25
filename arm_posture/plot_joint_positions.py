import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MultipleLocator, AutoMinorLocator

# ── Style ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":        "DejaVu Sans",
    "font.size":          9,
    "axes.titlesize":     9.5,
    "axes.labelsize":     8.5,
    "xtick.labelsize":    7.5,
    "ytick.labelsize":    7.5,
    "axes.linewidth":     0.8,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "grid.linewidth":     0.4,
    "grid.alpha":         0.45,
    "grid.color":         "#BBBBBB",
    "lines.linewidth":    1.1,
    "figure.dpi":         150,
    "savefig.dpi":        300,
    "legend.framealpha":  0.9,
    "legend.edgecolor":   "#CCCCCC",
    "legend.fontsize":    7.5,
})

# ── Load data ──────────────────────────────────────────────────────────────
df    = pd.read_csv("joint_states.csv")
t     = df["t"].to_numpy()

JOINTS = list(range(1, 8))        # 1 through 7
LABELS = [
    "Joint 1 — Base yaw",
    "Joint 2 — Shoulder pitch",
    "Joint 3 — Forearm roll",
    "Joint 4 — Elbow pitch",
    "Joint 5 — Wrist pitch",
    "Joint 6 — Wrist roll",
    "Joint 7 — Wrist yaw",
]

COL_LEFT  = "#D95F02"   # burnt orange — left arm
COL_RIGHT = "#1B6CA8"   # steel blue   — right arm
COL_HOME  = "#AAAAAA"   # grey dashed  — home reference

# Home positions from LEFT_HOME / RIGHT_HOME in pose_teleop_node.py
LEFT_HOME  = [0.0, -0.35, 0.0, 2.0, 0.0, 0.0, 0.0]
RIGHT_HOME = [0.0,  0.35, 0.0, 2.0, 0.0, 0.0, 0.0]

# ── Figure layout ──────────────────────────────────────────────────────────
fig = plt.figure(figsize=(14, 17))
fig.patch.set_facecolor("#F9F9F9")

# Outer title
fig.text(0.5, 0.985,
         "Joint Positions — Arm Posture Teleoperation Pipeline",
         ha="center", va="top",
         fontsize=14, fontweight="bold", color="#1A1A2E")
fig.text(0.5, 0.973,
         "OpenArm · 7-DOF Bimanual",
         ha="center", va="top",
         fontsize=9, color="#555555")

# Column headers
fig.text(0.26, 0.958, "Left Arm", ha="center", fontsize=11,
         fontweight="bold", color=COL_LEFT)
fig.text(0.73, 0.958, "Right Arm", ha="center", fontsize=11,
         fontweight="bold", color=COL_RIGHT)

gs = gridspec.GridSpec(
    7, 2,
    figure=fig,
    hspace=0.45,
    wspace=0.15,
    top=0.945,
    bottom=0.045,
    left=0.085,
    right=0.97,
)

for ji, (label, lh, rh) in enumerate(zip(LABELS, LEFT_HOME, RIGHT_HOME)):
    jnum = JOINTS[ji]

    for ci, (side, col, home) in enumerate([
        ("left",  COL_LEFT,  lh),
        ("right", COL_RIGHT, rh),
    ]):
        ax = fig.add_subplot(gs[ji, ci])
        jname = f"openarm_{side}_joint{jnum}"
        key   = f"pos_{jname}"

        if key in df.columns:
            y = df[key].to_numpy(dtype=float)

            # Home reference line
            ax.axhline(home, color=COL_HOME, lw=0.9,
                       linestyle="--", zorder=1, label="home")

            # Raw position trace
            ax.plot(t, y, color=col, lw=1.05,
                    solid_capstyle="round", zorder=3)

            # Shade area between position and home
            ax.fill_between(t, y, home,
                            color=col, alpha=0.10, zorder=2)

            # Annotate range
            rng = y.max() - y.min()
            ax.text(0.98, 0.95,
                    f"Δ = {rng:.3f} rad",
                    transform=ax.transAxes,
                    ha="right", va="top",
                    fontsize=6.5, color="#444444",
                    bbox=dict(boxstyle="round,pad=0.2",
                              fc="white", ec="#DDDDDD",
                              alpha=0.85))
        else:
            ax.text(0.5, 0.5, "no data",
                    transform=ax.transAxes,
                    ha="center", va="center",
                    color="#BBBBBB", fontsize=8)

        # Spine styling
        ax.spines["left"].set_color("#BBBBBB")
        ax.spines["bottom"].set_color("#BBBBBB")

        # Grid
        ax.grid(True, which="major", axis="both")
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.grid(True, which="minor", axis="both",
                linewidth=0.2, alpha=0.25, color="#CCCCCC")

        # Labels — only show x-label on bottom row
        if ji == 6:
            ax.set_xlabel("Time  (s)", fontsize=8)

        ax.set_ylabel("(rad)", fontsize=7.5, labelpad=3)

        # Row label (joint name) — left column only
        if ci == 0:
            ax.text(-0.1, 0.5, f"J{jnum}  {label.split('—')[1].strip()}",
                    transform=ax.transAxes,
                    ha="right", va="center",
                    fontsize=8.5, color="#333333",
                    rotation=90, style="italic")

        # Home legend — top-left subplot only
        if ji == 0 and ci == 0:
            ax.legend(loc="upper left", handlelength=1.5, handletextpad=0.5)

        ax.tick_params(which="both", direction="in", length=3)

# ── Save ───────────────────────────────────────────────────────────────────
plt.savefig("joint_positions_7dof.pdf", bbox_inches="tight", facecolor=fig.get_facecolor())
plt.savefig("joint_positions_7dof.png", bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()
print("Saved  joint_positions_7dof.pdf  /  .png")
