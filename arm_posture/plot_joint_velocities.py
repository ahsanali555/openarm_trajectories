'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import AutoMinorLocator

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
    "lines.linewidth":    1.0,
    "figure.dpi":         150,
    "savefig.dpi":        300,
    "legend.framealpha":  0.9,
    "legend.edgecolor":   "#CCCCCC",
    "legend.fontsize":    7.5,
})

# ── Load data ──────────────────────────────────────────────────────────────
df = pd.read_csv("joint_states.csv")
t  = df["t"].to_numpy()

# Velocity columns are computed by extract_joints.py via np.gradient(pos, t).
# If missing, compute them here (acceleration is not needed).
pos_cols = [c for c in df.columns if c.startswith("pos_")]
for pc in pos_cols:
    jname = pc[4:]
    vc = f"vel_{jname}"
    if vc not in df.columns:
        df[vc] = np.gradient(df[pc].to_numpy(dtype=float), t)

JOINTS = list(range(1, 8))
LABELS = [
    "Joint 1 — Base yaw",
    "Joint 2 — Shoulder pitch",
    "Joint 3 — Forearm roll",
    "Joint 4 — Elbow pitch",
    "Joint 5 — Wrist pitch",
    "Joint 6 — Wrist roll",
    "Joint 7 — Wrist yaw",
]

COL_LEFT  = "#D95F02"   # burnt orange
COL_RIGHT = "#1B6CA8"   # steel blue

# ── Figure layout ─────────────────────────────────────────────────────────
# 7 joints × 2 sides (left velocity, right velocity)
fig = plt.figure(figsize=(10, 20))
fig.patch.set_facecolor("#F9F9F9")

fig.text(0.5, 0.987,
         "Joint Velocities — Arm Posture Teleoperation Pipeline",
         ha="center", va="top",
         fontsize=14, fontweight="bold", color="#1A1A2E")
fig.text(0.5, 0.975,
         "OpenArm · 7-DOF Bimanual",
         ha="center", va="top",
         fontsize=9, color="#555555")

# Column group headers – only two columns: left arm, right arm
for x, lbl in [(0.3, "Left arm"), (0.75, "Right arm")]:
    fig.text(x, 0.962, lbl, ha="center", fontsize=9.5,
             fontweight="bold",
             color=COL_LEFT if "Left" in lbl else COL_RIGHT)

fig.text(0.5, 0.969, "Velocity  (rad/s)",
         ha="center", fontsize=10, fontweight="bold", color="#333333")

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

for ji, label in enumerate(LABELS):
    jnum = JOINTS[ji]

    # Only velocity subplots: left vel, right vel
    subplots = [
        (0, "left",  COL_LEFT,  "rad/s"),
        (1, "right", COL_RIGHT, "rad/s"),
    ]

    for ci, (col_idx, side, col, unit) in enumerate(subplots):
        ax    = fig.add_subplot(gs[ji, col_idx])
        jname = f"openarm_{side}_joint{jnum}"
        key   = f"vel_{jname}"

        if key in df.columns:
            y = df[key].to_numpy(dtype=float)

            ax.axhline(0, color="#AAAAAA", lw=0.8, linestyle="--", zorder=1)

            # Fill positive / negative halves with different alpha
            ax.fill_between(t, y, 0,
                            where=(y >= 0), color=col, alpha=0.18, zorder=2)
            ax.fill_between(t, y, 0,
                            where=(y < 0),  color=col, alpha=0.08, zorder=2)

            ax.plot(t, y, color=col, lw=0.95,
                    solid_capstyle="round", zorder=3)

            # Peak annotation
            peak = np.max(np.abs(y))
            ax.text(0.98, 0.97,
                    f"peak |{peak:.3f}|",
                    transform=ax.transAxes,
                    ha="right", va="top",
                    fontsize=6, color="#555555",
                    bbox=dict(boxstyle="round,pad=0.18",
                              fc="white", ec="#DDDDDD",
                              alpha=0.85))
        else:
            ax.text(0.5, 0.5, "no data",
                    transform=ax.transAxes,
                    ha="center", va="center",
                    color="#BBBBBB", fontsize=8)

        # Spine / grid styling
        ax.spines["left"].set_color("#BBBBBB")
        ax.spines["bottom"].set_color("#BBBBBB")
        ax.grid(True, which="major")
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.grid(True, which="minor", linewidth=0.2, alpha=0.25, color="#CCCCCC")
        ax.tick_params(which="both", direction="in", length=3)

        # Y-axis label only on leftmost column
        if col_idx == 0:
            ax.set_ylabel(unit, fontsize=7.5, labelpad=2)

        # X-axis label only on bottom row
        if ji == 6:
            ax.set_xlabel("Time  (s)", fontsize=8)

        # Row joint label on far-left column
        if col_idx == 0:
            jlbl = label.split("—")[1].strip()
            ax.text(-0.1, 0.5,
                    f"J{jnum}  {jlbl}",
                    transform=ax.transAxes,
                    ha="right", va="center",
                    fontsize=7, color="#333333",
                    rotation=90, style="italic")

# ── Save ───────────────────────────────────────────────────────────────────
plt.savefig("joint_velocities_7dof.pdf", bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.savefig("joint_velocities_7dof.png", bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.show()
print("Saved  joint_velocities_7dof.pdf  /  .png")
'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import AutoMinorLocator

# ── Style (identical to positions script) ──────────────────────────────────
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
    "lines.linewidth":    1.1,          # matches positions: 1.05 → use 1.1
    "figure.dpi":         150,
    "savefig.dpi":        300,
    "legend.framealpha":  0.9,
    "legend.edgecolor":   "#CCCCCC",
    "legend.fontsize":    7.5,
})

# ── Load data ──────────────────────────────────────────────────────────────
df = pd.read_csv("joint_states.csv")
t  = df["t"].to_numpy()

# Velocity columns are computed by extract_joints.py via np.gradient(pos, t).
# If missing, compute them here.
pos_cols = [c for c in df.columns if c.startswith("pos_")]
for pc in pos_cols:
    jname = pc[4:]
    vc = f"vel_{jname}"
    if vc not in df.columns:
        df[vc] = np.gradient(df[pc].to_numpy(dtype=float), t)

JOINTS = list(range(1, 8))
LABELS = [
    "Joint 1 — Base yaw",
    "Joint 2 — Shoulder pitch",
    "Joint 3 — Forearm roll",
    "Joint 4 — Elbow pitch",
    "Joint 5 — Wrist pitch",
    "Joint 6 — Wrist roll",
    "Joint 7 — Wrist yaw",
]

COL_LEFT  = "#D95F02"   # burnt orange
COL_RIGHT = "#1B6CA8"   # steel blue
COL_ZERO  = "#AAAAAA"   # grey dashed – zero reference

# ── Figure layout (identical to positions script) ──────────────────────────
fig = plt.figure(figsize=(14, 17))       # same width, height as positions
fig.patch.set_facecolor("#F9F9F9")

# Outer title
fig.text(0.5, 0.985,
         "Joint Velocities — Arm Posture Teleoperation Pipeline",
         ha="center", va="top",
         fontsize=14, fontweight="bold", color="#1A1A2E")
fig.text(0.5, 0.973,
         "OpenArm · 7-DOF Bimanual",
         ha="center", va="top",
         fontsize=9, color="#555555")

# Column headers (exactly as in positions script)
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

for ji, label in enumerate(LABELS):
    jnum = JOINTS[ji]

    for ci, (side, col) in enumerate([("left", COL_LEFT), ("right", COL_RIGHT)]):
        ax = fig.add_subplot(gs[ji, ci])
        jname = f"openarm_{side}_joint{jnum}"
        key   = f"vel_{jname}"

        if key in df.columns:
            y = df[key].to_numpy(dtype=float)

            # Zero reference line
            ax.axhline(0, color=COL_ZERO, lw=0.9,
                       linestyle="--", zorder=1, label="zero")

            # Fill positive / negative halves with different alpha
            ax.fill_between(t, y, 0,
                            where=(y >= 0), color=col, alpha=0.18, zorder=2)
            ax.fill_between(t, y, 0,
                            where=(y < 0),  color=col, alpha=0.08, zorder=2)

            # Velocity trace
            ax.plot(t, y, color=col, lw=1.05,
                    solid_capstyle="round", zorder=3)

            # Peak annotation (similar to positions' range annotation)
            peak = np.max(np.abs(y))
            ax.text(0.98, 0.95,
                    f"peak |{peak:.3f}|",
                    transform=ax.transAxes,
                    ha="right", va="top",
                    fontsize=6.5,
                    color="#444444",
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

        # Grid (identical to positions)
        ax.grid(True, which="major", axis="both")
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.grid(True, which="minor", axis="both",
                linewidth=0.2, alpha=0.25, color="#CCCCCC")

        # Labels – both columns get ylabel (as in positions)
        if ji == 6:
            ax.set_xlabel("Time  (s)", fontsize=8)
        ax.set_ylabel("(rad/s)", fontsize=7.5, labelpad=3)

        # Row label (joint name) – left column only
        if ci == 0:
            ax.text(-0.1, 0.5,
                    f"J{jnum}  {label.split('—')[1].strip()}",
                    transform=ax.transAxes,
                    ha="right", va="center",
                    fontsize=8.5, color="#333333",
                    rotation=90, style="italic")

        # Zero line legend – top‑left subplot only (matches positions' home legend)
        if ji == 0 and ci == 0:
            ax.legend(loc="upper left", handlelength=1.5, handletextpad=0.5)

        ax.tick_params(which="both", direction="in", length=3)

# ── Save ───────────────────────────────────────────────────────────────────
plt.savefig("joint_velocities_7dof.pdf", bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.savefig("joint_velocities_7dof.png", bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.show()
print("Saved  joint_velocities_7dof.pdf  /  .png")
