import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# 1. Load data
# ------------------------------------------------------------
glog = pd.read_csv("gesture_latency_log.csv")   # adjust path if needed
js   = pd.read_csv("joint_states.csv")

# Convert gesture timestamps to seconds relative to first gesture
glog["t_rel"] = (glog["t_ns"] - glog["t_ns"].iloc[0]) * 1e-9

# Joint time relative to its own start (first joint message)
js["t_rel"] = js["t"] - js["t"].iloc[0]

# ------------------------------------------------------------
# 2. Select a joint that moves (use the one with highest max velocity)
# ------------------------------------------------------------
vel_cols = [c for c in js.columns if c.startswith("vel_")]
max_vels = {col: js[col].abs().max() for col in vel_cols}
best_joint = max(max_vels, key=max_vels.get)   # e.g., "vel_openarm_left_joint1"
joint_name = best_joint[4:]
print(f"Using joint: {joint_name} (max velocity = {max_vels[best_joint]:.3f} rad/s)")

vel = js[best_joint].abs().values
t_joint = js["t_rel"].values

# ------------------------------------------------------------
# 3. Process only the first gesture (index 0)
# ------------------------------------------------------------
first_gesture_time = glog["t_rel"].iloc[0]   # should be 0.0
gesture_id = int(glog["gesture_id"].iloc[0])

# Find first joint motion after the gesture dispatch
VEL_THRESH = 0.001   # rad/s
mask = (t_joint > first_gesture_time) & (vel > VEL_THRESH)

if not mask.any():
    print(f"No motion detected for gesture {gesture_id}. Try lowering VEL_THRESH or check joint.")
    exit()

t_first_motion = t_joint[mask][0]

# ------------------------------------------------------------
# 4. Estimate offset and compute latency
# ------------------------------------------------------------
# The joint recording started earlier. The absolute time of the gesture dispatch
# equals the offset (in joint seconds). The first motion occurs at t_first_motion.
offset = t_first_motion   # because gesture dispatch happens at t=0 in gesture frame
latency_ms = (t_first_motion - offset) * 1000.0

print(f"\nGesture ID: {gesture_id}")
print(f"Time of first motion after dispatch (joint seconds): {t_first_motion:.3f} s")
print(f"Estimated offset (joint start → gesture dispatch): {offset:.3f} s")
print(f"Latency = {latency_ms:.1f} ms")

# ------------------------------------------------------------
# 5. Optional: Simple plot showing the motion and dispatch
# ------------------------------------------------------------
# Find a small window around the motion (e.g., 1 second before to 2 seconds after)
window_start = max(0, t_first_motion - 1.0)
window_end   = t_first_motion + 2.0
idx = (t_joint >= window_start) & (t_joint <= window_end)
t_win = t_joint[idx]
vel_win = vel[idx]

plt.figure(figsize=(8, 4))
plt.plot(t_win, vel_win, 'b-', label=f'Absolute velocity of {joint_name}')
plt.axvline(x=offset, color='r', linestyle='--', label='Gesture dispatch (aligned)')
plt.axvline(x=t_first_motion, color='g', linestyle='--', label='First motion detected')
plt.xlabel('Time (s) – joint frame')
plt.ylabel('Velocity (rad/s)')
plt.title(f'Gesture {gesture_id} → Latency = {latency_ms:.1f} ms')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("single_gesture_latency.png", dpi=150)
plt.show()
