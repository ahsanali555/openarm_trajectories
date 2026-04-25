import numpy as np
import pandas as pd
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

# ── Configuration ──────────────────────────────────────────────────────────
BAG_PATH = "hand_gestures.db3"   # <-- update to your bag file
OUT_CSV  = "joint_states.csv"

# ── Read /joint_states from bag ────────────────────────────────────────────
store = get_typestore(Stores.ROS2_HUMBLE)

rows = []
with Reader(BAG_PATH) as reader:
    conns = [c for c in reader.connections if c.topic == "/joint_states"]
    for conn, ts, raw in reader.messages(connections=conns):
        msg = store.deserialize_cdr(raw, conn.msgtype)
        t   = ts * 1e-9          # nanoseconds → seconds
        row = {"t": t}
        for name, pos in zip(msg.name, msg.position):
            row[f"pos_{name}"] = pos
        rows.append(row)

df    = pd.DataFrame(rows)
df["t"] -= df["t"].iloc[0]      # normalise to session start = 0.0 s
t_arr = df["t"].to_numpy()

print(f"Read {len(df)} joint_state messages")
print(f"Session duration : {t_arr[-1]:.2f} s")
print(f"Average rate     : {len(df) / t_arr[-1]:.1f} Hz")

# ── Compute velocities from position finite differences ────────────────────
# ros2_control mock hardware publishes zero velocities in /joint_states.
# np.gradient uses central differences (2nd-order accurate) at interior
# points and 1st-order differences at the boundary samples.
pos_cols = [c for c in df.columns if c.startswith("pos_")]

for pc in pos_cols:
    joint_name = pc[4:]           # strip "pos_" prefix
    pos = df[pc].to_numpy(dtype=float)
    vel = np.gradient(pos, t_arr) # rad/s
    df[f"vel_{joint_name}"] = vel

# ── Compute accelerations from velocity finite differences ─────────────────
vel_cols = [c for c in df.columns if c.startswith("vel_")]

for vc in vel_cols:
    joint_name = vc[4:]           # strip "vel_" prefix
    vel = df[vc].to_numpy(dtype=float)
    acc = np.gradient(vel, t_arr) # rad/s²
    df[f"acc_{joint_name}"] = acc

# ── Save ───────────────────────────────────────────────────────────────────
df.to_csv(OUT_CSV, index=False)

n_joints = len(pos_cols)
print(f"\nColumns written:")
print(f"  {n_joints} position  columns  (pos_*)")
print(f"  {n_joints} velocity  columns  (vel_*)")
print(f"  {n_joints} accel.    columns  (acc_*)")
print(f"\nSaved {len(df)} rows → {OUT_CSV}")
