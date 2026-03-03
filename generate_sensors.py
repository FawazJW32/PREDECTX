"""
generate_sensors.py
====================
Generates 2000 rows of realistic sensor data for 3 machines (L, M, H).
All values are based on real statistics from df_clean.csv.

Pattern per machine:
  - Normal operation (rows 0-499)
  - Gradual rise toward danger (rows 500-649)
  - Danger zone (rows 650-673) = 24 rows x 5s = 2 minutes
  - Gradual recovery (rows 674-799)
  - Normal again (rows 800-2000, with a second smaller spike)
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 2000

# ── Real stats from df_clean.csv ─────────────────────────────────────────
STATS = {
    "L": {"air_mean": 300.0, "air_std": 2.0,
          "proc_mean": 310.0, "proc_std": 1.5,
          "speed_mean": 1537.0, "speed_std": 167.0,
          "torque_mean": 40.0, "torque_std": 9.8,
          "wear_start": 0},
    "M": {"air_mean": 300.0, "air_std": 2.0,
          "proc_mean": 310.0, "proc_std": 1.5,
          "speed_mean": 1536.0, "speed_std": 168.0,
          "torque_mean": 40.0, "torque_std": 9.8,
          "wear_start": 30},
    "H": {"air_mean": 299.9, "air_std": 2.0,
          "proc_mean": 309.9, "proc_std": 1.5,
          "speed_mean": 1536.0, "speed_std": 163.0,
          "torque_mean": 39.8, "torque_std": 9.5,
          "wear_start": 60},
}

# Danger zone boundaries — based on real failure rows in df_clean
DANGER = {
    "L": {"torque_max": 62.8, "speed_min": 1275.0,
          "air_max": 304.1, "proc_max": 313.2, "wear_boost": 3.0},
    "M": {"torque_max": 62.8, "speed_min": 1275.0,
          "air_max": 304.1, "proc_max": 313.2, "wear_boost": 3.5},
    "H": {"torque_max": 62.3, "speed_min": 1300.0,
          "air_max": 303.5, "proc_max": 312.5, "wear_boost": 4.0},
}

def build_machine(machine_type, danger_start=650, danger_end=674,
                  rise_start=500, recovery_end=800,
                  danger2_start=1400, danger2_end=1424):
    """Build 2000 rows for one machine type based on real df_clean stats."""
    s = STATS[machine_type]
    d = DANGER[machine_type]

    rows = []
    tool_wear = s["wear_start"]

    for i in range(N):
        # ── Determine blend factor (0=normal, 1=full danger) ─────────────
        if danger_start <= i < danger_end:
            blend = 1.0                                      # full danger
        elif rise_start <= i < danger_start:
            blend = (i - rise_start) / (danger_start - rise_start)  # rising
        elif danger_end <= i < recovery_end:
            blend = 1.0 - (i - danger_end) / (recovery_end - danger_end)  # falling
        elif danger2_start <= i < danger2_end:
            blend = 0.75                                     # second spike (smaller)
        elif danger2_start - 100 <= i < danger2_start:
            blend = (i - (danger2_start - 100)) / 100 * 0.75
        elif danger2_end <= i < danger2_end + 100:
            blend = 0.75 * (1 - (i - danger2_end) / 100)
        else:
            blend = 0.0                                      # normal

        # ── Sensor values: interpolate between normal and danger ──────────
        noise = lambda std: np.random.normal(0, std * 0.3)

        air_temp = (s["air_mean"] + noise(s["air_std"])
                    + blend * (d["air_max"] - s["air_mean"]))
        air_temp = np.clip(air_temp, 295.9, 304.1)

        proc_temp = (s["proc_mean"] + noise(s["proc_std"])
                     + blend * (d["proc_max"] - s["proc_mean"]))
        proc_temp = np.clip(proc_temp, 306.6, 313.2)

        speed = (s["speed_mean"] + noise(s["speed_std"])
                 - blend * (s["speed_mean"] - d["speed_min"]))
        speed = np.clip(speed, 1275.0, 2188.0)

        torque = (s["torque_mean"] + noise(s["torque_std"])
                  + blend * (d["torque_max"] - s["torque_mean"]))
        torque = np.clip(torque, 16.7, 62.8)

        # Tool wear increases faster during danger
        wear_rate = 1.0 + blend * d["wear_boost"]
        tool_wear = min(tool_wear + wear_rate * 0.1, 222.0)

        rows.append({
            "machine":                  f"Machine {machine_type}",
            "Type":                     machine_type,
            "Air temperature [K]":      round(air_temp, 1),
            "Process temperature [K]":  round(proc_temp, 1),
            "Rotational speed [rpm]":   round(speed, 1),
            "Torque [Nm]":              round(torque, 1),
            "Tool wear [min]":          round(tool_wear, 1),
            "blend":                    round(blend, 3),   # for debug
        })

    return pd.DataFrame(rows)

# ── Build all 3 machines with staggered danger zones ─────────────────────
df_L = build_machine("L", danger_start=650,  danger_end=674,
                     rise_start=500,  recovery_end=800,
                     danger2_start=1400, danger2_end=1424)

df_M = build_machine("M", danger_start=800,  danger_end=824,
                     rise_start=650,  recovery_end=950,
                     danger2_start=1600, danger2_end=1624)

df_H = build_machine("H", danger_start=950,  danger_end=974,
                     rise_start=800,  recovery_end=1100,
                     danger2_start=1750, danger2_end=1774)

# Save each separately
df_L.drop(columns=["blend"]).to_csv("/home/claude/sensors_L.csv", index=False)
df_M.drop(columns=["blend"]).to_csv("/home/claude/sensors_M.csv", index=False)
df_H.drop(columns=["blend"]).to_csv("/home/claude/sensors_H.csv", index=False)

print("✅ Generated sensor data:")
print(f"  Machine L: {len(df_L)} rows")
print(f"  Machine M: {len(df_M)} rows")
print(f"  Machine H: {len(df_H)} rows")
print(f"\nMachine L danger zone sample (rows 650-655):")
print(df_L.iloc[650:656][['Torque [Nm]','Rotational speed [rpm]','Tool wear [min]']].to_string())
print(f"\nMachine L normal sample (rows 100-105):")
print(df_L.iloc[100:106][['Torque [Nm]','Rotational speed [rpm]','Tool wear [min]']].to_string())
