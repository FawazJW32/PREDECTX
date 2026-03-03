"""
simulate_sensors.py
====================
Reads pre-generated sensor data for 3 machines row by row,
writing one reading per machine every 5 seconds to sensors_live.csv.

Run this in Terminal 1:
    python simulate_sensors.py

Run dashboard in Terminal 2:
    streamlit run dashboard.py
"""

import pandas as pd
import time
import os
from datetime import datetime

# ── Load pre-generated sensor data (built from df_clean.csv stats) ────────
df_L = pd.read_csv("sensors_L.csv")
df_M = pd.read_csv("sensors_M.csv")
df_H = pd.read_csv("sensors_H.csv")

OUTPUT_FILE = "sensors_live.csv"
INTERVAL    = 5   # seconds between readings

# ── Create output file with headers on first run ──────────────────────────
if not os.path.exists(OUTPUT_FILE):
    pd.DataFrame(columns=[
        "timestamp", "machine", "Type",
        "Air temperature [K]", "Process temperature [K]",
        "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"
    ]).to_csv(OUTPUT_FILE, index=False)
    print(f"Created {OUTPUT_FILE}")

print("Simulator started — reading from df_clean-based sensor data")
print(f"Writing one row per machine every {INTERVAL} seconds...")
print("Press Ctrl+C to stop\n")

iteration = 0

while True:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Read current row for each machine (loops when exhausted)
    row_L = df_L.iloc[iteration % len(df_L)].to_dict()
    row_M = df_M.iloc[iteration % len(df_M)].to_dict()
    row_H = df_H.iloc[iteration % len(df_H)].to_dict()

    new_rows = []
    for row in [row_L, row_M, row_H]:
        new_rows.append({
            "timestamp":                timestamp,
            "machine":                  row["machine"],
            "Type":                     row["Type"],
            "Air temperature [K]":      row["Air temperature [K]"],
            "Process temperature [K]":  row["Process temperature [K]"],
            "Rotational speed [rpm]":   row["Rotational speed [rpm]"],
            "Torque [Nm]":              row["Torque [Nm]"],
            "Tool wear [min]":          row["Tool wear [min]"],
        })

    # Append to live CSV
    pd.DataFrame(new_rows).to_csv(OUTPUT_FILE, mode="a", header=False, index=False)

    # Keep only last 100 readings per machine (300 rows total) to avoid huge file
    df_live = pd.read_csv(OUTPUT_FILE)
    df_live = df_live.groupby("machine").tail(100)
    df_live.to_csv(OUTPUT_FILE, index=False)

    iteration += 1
    print(f"[{timestamp}] Iteration {iteration} — Row {iteration % len(df_L)} written for all machines")
    time.sleep(INTERVAL)
