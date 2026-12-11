"""
Generates SAMPLE (synthetic) daily water-system records for Barangay San Andres,
Bunawan, Agusan del Sur. FOR PROTOTYPE / TESTING ONLY.

Replace sample_water_system_data.csv with the real logbook records once the
barangay water-system office approves your request letter. Keep the same columns.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
dates = pd.date_range("2025-01-01", periods=240, freq="D")
zones = ["Zone 1", "Zone 2", "Zone 3", "Zone 4", "All zones"]
causes = ["Power interruption", "Pump/equipment issue", "Low water level",
          "Leakage", "Maintenance", "Other"]

rows = []
prev_int = [0, 0, 0]
equip = "Normal"
for d in dates:
    month, dow = d.month, d.dayofweek
    # equipment status drifts: Normal -> Needs inspection -> Under repair
    r = rng.random()
    if equip == "Normal":
        equip = "Needs inspection" if r < 0.06 else "Normal"
    elif equip == "Needs inspection":
        equip = "Under repair" if r < 0.30 else ("Normal" if r < 0.45 else equip)
    else:
        equip = "Normal" if r < 0.55 else equip

    p = 0.13
    if month in (3, 4, 5):            # dry months -> low water level
        p += 0.10
    if month in (1, 2, 12):           # rainy months -> power trouble
        p += 0.05
    if dow in (5, 6):                 # weekends
        p += 0.04
    p += 0.10 * sum(prev_int[-3:]) / 3 * 3 / 3   # persistence
    if equip == "Needs inspection":
        p += 0.20
    if equip == "Under repair":
        p += 0.35
    interrupted = int(rng.random() < min(p, 0.85))

    row = dict(date=d.date().isoformat(), water_availability_status="Available",
               interruption_occurred=interrupted, interruption_start_time=np.nan,
               interruption_end_time=np.nan, interruption_duration_hours=0.0,
               reported_cause="Not recorded", equipment_status=equip,
               maintenance_activity="No", affected_area=rng.choice(zones[:4], p=[.4, .3, .2, .1]))
    if interrupted:
        w = np.array([.28, .20, .20 if month in (3, 4, 5) else .08, .12, .12, .08])
        if equip != "Normal":
            w[1] += .25
        cause = rng.choice(causes, p=w / w.sum())
        if rng.random() < 0.06:
            cause = "Not recorded"
        dur = float(np.clip(rng.gamma(2.2, 1.9), 0.5, 12))
        if cause == "Maintenance":
            dur = float(np.clip(dur + 2, 1, 12)); row["maintenance_activity"] = "Yes"
        if cause == "Pump/equipment issue" and rng.random() < .5:
            row["maintenance_activity"] = "Yes"
        start = float(rng.integers(5, 20))
        row.update(reported_cause=cause, interruption_duration_hours=round(dur, 2),
                   interruption_start_time=start, interruption_end_time=round(start + dur, 2),
                   water_availability_status="Partial" if dur < 3 else "Not available")
        if rng.random() < .1:
            row["affected_area"] = "All zones"
        if rng.random() < .03:                     # a few incomplete log entries
            row["interruption_start_time"] = np.nan
            row["interruption_end_time"] = np.nan
    prev_int.append(interrupted)
    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv("sample_water_system_data.csv", index=False)
print(df.shape, "interruption rate:", round(df.interruption_occurred.mean() * 100, 1), "%")
