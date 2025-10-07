import numpy as np
import pandas as pd
import fastf1

def get_corner_entry_exit(corner_distance: float, entry_offset: float = 20, exit_offset: float = 10):
    return corner_distance - entry_offset, corner_distance + exit_offset


def get_car_data_around_corner(car_df, corner_distance: float, window_m: float = 15.0):
    """
    car_df: car data with 'Distance' (m) and 'SessionTime'
    Returns: dict with
      - 'entry': car_df[Distance in (corner_distance - window_m, corner_distance)]
      - 'exit':  car_df[Distance in (corner_distance, corner_distance + window_m)]
      - 'apex_distance': corner_distance
      - 'entry_t0', 'entry_t1', 'exit_t0', 'exit_t1' (SessionTime bounds)
    """

def compute_telemetry_averages(df):
    if df.empty:
        return {"speed_avg": np.nan, "throttle_avg": np.nan, "brake_pct": np.nan,
                "rpm_avg": np.nan, "gear_avg": np.nan, "samples": 0}
    return {
        "speed_avg":    float(df["Speed"].mean()),
        "throttle_avg": float(df["Throttle"].mean()),
        "brake_pct":    float((df["Brake"] > 0).mean()),
        "rpm_avg":      float(df["RPM"].mean()),
        "gear_avg":     float(df["nGear"].mean()),
        "samples":      int(len(df)),
    }

def slice_position_by_session_time(pos_df, t0, t1):
    m = (pos_df["SessionTime"] >= t0) & (pos_df["SessionTime"] <= t1)
    return pos_df.loc[m, ["X","Y","SessionTime"]]


def corner_features_for_lap(lap, corners_df, window_m=15.0):
    car = lap.get_car_data().add_distance().copy()
    pos = lap.get_pos_data().copy() if hasattr(lap, "get_pos_data") else None
    rows = []
    for _, c in corners_df.iterrows():
        s = get_car_data_around_corner(car, c["Distance"], window_m)
        e_avg = compute_telemetry_averages(s["entry"])
        x_avg = compute_telemetry_averages(s["exit"])
        row = {
            "LapNumber": int(lap["LapNumber"]),
            "Corner":    int(c["Number"]),
            "Name":      c.get("Name", f"C{int(c['Number'])}"),
            "EntrySpeed": e_avg["speed_avg"],
            "ExitSpeed":  x_avg["speed_avg"],
            "EntryBrakePct": e_avg["brake_pct"],
            "ExitThrottle":  x_avg["throttle_avg"],
            "EntryGear": e_avg["gear_avg"],
            "ExitGear":  x_avg["gear_avg"],
            "EntryRPM":  e_avg["rpm_avg"],
            "ExitRPM":   x_avg["rpm_avg"],
            "SamplesEntry": e_avg["samples"],
            "SamplesExit":  x_avg["samples"],
        }
        rows.append(row)
    return pd.DataFrame(rows)
