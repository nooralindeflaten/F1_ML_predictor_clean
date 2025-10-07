### utils.py
def print_lap_summary(laps):
    for i, lap in laps.iterrows():
        print(f"Lap {lap['LapNumber']}: {lap['LapTime']}")
