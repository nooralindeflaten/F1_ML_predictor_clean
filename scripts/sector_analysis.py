## sector_analysis.py
def average_sector_diffs(laps):
    sector_diffs = {'Sector1': [], 'Sector2': [], 'Sector3': []}
    for i in range(1, len(laps)):
        for sector in ['Sector1Time', 'Sector2Time', 'Sector3Time']:
            try:
                delta = laps.iloc[i][sector] - laps.iloc[i-1][sector]
                sector_diffs[sector].append(delta.total_seconds())
            except:
                continue
    return sector_diffs
