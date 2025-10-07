import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import fastf1


session = fastf1.get_session(2023, 1, "R")
session.load()
laps_ver = session.laps.pick_driver('VER').pick_quicklaps()

# track length from any quick lap (robust, no hardcode)

# use FastF1 circuit info for the window centers (Distance)
circuit_info = session.get_circuit_info()
corners_ci = circuit_info.corners

from scipy.spatial.distance import euclidean
class TrackGeometryAnalyzer:
    def __init__(self,
                 year,
                 session,
                 driver,
                 circuit_info):
        """
        Parameters:
        - year: Racing season year
        - grand_prix: Name of the Grand Prix event
        """
        self.session = session
        self.driver = driver
        self.circuit_info = circuit_info
    
    
    def calculate_track_geometry(self):
        """
        Comprehensive track geometry calculation
        """
        # Collect all laps' telemetry
        telemetry = self.session\
                        .laps\
                        .pick_drivers(self.driver)\
                        .get_telemetry().add_distance()
        
        corners_df = []
        # Default unit is 1/10 metres
        for col in ['X', 'Y', 'Z']:
            telemetry[col] = telemetry[col] / 10
        
        # Calculate track length
        def calculate_track_length(telemetry):
            # Calculate cumulative distance using Euclidean distance between points
            distances = [
                            euclidean(
                                telemetry.iloc[i][['X', 'Y', 'Z']], 
                                telemetry.iloc[i + 1][['X', 'Y', 'Z']]
                            ) 
                            for i in range(len(telemetry) - 1)
                        ]
            return np.sum(distances) / self.session.total_laps
        
        # Calculate elevation changes
        def calculate_elevation_profile(telemetry):
            z_data = telemetry['Z']
            return {
                'MaxElevation': z_data.max(),
                'MinElevation': z_data.min(),
                'TotalElevationChange': z_data.max() - z_data.min(),
                'ElevationSD': z_data.std()
            }
        
        # Calculate track curvature
        def calculate_track_curvature(telemetry):
            # Calculate angle changes between consecutive points
            dx = np.diff(telemetry['X'])
            dy = np.diff(telemetry['Y'])
            angles = np.arctan2(dy, dx)
            angle_changes = np.diff(angles)
            
            corners_df.append(
                {
                    **telemetry,
                    'dx': dx,
                    'dy': dy,
                    'A': angles})
            return corners_df, {
                'NumberOfCorners': len(self.circuit_info.corners),
                'TotalCurvature': np.sum(np.abs(angle_changes)) / self.session.total_laps,
                'MaxCurvature': np.max(np.abs(angle_changes)),
                'CurvatureSD': np.std(angle_changes)
            }
        
        # Return comprehensive track geometry
        return pd.DataFrame(corners_df), {
            'TrackLength': calculate_track_length(telemetry),
            'TotalLaps': self.session.total_laps,
            **calculate_elevation_profile(telemetry),
            **calculate_track_curvature(telemetry)[1]
        }
        
profile = TrackGeometryAnalyzer(2023,session,'VER',circuit_info)
profil = profile.calculate_track_geometry()

''' 
Gave me this output: 
(Empty DataFrame
 Columns: []
 Index: [],
 {'TrackLength': np.float64(5338.569508630035),
  'TotalLaps': 57,
  'MaxElevation': np.float64(0.8504216218069802),
  'MinElevation': np.float64(-16.01300105297087),
  'TotalElevationChange': np.float64(16.86342267477785),
  'ElevationSD': np.float64(5.320367876756794),
  'NumberOfCorners': 15,
  'TotalCurvature': np.float64(57.79114788442151),
  'MaxCurvature': np.float64(6.278292748904677),
  'CurvatureSD': np.float64(0.5204654411499924)})
'''

# --- config ---
JSON_PATH = "/Users/nooralindeflaten/f1_ML_predictor/data/processed/circuit_profiles/bahrain_circuit_profile.json"
DRIVER = "VER"
SEASON = 2023
ROUND  = 1   


# --- load JSON corners ---
with open(JSON_PATH, "r") as f:
    data = json.load(f)
cf = pd.DataFrame(data["corners"]).copy()
if "Letter" not in cf.columns:
    cf["Letter"] = ""
cf = cf.sort_values(["Corner","Letter"]).reset_index(drop=True)



def infer_apexes_per_lap(corners,driver_laps, window=30):
    """
    Returns a DataFrame with one row per lap/corner:
      ['Driver','LapNumber','Corner','ApexDist','ApexX','ApexY']
    """
    records = []
    track_len = 5338.569508630035 # Just hardcoded for testing since I calculated it
    for _, lap in driver_laps.iterlaps():
        tel = lap.get_telemetry().add_distance().add_relative_distance()
        tel['AbsDist'] = tel['RelativeDistance'] * track_len
        for c in corners.itertuples():
            mask = tel['AbsDist'].between(c.Distance - window,
                                          c.Distance + window)
            seg = tel.loc[mask]
            if seg.empty: 
                continue
            idx = seg['Speed'].idxmin()
            records.append({
                'Driver': lap.Driver,
                'LapNumber': lap.LapNumber,
                'Letter': getattr(c, 'Letter', ""),
                'Corner': c.Number,
                'ApexDist_Max': seg.at[idx, 'AbsDist'],
                'ApexX_Max':     seg.at[idx, 'X'],
                'ApexY_Max':     seg.at[idx, 'Y'],
                'ApexSpeed': seg.at[idx, 'Speed'],
                'ApexThrottle': seg.at[idx, 'Throttle'],
                'ApexBrake': seg.at[idx, 'Brake'],
                'ApexRPM': seg.at[idx, 'RPM'],
                'ApexnGear': seg.at[idx, 'nGear'],
            })
    return pd.DataFrame(records)

# 1) get per-lap apexes
df_aps = infer_apexes_per_lap(corners_ci,laps_ver)

# 2) collapse to one “true” apex per corner
true_aps = ( df_aps .groupby(['Corner','Letter']).agg({'ApexDist_Max':'median','ApexX_Max':'median','ApexY_Max':'median','ApexSpeed':'median','ApexThrottle':'median','ApexBrake':'median','ApexRPM':'median','ApexnGear':'median'}) .reset_index() )
def enrich_corners(corner_df,apex_df):
        df = corner_df.copy()

        # --- Merge apex data if present ---
        if not apex_df.empty:
            df = df.merge(
            apex_df,on=['Corner','Letter'],
            how="left")
        return df

full_corner_data = enrich_corners(cf,true_aps)

tel_fast = laps_ver.pick_fastest().get_telemetry().add_distance()
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(9,8))
ax.plot(tel_fast["X"], tel_fast["Y"], lw=1.2, label=f"{DRIVER} fastest lap")
ax.scatter(full_corner_data["ApexX"], full_corner_data["ApexY"], marker="x", s=60, label="Apex (JSON)")
ax.scatter(full_corner_data["ApexX_Max"], full_corner_data["ApexY_Max"], marker="o", s=36, label=f"Apex (inferred {DRIVER})")
for _, r in full_corner_data.iterrows():
    ax.text(r["ApexX"], r["ApexY"], str(int(r["Corner"])), fontsize=8, ha="right", va="bottom")
ax.set_aspect("equal"); ax.grid(alpha=0.25); ax.legend(frameon=False); plt.tight_layout(); plt.show()