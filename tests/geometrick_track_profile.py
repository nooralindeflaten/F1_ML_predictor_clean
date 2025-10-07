# Helpers
import pandas as pd
import numpy as np
from scipy.spatial.distance import euclidean
import fastf1
import fastf1.plotting
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
import json
# enable cache
fastf1.Cache.enable_cache('/Users/nooralindeflaten/f1_ML_predictor/data/cache')

# ----- Utility Functions -----
def load_apex_data(json_path):
    """
    Loads apex and corner geometry data from a JSON file.
    
    Parameters:
        json_path (str): Path to the JSON file
    
    Returns:
        pd.DataFrame: DataFrame with columns:
                      ['Corner', 'X', 'Y', 'Distance', 'Angle',
                       'ApexDist', 'ApexX', 'ApexY']
    """
    with open(json_path, 'r') as file:
        data = json.load(file)

    # If the JSON is a list of corner dicts:
    if isinstance(data, list):
        return pd.DataFrame(data)
    
    # If it's wrapped in a dict:
    elif isinstance(data, dict) and 'corners' in data:
        return pd.DataFrame(data['corners'])
    
    else:
        raise ValueError("Unrecognized JSON format: must be a list or contain 'corners' key.")

def vector_angle(v1, v2):
    norm = max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-6)
    dot = np.dot(v1, v2)
    return np.degrees(np.arccos(np.clip(dot / norm, -1.0, 1.0)))


def calculate_corner_radius(entry, apex, exit):
    v1 = apex - entry
    v2 = exit - apex
    angle_rad = np.arccos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0))
    arc_length = np.linalg.norm(v1) + np.linalg.norm(v2)
    return arc_length / angle_rad if angle_rad != 0 else np.inf

def classify_corner(radius, angle):
    if angle > 100 and radius < 40:
        return "hairpin"
    elif 60 <= angle <= 100:
        return "chicane"
    elif 30 <= angle < 60:
        return "medium-speed"
    elif angle < 30:
        return "sweeper"
    else:
        return "complex"

import numpy as np
import pandas as pd

def calculate_steering_from_xy(df):
    """
    Adds a 'SteeringApprox' column to a telemetry DataFrame based on change in heading.

    Parameters:
    - df: pd.DataFrame with 'X' and 'Y' columns (must be ordered by time)

    Returns:
    - df: original DataFrame with an added 'SteeringApprox' column in degrees
    """
    if not all(col in df.columns for col in ['X', 'Y']):
        raise ValueError("DataFrame must contain 'X' and 'Y' columns.")

    # Compute direction (heading) between points
    dx = np.diff(df['X'])
    dy = np.diff(df['Y'])
    heading = np.arctan2(dy, dx)  # in radians

    # Compute change in heading (rate of turn)
    steering_change_rad = np.diff(heading)
    
    # Wrap angle differences into range [-π, π]
    steering_change_rad = (steering_change_rad + np.pi) % (2 * np.pi) - np.pi

    # Convert to degrees
    steering_change_deg = np.degrees(steering_change_rad)

    # Pad to match original DataFrame length
    steering_series = pd.Series([np.nan] + steering_change_deg.tolist(), index=df.index)

    # Add to DataFrame
    df['SteeringApprox'] = steering_series

    return df

# ----- Main Builder Class -----

class CircuitProfileBuilder:
    def __init__(self, year, grand_prix, corners, window=15):
        """
        corners: list of corner dicts with ApexDist, ApexX/Y
        laps: FastF1 laps object (best laps)
        """
        self.session = fastf1.get_session(year,grand_prix,'R')
        self.session.load()
        self.corners = corners
        self.circuit_info = self.session.get_circuit_info()
        self.laps = self.session.laps.pick_quicklaps().iloc[0:7]
        self.window = window
    
        # Calculate track length
    def calculate_track_length(self,telemetry):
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
    def calculate_track_curvature(self,corners_df,telemetry):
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
        
    def calculate_track_geo(self):
        corners_df = []
        telemetry = self.laps.get_telemetry()
        for col in ['X','Y','Z']:
            telemetry[col] = telemetry[col] / 10
        return pd.DataFrame(corners_df), {
            'TrackLength': self.calculate_track_length(corners_df,telemetry),
            'TotalLaps': self.session.total_laps,
            **self.calculate_elevation_profile(corners_df,telemetry),
            **self.calculate_track_curvature(corners_df,telemetry)[1]
        }
        
    def build(self):
        results = []

        for corner in self.corners:
            entry_vectors, exit_vectors = [], []
            gears, throttles, brakes, steerings = [], [], [], []

            apex_dist = corner["ApexDist"]
            apex_point = np.array([corner["ApexX"], corner["ApexY"]])
            entry_coords, exit_coords = [], []

            for _, lap in self.laps.iterlaps():
                try:
                    car_data = lap.get_telemetry().add_distance()

                    seg = car_data.loc[
                        (car_data['Distance'] >= apex_dist - self.window) &
                        (car_data['Distance'] <= apex_dist + self.window)
                    ]
                    if seg.empty:
                        continue

                    entry_raw = seg[['X', 'Y']].loc[seg['Distance'].between(apex_dist - self.window, apex_dist - 0.1)]
                    exit_raw = seg[['X', 'Y']].loc[seg['Distance'].between(apex_dist + 0.1, apex_dist + self.window)]

                    if len(entry_raw) < 2 or len(exit_raw) < 2:
                        continue

                    entry = entry_raw.iloc[[0, -1]].values
                    exit = exit_raw.iloc[[0, -1]].values

                    entry_vec = entry[1] - entry[0]
                    exit_vec = exit[1] - exit[0]
                    entry_point = entry[0]
                    exit_point = exit[-1]

                    entry_vectors.append(entry_vec)
                    exit_vectors.append(exit_vec)
                    entry_coords.append(entry_point)
                    exit_coords.append(exit_point)

                    gears.append(seg['nGear'].mean())
                    throttles.append(seg['Throttle'].mean())
                    brakes.append(seg['Brake'].astype(int).mean())
                    
                    if 'Steer' in seg.columns and not seg['Steer'].isna().all():
                        steerings.append(seg['Steer'].abs().mean())
                    else:
                        # Optional: calculate estimated steering from X/Y as fallback
                        try:
                            seg_with_steer = calculate_steering_from_xy(seg)
                            steerings.append(seg_with_steer['SteeringApprox'].abs().mean())
                        except:
                            steerings.append(np.nan)

                except Exception as e:
                    print(f"Lap skipped: {e}")

            if entry_vectors and exit_vectors:
                lap_angles = [vector_angle(ev, xv) for ev, xv in zip(entry_vectors, exit_vectors)]
                angle = np.mean(lap_angles)
                entry_mean = np.mean(entry_coords, axis=0)
                exit_mean = np.mean(exit_coords, axis=0)
                radius = calculate_corner_radius(entry_mean, apex_point, exit_mean)

                results.append({
                    "Corner": corner["Corner"],
                    "ApexX": corner["ApexX"],
                    "ApexY": corner["ApexY"],
                    "ApexDist": corner["ApexDist"],
                    "FlagZone": corner["FlagZone"],
                    "EntryX": entry_mean[0],
                    "EntryY": entry_mean[1],
                    "ExitX": exit_mean[0],
                    "ExitY": exit_mean[1],
                    "EntryAngle": angle,
                    "Radius": radius,
                    "CornerType": classify_corner(radius, angle),
                    "AvgGear": np.mean(gears),
                    "AvgThrottle": np.mean(throttles),
                    "AvgBrake": np.mean(brakes),
                    "AvgSteering": np.nanmean(steerings) if steerings else np.nan
                })

        return pd.DataFrame(results)


def update_track(circuit_profile_path):
    path = Path(circuit_profile_path)
    file_stem = path.stem  # e.g., "2022_Monaco_geometry"
    
    # Extract year and track from filename
    parts = file_stem.split("_")
    if len(parts) < 2:
        print(f"Filename format invalid: {file_stem}")
        return
    
    year = int(parts[0])
    grand_prix = parts[1].capitalize()

    # Load original corners
    corners = load_apex_data(circuit_profile_path)
    if corners.empty:
        print(f"No corners found in {circuit_profile_path}")
        return

    # Build enhanced profile
    builder = CircuitProfileBuilder(year, grand_prix, corners.to_dict("corners"))
    try:
        new_corner_df = builder.build()
    except Exception as e:
        print(f"Error building profile for {file_stem}: {e}")
        return

    # Merge new data into original corners
    merged = pd.merge(corners, new_corner_df, on="Corner", suffixes=("", "_enhanced"))

    # Drop duplicates or overwrite fields if needed
    for col in new_corner_df.columns:
        if col not in corners.columns:
            corners[col] = merged[col]

    # Save updated JSON
    corners_json = corners.to_dict(orient="records")
    with open(circuit_profile_path, "w") as f:
        json.dump(corners_json, f, indent=4)

    print(f"✅ Updated {file_stem}")


def main():
    folder = Path("/Users/nooralindeflaten/f1_ML_predictor/data/processed/circuit_profiles/")
    for file in folder.glob("*.json"):
        update_track(file)


 ######### Test
 
def test_single_circuit_profile(json_path):
    print(f"\n🧪 Testing file: {json_path}")
    path = Path(json_path)
    file_stem = path.stem  # e.g., "2022_Monaco_geometry"
    
    # Extract year and track
    parts = file_stem.split("_")
    if len(parts) < 2:
        print(f"❌ Invalid file name: {file_stem}")
        return

    year = int(parts[0])
    grand_prix = parts[1].capitalize()
    print(f"📅 Year: {year}, 🏁 Track: {grand_prix}")

    # Load apex data
    try:
        corners = load_apex_data(json_path)
        print(f"✅ Loaded {len(corners)} corners")
        print(corners[['Corner', 'ApexX', 'ApexY']].head())
    except Exception as e:
        print(f"❌ Error loading JSON: {e}")
        return

    # Build circuit profile
    try:
        builder = CircuitProfileBuilder(year, grand_prix, corners.to_dict("records"))
        profile_df = builder.build()
        print(f"\n✨ New geometry features:")
        print(profile_df[['Corner', 'EntryX', 'EntryY', 'ExitX', 'ExitY', 'Radius', 'EntryAngle', 'CornerType']].head(10))
    except Exception as e:
        print(f"❌ Error during profile build: {e}")

if __name__ == "__main__":
    test_single_circuit_profile("/Users/nooralindeflaten/f1_ML_predictor/data/processed/circuit_profiles/2023_monaco_grand_prix_circuit_profile.json")