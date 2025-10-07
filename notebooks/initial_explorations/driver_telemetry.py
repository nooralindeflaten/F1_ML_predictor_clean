# driver_telemetry_profiler.py

import pandas as pd
import numpy as np
import fastf1
fastf1.Cache.enable_cache('/Users/nooralindeflaten/f1_ML_predictor/data/cache')
from pathlib import Path
from driver_profile import DriverAggressionProfiler
def get_car_data_around_corner(car_data, circuit_info, window=15):
    """
    For each corner in circuit_info, slice car_data ±window meters from the corner distance.
    Returns a DataFrame with telemetry averages for corner entry/exit.
    """
    segments = []

    for _, corner in circuit_info.iterrows():
        dist = corner['Distance']
        slice_data = car_data[car_data['Distance'].between(dist - window, dist + window)].copy()

        if slice_data.empty:
            continue

        entry_data = slice_data[slice_data['Distance'] <= dist]
        exit_data = slice_data[slice_data['Distance'] >= dist]

        segments.append({
            'entry_distance': entry_data['Distance'].min() if not entry_data.empty else None,
            'exit_distance': exit_data['Distance'].max() if not exit_data.empty else None,
            'entry_session_time': entry_data['SessionTime'].min() if not entry_data.empty else None,
            'exit_session_time': exit_data['SessionTime'].max() if not exit_data.empty else None,
            'corner_number': corner['Number'],
            'corner_name': corner.get('Name', f"Turn {corner['Number']}"),
            'distance': dist,
            'entry_speed_avg': entry_data['Speed'].mean() if not entry_data.empty else None,
            'exit_speed_avg': exit_data['Speed'].mean() if not exit_data.empty else None,
            'min_speed': slice_data['Speed'].min(),
            'entry_throttle_avg': entry_data['Throttle'].mean() if not entry_data.empty else None,
            'exit_throttle_avg': exit_data['Throttle'].mean() if not exit_data.empty else None,
            'entry_brake_pct': entry_data['Brake'].sum() / len(entry_data) if not entry_data.empty else None,
            'exit_brake_pct': exit_data['Brake'].sum() / len(exit_data) if not exit_data.empty else None,
        })

    return pd.DataFrame(segments)


def slice_car_data_by_throttle(car_data, threshold=80):
    """
    Return a list of tuples (start_distance, end_distance) for contiguous throttle zones.
    Groups continuous segments in car_data where Throttle >= threshold%.
    """
    throttle_data = car_data[car_data['Throttle'] >= threshold].reset_index()

    if throttle_data.empty:
        return []

    # Find breaks in the index to separate zones
    throttle_data['group'] = (throttle_data['index'].diff() != 1).cumsum()

    throttle_zones = []
    for _, group_df in throttle_data.groupby('group'):
        start_distance = group_df.iloc[0]['Distance']
        end_distance = group_df.iloc[-1]['Distance']
        throttle_zones.append((start_distance, end_distance))

    return throttle_zones


# 1) Load your raw feature DataFrame (laps × raw sub-scores)
df = pd.read_csv('/Users/nooralindeflaten/f1_ML_predictor/data/processed/monaco_and_test/max_out_put.csv')

# 2) Inspect raw ranges
print(df[['ThrottleRamp','BrakeAgg','GearAgg','RPM','CornerAtk','AccSpike']].describe())

# 3) Global min/max normalization
raw_cols = ['ThrottleRamp','BrakeAgg','GearAgg','RPM','CornerAtk','AccSpike']
mins, maxs = df[raw_cols].min(), df[raw_cols].max()
df_norm = (df[raw_cols] - mins) / (maxs - mins)
df_norm = df_norm.clip(0,1)

# 4) Recompute TotalAgg with your weights
weights = {'ThrottleRamp':.4,'BrakeAgg':.1,'GearAgg':.05,
           'RPM':.2,'CornerAtk':.15,'AccSpike':.1}  # example
df['TotalAgg_norm'] = sum(df_norm[col] * w for col,w in weights.items()) / sum(weights.values())

print(df[['Lap'] + raw_cols + ['TotalAgg_norm']].head())

class DriverTelemetryProfiler:
    def __init__(self, car_data, circuit_info):
        self.car_data = car_data
        self.circuit_info = circuit_info

    def build_driver_profile(self, driver_name, team_name, season) -> DriverAggressionProfiler:
        """
        Generate and return a DriverProfile from telemetry data.
        """
        raw_scores = self.generate_driver_profile()
        normalized = self.normalize_profile(raw_scores)
        total = self.compute_total_aggression_score(normalized)

        return DriverAggressionProfiler(
            driver_name=driver_name,
            team_name=team_name,
            season=season,
            throttle_ramp=normalized['ThrottleRampScore'],
            brake_aggression=normalized['BrakeAggressionScore'],
            gear_aggression=normalized['GearAggressionScore'],
            rpm_aggression=normalized['RPMAggressionScore'],
            corner_attack=normalized['CornerAttackScore'],
            line_risk=normalized['LineRiskScore'],
            acceleration_spike=normalized['AccelerationSpikeScore'],
            total_aggression=total
        )


    def compute_throttle_ramp_score(self):
        throttle_diff = self.car_data['Throttle'].diff().fillna(0)
        positive_ramps = throttle_diff[throttle_diff > 0]
        return positive_ramps.mean() if not positive_ramps.empty else 0.0

    def compute_brake_aggression_score(self):
        return self.car_data['Brake'].mean()

    def compute_gear_aggression_score(self):
        return self.car_data['nGear'].mean()

    def compute_rpm_aggression_score(self):
        return self.car_data['RPM'].mean()

    def compute_corner_attack_score(self):
        # Assume you have function get_car_data_around_corner(circuit_info)
        # returning a DataFrame with entry_speed_avg and min_speed columns.
        # (placeholder logic)
        corner_segments = get_car_data_around_corner(self.car_data, self.circuit_info)
        if isinstance(corner_segments, pd.DataFrame) and corner_segments.empty:
            return 0.5  # Neutral value

        df = pd.DataFrame(corner_segments)
        ratios = df['min_speed'] / df['entry_speed_avg']
        return ratios.dropna().mean()

    def compute_line_risk_score(self):
        # Placeholder: variance in X and Y deviation during corners
        return 0.5  # Neutral default

    def compute_acceleration_spike_score(self):
        speed_diff = self.car_data['Speed'].diff().fillna(0)
        acc_spike = np.abs(speed_diff).mean()
        return acc_spike

    def normalize_profile(self,profile):
        normalized = {
            'ThrottleRampScore': profile['ThrottleRampScore'] / 10,
            'BrakeAggressionScore': profile['BrakeAggressionScore'],  # already 0–1
            'GearAggressionScore': profile['GearAggressionScore'] / 8,
            'RPMAggressionScore': profile['RPMAggressionScore'] / 12000,
            'CornerAttackScore': profile['CornerAttackScore'],  # already 0–1
            'LineRiskScore': profile['LineRiskScore'],  # already 0–1
            'AccelerationSpikeScore': profile['AccelerationSpikeScore'] / 10,
        }
        return normalized


    def generate_driver_profile(self):
        profile = {
            'ThrottleRampScore': self.compute_throttle_ramp_score(),
            'BrakeAggressionScore': self.compute_brake_aggression_score(),
            'GearAggressionScore': self.compute_gear_aggression_score(),
            'RPMAggressionScore': self.compute_rpm_aggression_score(),
            'CornerAttackScore': self.compute_corner_attack_score(),
            'LineRiskScore': self.compute_line_risk_score(),
            'AccelerationSpikeScore': self.compute_acceleration_spike_score(),
        }
        return profile

    def compute_total_aggression_score(self, profile, weights=None):
        if weights is None:
            weights = {
                'ThrottleRampScore': 0.4,
                'BrakeAggressionScore': 0.1,
                'GearAggressionScore': 0.05,
                'RPMAggressionScore': 0.2,
                'CornerAttackScore': 0.15,
                'LineRiskScore': 0.05,
                'AccelerationSpikeScore': 0.05,
            }
        score = 0.0
        total_weight = sum(weights.values())
        for key, weight in weights.items():
            score += profile.get(key, 0.0) * weight
        return score / total_weight if total_weight else 0.0

# Loop through all laps in /Users/nooralindeflaten/f1_ML_predictor/data/processed/monaco_and_test/laps_with_weather_gaps_monaco.pkl
# create driver profile for each lap and add as new columns. Save as pickle

# Paths
# Paths
LAPS_PATH = Path("/Users/nooralindeflaten/f1_ML_predictor/data/processed/monaco_and_test/laps_with_weather_gaps_monaco.pkl")
OUTPUT_PATH = Path("/Users/nooralindeflaten/f1_ML_predictor/data/processed/monaco_and_test/laps_with_weather_gaps_aggression_monaco_cleaned.pkl")
LAP_FEATURE = Path("/Users/nooralindeflaten/f1_ML_predictor/data/processed/lap_features_monaco.pkl")

# ---

def process_session_laps(session_laps, circuit_info, year, round_, session_type):
    """
    Process all laps in a session and compute aggression scores per lap.
    """
    processed = []

    for _, lap in session_laps.iterlaps():
        try:
            # Skip empty car data (bad laps, installation laps etc.)
            car_data = lap.get_car_data().add_distance()
            if car_data.empty:
                continue

            profiler = DriverTelemetryProfiler(car_data, circuit_info)
            profile = profiler.generate_driver_profile()
            normalized = profiler.normalize_profile(profile)
            total_score = profiler.compute_total_aggression_score(normalized)

            # Save basic metadata + aggression scores
            processed.append({
                'Driver': lap['Driver'],
                'DriverNumber': lap['DriverNumber'],
                'LapNumber': lap['LapNumber'],
                'year': year,
                'round': round_,
                'session_type': session_type,
                'ThrottleRampScore': normalized['ThrottleRampScore'],
                'BrakeAggressionScore': normalized['BrakeAggressionScore'],
                'GearAggressionScore': normalized['GearAggressionScore'],
                'RPMAggressionScore': normalized['RPMAggressionScore'],
                'CornerAttackScore': normalized['CornerAttackScore'],
                'LineRiskScore': normalized['LineRiskScore'],
                'AccelerationSpikeScore': normalized['AccelerationSpikeScore'],
                'TotalAggressionScore': total_score
            })

        except Exception as e:
            print(f"⚠️ Failed processing Lap {lap['LapNumber']}: {e}")

    return pd.DataFrame(processed)

# ---

def batch_driver_profiles():
    # Load Monaco laps
    print(f"Loading Monaco laps from: {LAPS_PATH}")
    laps_df = pd.read_pickle(LAPS_PATH)

    all_profiles = []

    # Group by session
    sessions = laps_df.groupby(['year', 'round', 'session_type'])

    for (year, round_, session_type), group in sessions:
        print(f"\n📚 Processing {year} Round {round_} Session {session_type}")

        try:
            session = fastf1.get_session(year, round_, session_type)
            session.load()
            session_laps = session.laps
            circuit_info = session.get_circuit_info().corners

            processed_session = process_session_laps(session_laps, circuit_info, year, round_, session_type)

            print(f"✅ Processed {len(processed_session)} laps")

            # Merge Monaco laps + aggression scores on (year, round, session_type, Driver, LapNumber)
            merged = group.merge(
                processed_session,
                on=['year', 'round', 'session_type', 'Driver', 'LapNumber'],
                how='left'
            )

            all_profiles.append(merged)

        except Exception as e:
            print(f"❌ Failed loading FastF1 session: {e}")

    # Combine all sessions
    final_df = pd.concat(all_profiles, ignore_index=True)

    # Save result
    #final_df.to_pickle(OUTPUT_PATH)
    print(f"\n✅ Saved final merged dataset to: {OUTPUT_PATH}")

# ---

def inspect_data():
    """
    Inspect the data
    """
    try:
        df = pd.read_pickle(LAP_FEATURE)
        df_in = pd.read_pickle(LAPS_PATH)
        # print information about the dataframe
        print(df.keys())
        print(df['features'].describe())
        print(f"Data loaded successfully from {OUTPUT_PATH}")
        # print example rows to see if they match
        
    except Exception as e:
        print(f"❌Error loading data for inspection: {e}")
