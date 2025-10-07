import fastf1
import pandas as pd
from notebooks.initial_explorations.driver_telemetry import DriverTelemetryProfiler
from notebooks.initial_explorations.new_idea_components.driver_profile_v2 import DriverProfile
import numpy as np
# Enable FastF1 cache
fastf1.Cache.enable_cache('/Users/nooralindeflaten/f1_ML_predictor/data/cache')

import numpy as np
import pandas as pd

class DriverTelemetryProcessor:
    def __init__(self, car_data: pd.DataFrame):
        self.car_data = car_data.copy()

    def compute_throttle_ramp_score(self):
        throttle_diff = self.car_data['Throttle'].diff().fillna(0)
        ramp_rate = throttle_diff[throttle_diff > 0].mean()
        return ramp_rate if ramp_rate is not None else 0.0

    def compute_brake_aggression_score(self):
        return self.car_data['Brake'].mean() if 'Brake' in self.car_data else 0.0

    def compute_gear_aggression_score(self):
        return self.car_data['nGear'].mean() if 'nGear' in self.car_data else 0.0

    def compute_rpm_aggression_score(self):
        return self.car_data['RPM'].mean() if 'RPM' in self.car_data else 0.0

    def compute_corner_attack_score(self, entry_speeds, apex_speeds):
        if len(entry_speeds) != len(apex_speeds) or len(entry_speeds) == 0:
            return 0.0
        entry_speeds = np.array(entry_speeds)
        apex_speeds = np.array(apex_speeds)
        with np.errstate(divide='ignore', invalid='ignore'):
            attack_ratio = np.nan_to_num(apex_speeds / entry_speeds)
        return np.mean(attack_ratio)

    def compute_acceleration_spike_score(self):
        speed_diff = self.car_data['Speed'].diff().fillna(0)
        return np.abs(speed_diff).mean() if not speed_diff.empty else 0.0

    def compute_total_aggression_score(self, profile: dict, weights: dict = None):
        if weights is None:
            weights = {
                'ThrottleRamp': 0.25,
                'BrakeAgg': 0.15,
                'GearAgg': 0.10,
                'RPM': 0.20,
                'CornerAtk': 0.20,
                'AccSpike': 0.10,
            }
        score = sum(profile.get(k, 0.0) * w for k, w in weights.items())
        return score / sum(weights.values())

    def extract_aggression_profile(self, entry_speeds=[], apex_speeds=[]):
        profile = {
            'ThrottleRamp': self.compute_throttle_ramp_score(),
            'BrakeAgg': self.compute_brake_aggression_score(),
            'GearAgg': self.compute_gear_aggression_score(),
            'RPM': self.compute_rpm_aggression_score(),
            'CornerAtk': self.compute_corner_attack_score(entry_speeds, apex_speeds),
            'AccSpike': self.compute_acceleration_spike_score()
        }
        profile['TotalAgg'] = self.compute_total_aggression_score(profile)
        return profile


def pre_process_laps(laps, weather):
    """
    Add weather columns and convert lap times to seconds
    Time                  timedelta64[ns] -> This is a timestamp for the lap end, it's equal to the next lap's LapStartTime
    Driver                         object x
    DriverNumber                   object x
    LapTime               timedelta64[ns] -> we chould keep this as seconds since it's the duration of a lap
    LapNumber                     float64 x
    Stint                         float64 x
    PitOutTime            timedelta64[ns] -> this is the timestamp of the pit out, so time_delta?
    PitInTime             timedelta64[ns] -> This is the timestamp of the pit in, so time_delta?
    Sector1Time           timedelta64[ns] -> we should keep this as seconds since it's the duration of sector1
    Sector2Time           timedelta64[ns] -> we should keep this as seconds since it's the duration of sector2
    Sector3Time           timedelta64[ns] -> we should keep this as seconds since it's the duration of sector3
    Sector1SessionTime    timedelta64[ns] -> this is the timestamp for the start of sector1 so time_delta?
    Sector2SessionTime    timedelta64[ns] -> this is the timestamp for the start of sector2 so time_delta?
    Sector3SessionTime    timedelta64[ns] -> this is the timestamp for the start of sector3 so time_delta?
    SpeedI1                       float64
    SpeedI2                       float64
    SpeedFL                       float64
    SpeedST                       float64
    IsPersonalBest                 object
    Compound                       object
    TyreLife                      float64
    FreshTyre                        bool
    Team                           object
    LapStartTime          timedelta64[ns] -> this is the timestamp for the start of the lap so time_delta?
    
    to find the closes weather we'll look at the lap_start time and find the closest weather row and add the columns to our data_frame
    
    To be able to easily use this data set with the fastf1 library is this the best way? Convert the data like this and save it as a pickle file or batch? 
    
    - Keeps timestamp columns as timedeltas for FastF1 compatibility
    - Converts only true durations to seconds (LapTime, Sector1/2/3Time)
    - Adds closest weather data by LapStartTime
    """

    # Ensure columns are in correct types
    laps["LapStartTime"] = pd.to_timedelta(laps["LapStartTime"])
    laps["Time"] = pd.to_timedelta(laps["Time"])
    laps["PitInTime"] = pd.to_timedelta(laps["PitInTime"])
    laps["PitOutTime"] = pd.to_timedelta(laps["PitOutTime"])
    weather["Time"] = pd.to_timedelta(weather["Time"])

    # Convert only duration columns to seconds
    duration_cols = ["LapTime", "Sector1Time", "Sector2Time", "Sector3Time"]
    for col in duration_cols:
        if col in laps.columns and pd.api.types.is_timedelta64_dtype(laps[col]):
            laps[col] = laps[col].dt.total_seconds()

    # Sort both for merge_asof
    laps = laps.sort_values("LapStartTime").reset_index(drop=True)
    if weather is not None:
        weather = weather.sort_values("Time").reset_index(drop=True)

        # Merge closest weather row based on LapStartTime
        laps = pd.merge_asof(laps, weather, left_on="LapStartTime", right_on="Time", direction="nearest")

    return laps

def build_driver_profile(driver_code="VER", year=2023, gp="Monaco", session_type="R"):
    # Load session
    session = fastf1.get_session(year, gp, session_type)
    session.load()
    
    # Pick laps by the selected driver
    laps = session.laps.pick_driver(driver_code).pick_quicklaps()

# Ensure columns are in correct types
    laps["LapStartTime"] = pd.to_timedelta(laps["LapStartTime"])
    laps["Time"] = pd.to_timedelta(laps["Time"])
    laps["PitInTime"] = pd.to_timedelta(laps["PitInTime"])
    laps["PitOutTime"] = pd.to_timedelta(laps["PitOutTime"])

    
    
    # Prepare aggregated metrics
    all_profiles = []
    for _, lap in laps.iterlaps():
        try:
            
            car_data = lap.get_car_data().add_distance()
            car_data['Time'] = pd.to_timedelta(car_data['Time'])
            car_data['SessionTime'] = pd.to_timedelta(car_data['Time'])
            circuit_info = session.get_circuit_info()
            profiler = DriverTelemetryProfiler(car_data, circuit_info)
            profile = profiler.generate_driver_profile()
            normalized = profiler.normalize_profile(profile)
            total_score = profiler.compute_total_aggression_score(normalized)
            all_profiles.append(normalized | {'TotalAggression': total_score})
        except Exception as e:
            print(f"⚠️ Skipping lap {lap['LapNumber']}: {e}")
            continue

    if not all_profiles:
        print("❌ No valid profiles computed.")
        return None

    # Compute averages
    df = pd.DataFrame(all_profiles)
    mean_profile = df.mean(numeric_only=True).to_dict()

    # Build DriverProfile instance
    driver_profile = DriverProfile(
        driver_name="Max Verstappen",
        team_name=laps.iloc[0]['Team'],
        season=year,
        throttle_ramp=mean_profile['ThrottleRampScore'],
        brake_aggression=mean_profile['BrakeAggressionScore'],
        gear_aggression=mean_profile['GearAggressionScore'],
        rpm_aggression=mean_profile['RPMAggressionScore'],
        corner_attack=mean_profile['CornerAttackScore'],
        line_risk=mean_profile['LineRiskScore'],
        acceleration_spike=mean_profile['AccelerationSpikeScore'],
        total_aggression=mean_profile['TotalAggression'],
    )

    print(driver_profile.performance_summary())

    return driver_profile

# Run and print Verstappen's profile
if __name__ == "__main__":
    build_driver_profile()