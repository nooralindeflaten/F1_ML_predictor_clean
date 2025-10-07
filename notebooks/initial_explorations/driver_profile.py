# driver_aggression_profiler.py
import fastf1
import pandas as pd
fastf1.Cache.enable_cache('/Users/nooralindeflaten/f1_ML_predictor/data/cache')


class DriverAggressionProfiler:
    def __init__(self):
        pass

    def compute_brake_aggression(self, car_data: pd.DataFrame) -> float:
        """Average brake intensity."""
        return car_data['Brake'].mean()

    def compute_throttle_aggression(self, car_data: pd.DataFrame) -> float:
        """Average positive throttle ramp rate (how quickly throttle increases)."""
        throttle_diff = car_data['Throttle'].diff().fillna(0)
        positive_ramp = throttle_diff[throttle_diff > 0]
        return positive_ramp.mean() if not positive_ramp.empty else 0.0

    def compute_cornering_aggression(self, corner_segments: pd.DataFrame) -> float:
        """Ratio of minimum speed to entry speed across corners."""
        if corner_segments.empty:
            return 0.0
        ratios = corner_segments['min_speed'] / corner_segments['entry_speed_avg']
        return ratios.dropna().mean()

    def compute_gear_aggression(self, car_data: pd.DataFrame) -> float:
        """Mean gear usage (lower mean gear = more aggressive)."""
        return car_data['Gear'].mean()

    def compute_rpm_aggression(self, car_data: pd.DataFrame) -> float:
        """Average RPM."""
        return car_data['RPM'].mean()

    def compute_risk_index(self, car_data: pd.DataFrame) -> float:
        """Combined variability in throttle and brake signals."""
        throttle_std = car_data['Throttle'].std()
        brake_std = car_data['Brake'].std()
        return (throttle_std + brake_std) / 2

    def compute_driver_profile(self, car_data: pd.DataFrame, corner_segments: pd.DataFrame) -> dict:
        """Build a full aggression profile for a driver on a lap/session."""
        profile = {
            "BrakeAggression": self.compute_brake_aggression(car_data),
            "ThrottleAggression": self.compute_throttle_aggression(car_data),
            "CornerAggression": self.compute_cornering_aggression(corner_segments),
            "GearAggression": self.compute_gear_aggression(car_data),
            "RPMAggression": self.compute_rpm_aggression(car_data),
            "RiskAggression": self.compute_risk_index(car_data),
        }
        return profile

    def compute_driver_aggression_score(self, profile: dict, weights: dict = None) -> float:
        """
        Compute a weighted aggression score from the profile.
        If no weights provided, defaults to equal weighting.
        """
        if weights is None:
            weights = {
                "BrakeAggression": 1.0,
                "ThrottleAggression": 1.0,
                "CornerAggression": 1.0,
                "GearAggression": 0.5,   # Lower importance
                "RPMAggression": 0.5,
                "RiskAggression": 1.0,
            }
        score = 0.0
        total_weight = sum(weights.values())
        for key, weight in weights.items():
            score += profile.get(key, 0.0) * weight
        return score / total_weight if total_weight else 0.0


import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import linregress
import fastf1.plotting
fastf1.plotting.setup_mpl(misc_mpl_mods=False)

import pandas as pd

import pandas as pd

# Throttle functions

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

def build_throttle_zones(car_data, throttle_zone_indices):
    """
    Takes car_data and list of (start_index, end_index) tuples for throttle zones.
    Returns a DataFrame of averaged telemetry data per zone.
    """
    zones = []

    # Iterate through each throttle zone and compute averages for telemetry data in that zone
    for start, end in throttle_zone_indices:
        zone_data = slice_car_data_by_distance(car_data, start, end)

        # Ensure zone_data is not empty
        if zone_data.empty:
            continue

        # Compute averages for telemetry data in the zone
        zones.append({
            'start_session_time': zone_data['SessionTime'].iloc[0],
            'end_session_time': zone_data['SessionTime'].iloc[-1],
            'start_distance': zone_data['Distance'].iloc[0],
            'end_distance': zone_data['Distance'].iloc[-1],
            **compute_telemetry_averages(zone_data)
        })

    return pd.DataFrame(zones)



def plot_throttle_zones(pos_data, throttle_zones_df, brake_zones_df):
    """
    Plot the throttle zones using X, Y coordinates from pos_data and throttle zone session times.
    """
    import matplotlib.pyplot as plt

    plt.figure(figsize=(12, 6))
    plt.plot(pos_data['X'], pos_data['Y'], color='gray', alpha=0.5, label='Track Layout')

    for _, zone in throttle_zones_df.iterrows():
        mask = (pos_data['SessionTime'] >= zone['start_session_time']) & (pos_data['SessionTime'] <= zone['end_session_time'])
        plt.scatter(pos_data.loc[mask, 'X'], pos_data.loc[mask, 'Y'], color='green', alpha=0.5, label='Throttle Zone')

    for _, zone in brake_zones_df.iterrows():
        mask = (pos_data['SessionTime'] >= zone['start_session_time']) & (pos_data['SessionTime'] <= zone['end_session_time'])
        plt.scatter(pos_data.loc[mask, 'X'], pos_data.loc[mask, 'Y'], color='red', alpha=0.5, label='Brake Zone')
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')
    plt.title('Throttle Zones on Track Layout')
    plt.legend()
    plt.axis('equal')
    plt.grid()
    plt.show()



def compute_telemetry_averages(car_data_slice):
    return {
        'speed_avg': car_data_slice['Speed'].mean(),
        'rpm_avg': car_data_slice['RPM'].mean(),
        'throttle_avg': car_data_slice['Throttle'].mean(),
        'brake_pct': car_data_slice['Brake'].sum() / len(car_data_slice)
    }
    
    
def slice_car_data_by_gear_zone(car_data):
    """
    Return a list of tuples (start_distance, end_distance, gear) for contiguous zones with same Gear.
    Groups continuous segments where Gear stays constant.
    """
    if 'nGear' not in car_data.columns:
        raise ValueError("car_data must contain a 'Gear' column.")

    gear_data = car_data.reset_index()

    # Identify change points where gear changes
    gear_data['gear_group'] = (gear_data['nGear'].diff() != 0).cumsum()

    gear_zones = []
    for _, group_df in gear_data.groupby('gear_group'):
        if group_df.empty:
            continue
        gear = group_df.iloc[0]['nGear']
        start_distance = group_df.iloc[0]['Distance']
        end_distance = group_df.iloc[-1]['Distance']
        gear_zones.append((start_distance, end_distance, gear))

    return gear_zones

def build_gear_zones(car_data):
    """
    Takes car_data and list of (start_index, end_index, gear) tuples for gear zones.
    Returns a DataFrame of averaged telemetry data per zone.
    """
    zones = []

    # Iterate through each gear zone and compute averages for telemetry data in that zone
    for start, end, gear in slice_car_data_by_gear_zone(car_data):
        zone_data = slice_car_data_by_distance(car_data, start, end)
        # Ensure zone_data is not empty
        if zone_data.empty:
            continue
        # Compute averages for telemetry data in the zone
        zones.append({
            'start_session_time': zone_data['SessionTime'].iloc[0],
            'end_session_time': zone_data['SessionTime'].iloc[-1],
            'start_distance': zone_data['Distance'].iloc[0],
            'end_distance': zone_data['Distance'].iloc[-1],
            'nGear': gear,
        })

    return pd.DataFrame(zones)

def plot_pos_data_gear_shifts(pos_data, gear_zones):
    """
    Plot the gear shifts on the track layout.
    """
    # Create a new figure
    plt.figure(figsize=(12, 6))
    # Plot the track layout
    plt.plot(pos_data['X'], pos_data['Y'], color='gray', alpha=0.5, label='Track Layout')
    # Plot the gear shifts
    gear_colours = {
        1: 'blue',
        2: 'green',
        3: 'yellow',
        4: 'orange',
        5: 'red',
        6: 'purple',
        7: 'pink',
        8: 'brown'
    }
    for _, row in gear_zones.iterrows():
        mask = (pos_data['SessionTime'] >= row['start_session_time']) & (pos_data['SessionTime'] <= row['end_session_time'])
        plt.scatter(pos_data.loc[mask, 'X'], pos_data.loc[mask, 'Y'], color=gear_colours[row['nGear']], alpha=0.5)
    # Add labels and title
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')
    plt.title('Gear Shifts on Track Layout')
    plt.colorbar(label='Gear Number')
    plt.legend()
    plt.axis('equal')
    plt.grid()
    plt.show()



def analyse_zone(zone, car_data,po):
    """
    Analyse the telemetry data for a specific zone.
    """
    zone_data = slice_car_data_by_distance(car_data, zone['start_distance'], zone['end_distance'])
    if zone_data.empty:
        return None
    # Compute averages for telemetry data in the zone
    averages = compute_telemetry_averages(zone_data)
    return {
        'start_session_time': zone['start_session_time'],
        'end_session_time': zone['end_session_time'],
        'start_distance': zone['start_distance'],
        'end_distance': zone['end_distance'],
        **averages
    }

def extract_sector_averages(driver_laps):
    import pandas as pd
    sector_stats = []

    for _, lap in driver_laps.iterrows():
        telemetry = lap.get_telemetry()
        s1_end = lap['Sector1SessionTime']
        s2_end = lap['Sector2SessionTime']
        s3_end = lap['Sector3SessionTime']

        if pd.isna(s1_end) or pd.isna(s2_end) or pd.isna(s3_end):
            continue

        s1 = telemetry[telemetry['SessionTime'] <= s1_end]
        s2 = telemetry[(telemetry['SessionTime'] > s1_end) & (telemetry['SessionTime'] <= s2_end)]
        s3 = telemetry[telemetry['SessionTime'] > s2_end]

        def summarize(sector_data, sector_num):
            return {
                'LapNumber': lap['LapNumber'],
                'Sector': sector_num,
                'AvgSpeed': sector_data['Speed'].mean(),
                'AvgThrottle': sector_data['Throttle'].mean(),
                'AvgBrake': sector_data['Brake'].astype(float).mean(),
                'AvgRPM': sector_data['RPM'].mean(),
                'TyreLife': lap['TyreLife'],
                'Compound': lap['Compound'],
                'Stint': lap['Stint']
            }

        sector_stats.extend([
            summarize(s1, 1),
            summarize(s2, 2),
            summarize(s3, 3)
        ])

    return pd.DataFrame(sector_stats)

import pandas as pd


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



def plot_corner(pos_data_df):
    """
    Plot the corners on the track layout using X, Y coordinates from pos_data.
    """
    plt.figure(figsize=(12, 6))
    plt.plot(pos_data_df['X'], pos_data_df['Y'], color='gray', alpha=0.5, label='Corner Layout')

    
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')
    plt.title('Corners on Track Layout')
    plt.legend()
    plt.axis('equal')
    plt.grid()
    plt.show()
    
def plot_corners(corner_df, pos_data):
    """
    Plot the corners on the track layout using X, Y coordinates from circuit_info and car_data.
    """
    for _, corner in corner_df.iterrows():
        plot_corner(pos_data)


def slice_position_by_session_time(pos_data, start_time, end_time):
    """
    Return a slice of pos data between start_time and end_time.
    """
    # Filter the pos data based on the session time
    sliced_data = pos_data[pos_data['SessionTime'].between_time(start_time, end_time)].reset_index(drop=True)
    return sliced_data

def get_pos_segments(pos_data, corner_df, window=15):
    """
    For each corner in corner_df, slice pos_data ±window meters from the corner distance.
    Returns a DataFrame with position data around the corner.
    """
    segments = []

    for _, corner in corner_df.iterrows():
        corner_entry = pd.to_timedelta(corner['entry_session_time'])
        corner_exit = pd.to_timedelta(corner['exit_session_time'])
        
        slice_data = slice_position_by_session_time(pos_data, corner_entry, corner_exit)

        if slice_data.empty:
            continue

        segments.append({
            'corner_number': corner['corner_number'],
            'corner_name': corner['corner_name'],
            'X': slice_data['X'].values,
            'Y': slice_data['Y'].values,
            'Z': slice_data['Z'].values
        })

    return pd.DataFrame(segments)
def plot_pos_data(pos_data_df, corner_df):
    """
    Plot the position data on the track layout using X, Y coordinates from pos_data.
    """
    for _, pos in pos_data_df.iterrows():
        plt.figure(figsize=(12, 6))
        plt.plot(pos['X'], pos['Y'], color='gray', alpha=0.5, label='Track Layout')
        plt.scatter(pos['X'], pos['Y'], color='blue', alpha=0.5, label='Position Data')
        plt.xlabel('X Coordinate')
        plt.ylabel('Y Coordinate')
        plt.title(f"Position Data around Corner {pos['corner_number']}: {pos['corner_name']}")
        plt.legend()
        plt.axis('equal')
        plt.grid()
        plt.show()
        



def compute_acceleration_profile(car_data_slice):
    """
    Computes average acceleration/deceleration in a telemetry slice.
    """
    car_data_slice = car_data_slice.copy()
    car_data_slice['DeltaSpeed'] = car_data_slice['Speed'].diff()
    car_data_slice['DeltaTime'] = car_data_slice['SessionTime'].diff().dt.total_seconds()

    # Avoid division by zero
    car_data_slice = car_data_slice[car_data_slice['DeltaTime'] > 0]

    car_data_slice['Acceleration'] = car_data_slice['DeltaSpeed'] / car_data_slice['DeltaTime']

    return {
        'acceleration_avg': car_data_slice['Acceleration'][car_data_slice['Acceleration'] > 0].mean(),
        'deceleration_avg': car_data_slice['Acceleration'][car_data_slice['Acceleration'] < 0].mean(),
        'max_acceleration': car_data_slice['Acceleration'].max(),
        'max_deceleration': car_data_slice['Acceleration'].min()
    }

def compute_racing_line_metrics(pos_data_slice):
    """
    Compute basic metrics of the racing line:
    - Total distance driven in XY plane
    - Deviation from a straight line (entry to exit)
    """
    from numpy.linalg import norm

    # Total path distance in XY plane
    pos_data_slice = pos_data_slice.copy()
    pos_data_slice['delta_x'] = pos_data_slice['X'].diff()
    pos_data_slice['delta_y'] = pos_data_slice['Y'].diff()
    pos_data_slice['segment_dist'] = (pos_data_slice['delta_x']**2 + pos_data_slice['delta_y']**2)**0.5
    total_xy_distance = pos_data_slice['segment_dist'].sum()

    # Deviation from ideal line (start to end)
    start = pos_data_slice.iloc[0][['X', 'Y']].values
    end = pos_data_slice.iloc[-1][['X', 'Y']].values
    ideal_dist = norm(end - start)

    return {
        'total_xy_distance': total_xy_distance,
        'straight_line_distance': ideal_dist,
        'line_deviation': total_xy_distance - ideal_dist
    }
import matplotlib.pyplot as plt
import numpy as np

def plot_corner_profiles(corner_df, metric1='entry_speed_avg', metric2='exit_speed_avg', title='Corner Speed Profile'):
    """
    Plot entry vs exit values for a given metric across corners.
    You can use this for speed, throttle, or brake.
    """
    # Drop rows with missing data
    df = corner_df.dropna(subset=[metric1, metric2])

    labels = df['corner_name']
    x = np.arange(len(labels))  # the label locations
    width = 0.35  # the width of the bars

    fig, ax = plt.subplots(figsize=(14, 6))
    bars1 = ax.bar(x - width/2, df[metric1], width, label=metric1.replace('_', ' ').title(), color='skyblue')
    bars2 = ax.bar(x + width/2, df[metric2], width, label=metric2.replace('_', ' ').title(), color='salmon')

    # Add some text for labels, title and custom x-axis tick labels, etc.
    ax.set_ylabel('Value')
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.show()

def extract_sector_features(driver_laps) -> pd.DataFrame:
    """
    Extract sector-wise telemetry stats for a given driver in a session.

    Returns a DataFrame with:
    - LapNumber
    - Sector1/2/3 AvgSpeed, Throttle, Brake, RPM
    - Compound, TyreLife, LapTime
    """
    features = []

    for _, lap in driver_laps.iterrows():
        tel = lap.get_telemetry().copy()

        if tel.empty:
            continue

        # Split telemetry by sector boundaries
        try:
            s1_end = lap['Sector1SessionTime']
            s2_end = lap['Sector2SessionTime']

            sector1 = tel[tel['SessionTime'] <= s1_end]
            sector2 = tel[(tel['SessionTime'] > s1_end) & (tel['SessionTime'] <= s2_end)]
            sector3 = tel[tel['SessionTime'] > s2_end]

            def avg_stats(df):
                return {
                    'Speed': df['Speed'].mean(),
                    'Throttle': df['Throttle'].mean(),
                    'Brake': df['Brake'].mean(),
                    'RPM': df['RPM'].mean()
                }

            s1_stats = avg_stats(sector1)
            s2_stats = avg_stats(sector2)
            s3_stats = avg_stats(sector3)

            features.append({
                'LapNumber': lap['LapNumber'],
                'Compound': lap['Compound'],
                'TyreLife': lap['TyreLife'],
                'LapTime': lap['LapTime'].total_seconds(),
                **{f'S1_{k}': v for k, v in s1_stats.items()},
                **{f'S2_{k}': v for k, v in s2_stats.items()},
                **{f'S3_{k}': v for k, v in s3_stats.items()},
            })

        except Exception as e:
            print(f"Skipping lap {lap['LapNumber']} due to error: {e}")
            continue

    return pd.DataFrame(features)


# Assuming you have the lap data for multiple drivers loaded in 'laps_df'
# Group by 'Driver' to separate analysis by each driver
# Then, group by 'Stint' and 'Compound' to analyze tire strategy during each stint
def analyze_stints_and_tires(laps_df):
    # Filtering for relevant columns first
    relevant_columns = ['Driver', 'Stint', 'Compound', 'LapNumber', 'LapTime', 'TyreLife', 'Position']
    laps_df = laps_df[relevant_columns]

    # Group by Driver, Stint, and Compound to track tire usage and performance
    stint_analysis = laps_df.groupby(['Driver', 'Stint', 'Compound']).agg(
        total_laps=('LapNumber', 'count'),
        avg_lap_time=('LapTime', 'mean'),
        avg_tyre_life=('TyreLife', 'mean'),
        avg_position=('Position', 'mean')
    ).reset_index()

    # Display analysis for a quick look at strategy
    return stint_analysis

# Adjusted function to handle sector session times
def analyze_single_lap_with_sectors(driver_lap, car_data, pos_data):
    # Create a new DataFrame to hold telemetry and position data together
    telemetry_data = pd.merge_asof(
        car_data, pos_data, on='SessionTime', direction='nearest'
    )

    # Calculate some additional metrics or filter further based on interest
    telemetry_data['Speed'] = telemetry_data['Speed']
    telemetry_data['RPM'] = telemetry_data['RPM']
    telemetry_data['Throttle'] = telemetry_data['Throttle']
    telemetry_data['Brake'] = telemetry_data['Brake']

    # Calculate max speed, average RPM, etc.
    lap_analysis = {
        'Max Speed': telemetry_data['Speed'].max(),
        'Avg RPM': telemetry_data['RPM'].mean(),
        'Max Throttle': telemetry_data['Throttle'].max(),
        'Max Brake': telemetry_data['Brake'].max(),
        'Track Positions (X, Y, Z)': telemetry_data[['X', 'Y', 'Z']].describe(),
    }

    # Sector data for the lap (if applicable)
    sector_times = {
        'Sector 1 Time': driver_lap['Sector1SessionTime'].max(),
        'Sector 2 Time': driver_lap['Sector2SessionTime'].max(),
        'Sector 3 Time': driver_lap['Sector3SessionTime'].max(),
    }

    print(f"Analysis for Driver: LEC, Lap Number: {driver_lap['LapNumber']}")
    return lap_analysis, telemetry_data, sector_times



def analyze_driver_sectors(driver_laps):
    sector_stats = []

    for _, lap in driver_laps.iterrows():
        telemetry = lap.get_telemetry()
        
        s1_end = lap['Sector1SessionTime']
        s2_end = lap['Sector2SessionTime']
        s3_end = lap['Sector3SessionTime']

        if pd.isna(s1_end) or pd.isna(s2_end) or pd.isna(s3_end):
            continue

        sector1 = telemetry[telemetry['SessionTime'] <= s1_end]
        sector2 = telemetry[(telemetry['SessionTime'] > s1_end) & (telemetry['SessionTime'] <= s2_end)]
        sector3 = telemetry[telemetry['SessionTime'] > s2_end]

        def summarize(sector_data, sector_num):
            return {
                'Stint': lap['Stint'],
                'LapTime': lap['LapTime'],
                'Compound': lap['Compound'],
                'TyreLife': lap['TyreLife'],
                'LapNumber': lap['LapNumber'],
                'Sector': sector_num,
                'AvgSpeed': sector_data['Speed'].mean(),
                'AvgThrottle': sector_data['Throttle'].mean(),
                'AvgBrake': sector_data['Brake'].astype(float).mean(),
                'AvgRPM': sector_data['RPM'].mean(),
                'TrackStatus': lap['TrackStatus']
            }

        sector_stats.extend([
            summarize(sector1, 1),
            summarize(sector2, 2),
            summarize(sector3, 3),
        ])

    return pd.DataFrame(sector_stats)

# Example usage:
# session = fastf1.get_session(2022, "Monaco", "R")
# session.load()



def analyze_factors(data):
    """
    Analyzes the key factors that affect lap time, including tire life, RPM, throttle, and speed.
    Outputs the correlation matrix and detailed impact of each factor on lap time.
    """
    # 1. Convert time to seconds for easier analysis
    data['LapTimeSeconds'] = data['LapTime'].dt.total_seconds()

    # 2. Calculate the correlation matrix between lap time and other variables
    correlation_matrix = data[['LapTimeSeconds', 'AvgSpeed', 'AvgThrottle', 'AvgBrake', 'AvgRPM', 'TyreLife']].corr()

    # Display the correlation matrix
    print(correlation_matrix)
    plt.figure(figsize=(10, 6))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
    plt.title("Correlation Matrix between Lap Time and Key Factors")
    plt.show()

    # 3. Impact of each factor on lap time (using linear regression for simplicity)
    factors = ['AvgSpeed', 'AvgThrottle', 'AvgBrake', 'AvgRPM', 'TyreLife']
    for factor in factors:
        # Perform linear regression
        slope, intercept, r_value, p_value, std_err = linregress(data[factor], data['LapTimeSeconds'])

        # Print the impact of the factor on lap time
        print(f"Impact of {factor} on lap time:")
        print(f"Slope: {slope:.2f}, R-squared: {r_value**2:.2f}, P-value: {p_value:.4f}")
        print("----")

        # Plot the relationship between the factor and lap time
        plt.figure(figsize=(8, 5))
        sns.regplot(x=factor, y='LapTimeSeconds', data=data, scatter_kws={'s': 20}, line_kws={"color": "red"})
        plt.title(f"{factor} vs Lap Time")
        plt.xlabel(f"{factor}")
        plt.ylabel("Lap Time (seconds)")
        plt.show()

    # 4. Plot tire life vs lap time to check degradation trend
    #plt.figure(figsize=(10, 6))
    #sns.lineplot(data=data, x='TyreLife', y='LapTimeSeconds', hue='Compound', markers=True)
    #plt.title("Lap Time vs Tire Life by Compound")
    #plt.xlabel("Tire Life (laps)")
    #plt.ylabel("Lap Time (seconds)")
    #plt.grid(True)
    #plt.show()


import pandas as pd



# Brake functions

def slice_car_data_by_distance(car_data, start_distance, end_distance):
    """Return a slice of car data between start_distance and end_distance."""
    # Filter the car data based on the distance
    sliced_data = car_data[car_data['Distance'].between(start_distance, end_distance)].reset_index(drop=True)
    # Check if sliced_data is empty
    if sliced_data.empty:
        raise ValueError(f"No data found between distances {start_distance} and {end_distance}.")
    # return the sliced data
    return sliced_data

def slice_car_data_by_brake(car_data):
    """
    Return a list of tuples (start_distance, end_distance) for contiguous brake zones.
    Groups continuous segments in car_data where Brake == True.
    """
    brake_data = car_data[car_data['Brake'] == True].reset_index()

    if brake_data.empty:
        return []

    # Find breaks in the index to separate zones
    brake_data['group'] = (brake_data['index'].diff() != 1).cumsum()

    brake_zones = []
    for _, group_df in brake_data.groupby('group'):
        start_distance = group_df.iloc[0]['Distance']
        end_distance = group_df.iloc[-1]['Distance']
        brake_zones.append((start_distance, end_distance))

    return brake_zones


def compute_telemetry_averages(car_data_slice):
    return {
        'speed_avg': car_data_slice['Speed'].mean(),
        'rpm_avg': car_data_slice['RPM'].mean(),
        'throttle_avg': car_data_slice['Throttle'].mean(),
        'brake_pct': car_data_slice['Brake'].sum() / len(car_data_slice)
    }
    
    
    
def build_brake_zones(car_data, brake_zone_indices):
    """
    Takes car_data and list of (start_index, end_index) tuples for brake zones.
    Returns a DataFrame of averaged telemetry data per zone.
    """
    zones = []

    # Iterate through each brake zone and compute averages for telemetry data in that zone
    for start, end in brake_zone_indices:
        zone_data = slice_car_data_by_distance(car_data, start, end)
        zone_data
        # Ensure zone_data is not empty
        if zone_data.empty:
            continue
        # Compute averages for telemetry data in the zone
        zones.append({
            'start_session_time': zone_data['SessionTime'].iloc[0],
            'end_session_time': zone_data['SessionTime'].iloc[-1],
            'start_distance': zone_data['Distance'].iloc[0],
            'end_distance': zone_data['Distance'].iloc[-1],
            **compute_telemetry_averages(zone_data)
        })
        
        

    return pd.DataFrame(zones)



# Throttle functions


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

def build_throttle_zones(car_data, throttle_zone_indices):
    """
    Takes car_data and list of (start_index, end_index) tuples for throttle zones.
    Returns a DataFrame of averaged telemetry data per zone.
    """
    zones = []

    # Iterate through each throttle zone and compute averages for telemetry data in that zone
    for start, end in throttle_zone_indices:
        zone_data = slice_car_data_by_distance(car_data, start, end)

        # Ensure zone_data is not empty
        if zone_data.empty:
            continue

        # Compute averages for telemetry data in the zone
        zones.append({
            'start_session_time': zone_data['SessionTime'].iloc[0],
            'end_session_time': zone_data['SessionTime'].iloc[-1],
            'start_distance': zone_data['Distance'].iloc[0],
            'end_distance': zone_data['Distance'].iloc[-1],
            **compute_telemetry_averages(zone_data)
        })

    return pd.DataFrame(zones)



def plot_throttle_zones(pos_data, throttle_zones_df):
    """
    Plot the throttle zones using X, Y coordinates from pos_data and throttle zone session times.
    """
    import matplotlib.pyplot as plt

    plt.figure(figsize=(12, 6))
    plt.plot(pos_data['X'], pos_data['Y'], color='gray', alpha=0.5, label='Track Layout')

    for _, zone in throttle_zones_df.iterrows():
        mask = (pos_data['SessionTime'] >= zone['start_session_time']) & (pos_data['SessionTime'] <= zone['end_session_time'])
        plt.scatter(pos_data.loc[mask, 'X'], pos_data.loc[mask, 'Y'], color='green', alpha=0.5, label='Throttle Zone')

    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')
    plt.title('Throttle Zones on Track Layout')
    plt.legend()
    plt.axis('equal')
    plt.grid()
    plt.show()
    

# Corner functions
def get_car_data_around_corner(car_data, pos_data, circuit_info, window=15):
    """
    For each corner in circuit_info, slice car_data ±window meters from the corner distance.
    Returns a list of dicts with entry/exit telemetry and corner metadata.
    """
    segments = []
    for _, corner in circuit_info.iterrows():
        dist = corner['Distance']
        slice_data = car_data[car_data['Distance'].between(dist - window, dist + window)].copy()
        if slice_data.empty:
            continue
        entry_data = slice_data[slice_data['Distance'] < dist]
        exit_data = slice_data[slice_data['Distance'] > dist]
        
        segments.append({
            'corner_number': corner['Number'],
            'corner_name': corner.get('Name', f"Turn {corner['Number']}"),
            'distance': dist,
            'entry_speed_avg': entry_data['Speed'].mean(),
            'exit_speed_avg': exit_data['Speed'].mean(),
            'min_speed': slice_data['Speed'].min(),
            'entry_throttle_avg': entry_data['Throttle'].mean(),
            'exit_throttle_avg': exit_data['Throttle'].mean(),
            'entry_brake_pct': entry_data['Brake'].sum() / len(entry_data) if not entry_data.empty else 0,
            'exit_brake_pct': exit_data['Brake'].sum() / len(exit_data) if not exit_data.empty else 0,
        })
    return pd.DataFrame(segments)


import pandas as pd
from fastf1 import get_session
from fastf1.core import Laps
from typing import Literal

# Calculates the average of car data behaviour Speed, RPM, Throttle, Break of all laps
def calculate_average_car_data(driver_laps: Laps):
    """
    Calculate the average car data for a specific driver and car data type.
    
    Parameters:
        driver_laps (Laps): The laps object containing telemetry data for a specific driver
        
    Calculates:
        using the get_car_data() method of the lap object, it calculates the average of the specified car data type.
        car_data (str): The type of car data to calculate the average for ('Speed', 'RPM', 'Throttle', 'Brake').
        
    Returns:
        pd.DataFrame: A DataFrame containing the average car data for the specified driver and car data type.
    """
    lap_data_df = []
    # Get the telemetry data for the specified driver
    for _, lap in driver_laps.iterlaps():
        try:
            car_data = lap.get_car_data()
            # Calculate the average of the specified car data type
            avg_speed = car_data['Speed'].mean()
            avg_rpm = car_data['RPM'].mean()
            avg_throttle = car_data['Throttle'].mean()
            avg_brake = car_data['Brake'].mean()
            
            lap_data_df.append({
                'LapNumber': lap['LapNumber'],
                'speed_avg': avg_speed,
                'rpm_avg': avg_rpm,
                'throttle_avg': avg_throttle,
                'brake_avg': avg_brake,
            })
    
        except AttributeError:
            print(f"Lap {lap['LapNumber']} does not have car data.")
            continue
    # Convert the list of dictionaries to a DataFrame
    lap_data_df = pd.DataFrame(lap_data_df)
    return lap_data_df



# Get corner info
# Returns the corners DataFrame with cleaned/filtered values.
# Adds things like entry/exit classification later if needed.
def get_circuit_corners(corners):
    corner_data = []
    for corner in corners.iterrows():
        if corner['X'] is not None and corner['Y'] is not None:
            corner_data.append({
                'Number': corner['Number'],
                'X': corner['X'],
                'Y': corner['Y'],
                'Angle': corner['Angle'],
                'Distance': corner['Distance']
            })
    return pd.DataFrame(corner_data)

# Get's the car data for a specific section of the track
def slice_car_data_by_distance(car_data, start_m, end_m):
    return car_data[(car_data['Distance'] >= start_m) & (car_data['Distance'] <= end_m)].reset_index(drop=True)

# divide breaking data into sections using lap.get_car_data() where Break column == True
def slice_car_data_by_brake(car_data):
    """Return a list of tuples with start and end index of brake sections."""
    brake_data = car_data[car_data['Brake'] == True].reset_index()
    brake_zones = []

    if brake_data.empty:
        return brake_zones

    current_start = brake_data.loc[0, 'index']
    previous_index = brake_data.loc[0, 'index']

    for i in range(1, len(brake_data)):
        current_index = brake_data.loc[i, 'index']
        if current_index - previous_index > 1:
            # end of a braking zone
            brake_zones.append((current_start, previous_index))
            current_start = current_index
        previous_index = current_index

    brake_zones.append((current_start, previous_index))  # add final zone
    return brake_zones



# build breaking sones grouping values by distance from the break sections
def build_brake_zones(car_data, brake_sections):
    """
    Use the break sections to find the start and end of the brake zones.
    Use the full car_data to get the telemetry data for those zones.
    The brake_zones will be a DataFrame will contain average telemetry data for each zone
    Then we can see how much breaking vs throttle was used in each zone.
    """
    brake_zones = []
    current_brake_zone = []
    for i, section in brake_sections.iterrows():
        start_distance = section['Distance'] - 10  # Adjust as needed
        end_distance = section['Distance'] + 10  # Adjust as needed
        car_data_slice = slice_car_data_by_distance(car_data, start_distance, end_distance)
        telemetry_averages = compute_telemetry_averages(car_data_slice)
        current_brake_zone.append({
            'BreakSection': i,
            'StartDistance': start_distance,
            'EndDistance': end_distance,
            'speed_avg': telemetry_averages['speed_avg'],
            'rpm_avg': telemetry_averages['rpm_avg'],
            'throttle_avg': telemetry_averages['throttle_avg'],
            'brake_pct': telemetry_averages['brake_pct'],
        })
    return pd.DataFrame(brake_zones)

# compute telemetry data for a specific driver segment
def compute_telemetry_averages(car_data_slice):
    return {
        'speed_avg': car_data_slice['Speed'].mean(),
        'rpm_avg': car_data_slice['RPM'].mean(),
        'throttle_avg': car_data_slice['Throttle'].mean(),
        'brake_pct': car_data_slice['Brake'].sum() / len(car_data_slice)
    }


# Tag position data with corner
def tag_position_with_corners(pos_data, track_map):
    # `track_map` should have corner definitions: [(corner_id, x_min, x_max, y_min, y_max), ...]
    pos_data['corner'] = None
    for cid, xmin, xmax, ymin, ymax in track_map:
        mask = (pos_data['X'] >= xmin) & (pos_data['X'] <= xmax) & (pos_data['Y'] >= ymin) & (pos_data['Y'] <= ymax)
        pos_data.loc[mask, 'corner'] = cid
    return pos_data

# Finding closest pos data to corner
# Finds the row in pos_data with the smallest Euclidean distance to the corner.
# Returns the session time or index for that point.
def find_closest_pos_to_corner(pos_data, corner_x, corner_y):
    pos_data['distance'] = ((pos_data['X'] - corner_x) ** 2 + (pos_data['Y'] - corner_y) ** 2) ** 0.5
    closest_row = pos_data.loc[pos_data['distance'].idxmin()]
    return closest_row['SessionTime'], closest_row.name  # Return session time and index of the closest point

def get_corner_entry_exit(corner_distance, entry_offset: float = 20, exit_offset: float = 10):
    return corner_distance - entry_offset, corner_distance + exit_offset

# build the get_car_data dataframe for a lap
def build_lap_car_data(lap, entry_offset: float = 20, exit_offset: float = 10):
    car_data = lap.get_car_data()
    pos_data = lap.get_pos_data()
    weather_data = lap.get_weather_data()
    
    # Get corner data
    corners = get_circuit_corners(lap.event.circuit.corners)
    
    # Tag position data with corners
    pos_data = tag_position_with_corners(pos_data, corners)
    
    # Get entry and exit points for each corner
    for _, corner in corners.iterrows():
        entry, exit = get_corner_entry_exit(corner['Distance'], entry_offset, exit_offset)
        car_data_slice = slice_car_data_by_distance(car_data, entry, exit)
        telemetry_averages = compute_telemetry_averages(car_data_slice)
        
        # Add telemetry averages to the car data
        car_data.loc[(car_data['Distance'] >= entry) & (car_data['Distance'] <= exit), 'Telemetry'] = telemetry_averages
    
    return car_data