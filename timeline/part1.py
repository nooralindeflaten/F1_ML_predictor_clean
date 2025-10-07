import pickle
# 🛠️ Utility function to open and inspect .ff1pkl files
def explore_cache_file(filepath):
    try:
        # First try loading as a pandas DataFrame
        df = pd.read_pickle(filepath)
        print(f"✅ Loaded as DataFrame with shape {df.shape}")
        print("Columns:")
        print(df.columns.tolist())
        display(df.head(10))  # show some sample rows
    except Exception as e1:
        print(f"⚠️ Not a clean DataFrame: {e1}")
        print("Trying to load as raw pickle...")

        try:
            # Fallback to raw pickle load
            with open(filepath, 'rb') as f:
                obj = pickle.load(f)
            print(f"✅ Loaded raw object of type {type(obj)}")

            if isinstance(obj, dict):
                print("Keys:")
                print(list(obj.keys()))
            elif isinstance(obj, list):
                print(f"List length: {len(obj)}")
            else:
                print(obj)

        except Exception as e2:
            print(f"❌ Failed to load file: {e2}")

# Explore the cache files
explore_cache_file(filepath=file_path)


with open('/Users/nooralindeflaten/f1_ML_predictor/data/cache/2022/2022-05-29_Monaco_Grand_Prix/2022-05-29_Race/_extended_timing_data.ff1pkl', 'rb') as f:
    obj = pickle.load(f)

# Check the "data" key
data = obj.get('data', None)
if isinstance(data, pd.DataFrame):
    print(f"✅ 'data' is a DataFrame with shape {data.shape}")
    print(data.columns.tolist())
    display(data.head())
else:
    print(f"⚠️ 'data' is type {type(data)}")
    if isinstance(data, dict):
        print(f"Keys in 'data': {list(data.keys())}")
    elif isinstance(data, list):
        print(f"'data' is a list of length {len(data)}")
    else:
        print(data)
        
import pandas as pd

def clean_gap_table(gap_df):
    # Remove "LAP 1" nonsense first
    gap_df = gap_df[gap_df['GapToLeader'] != 'LAP 1']

    # Convert gaps to float (in seconds)
    gap_df['GapToLeader'] = gap_df['GapToLeader'].str.replace('+', '', regex=False)
    gap_df['IntervalToPositionAhead'] = gap_df['IntervalToPositionAhead'].str.replace('+', '', regex=False)

    gap_df['GapToLeader'] = pd.to_numeric(gap_df['GapToLeader'], errors='coerce')
    gap_df['IntervalToPositionAhead'] = pd.to_numeric(gap_df['IntervalToPositionAhead'], errors='coerce')

    return gap_df

clean_gap_table(data[1])


###################################################### Cell 19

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

extract_sector_features(leclerc_laps)




################## 21
import pandas as pd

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


single_lap = verstappen_laps[verstappen_laps['LapNumber']==47]
print(single_lap)
lec_pos, lec_car = single_lap.get_pos_data(), single_lap.get_car_data()
analyze_single_lap_with_sectors(single_lap,lec_car,lec_pos)



################### cell 23 works ✅
import fastf1.plotting
fastf1.plotting.setup_mpl(misc_mpl_mods=False)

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
leclerc_sectors = analyze_driver_sectors(leclerc_laps)

# Plot average speed per sector across laps
def plot_sector_trends(sector_df, metric="AvgSpeed"):
    plt.figure(figsize=(10, 5))
    for sector in [1, 2, 3]:
        sector_data = sector_df[sector_df['Sector'] == sector]
        plt.plot(sector_data['LapNumber'], sector_data[metric], label=f"Sector {sector}")
    plt.xlabel("Lap Number")
    plt.ylabel(metric)
    plt.title(f"{metric} across sectors")
    plt.legend()
    plt.grid(True)
    plt.show()

#plot_sector_trends(leclerc_sectors, "AvgSpeed")
plot_sector_trends(leclerc_sectors, "AvgThrottle")
leclerc_sectors


############ Cell 25
# Calculate average RPM, Throttle, and Speed for each compound and tire life group
leclerc_sectors['LapTimeSeconds'] = leclerc_sectors['LapTime'].dt.total_seconds()

tire_comparison = leclerc_sectors.groupby(['Stint', 'Compound', 'TyreLife']).agg({
    'LapTimeSeconds': 'mean',
    'AvgRPM': 'mean',
    'AvgThrottle': 'mean',
    'AvgSpeed': 'mean'
}).reset_index()

tire_comparison
# Plot this comparison



############ Cell 28
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import linregress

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

# Now call the function to analyze the data
verstappen_sectors = analyze_driver_sectors(verstappen_laps)
analyze_factors(verstappen_sectors)  # Replace `leclerc_data` with your actual dataframe
ham_sector = analyze_driver_sectors(hamilton_laps)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def analyze_time_loss(driver_data, driver='Leclerc'):
    # Filter data for the selected driver
    
    # Calculate the difference between average RPM and tire life for each lap
    driver_data['TimeLost_RPM'] = driver_data['AvgRPM'].diff().fillna(0) * -0.01  # Arbitrary factor for RPM impact
    driver_data['TimeLost_TyreLife'] = driver_data['TyreLife'].diff().fillna(0) * 0.05  # Arbitrary factor for tire degradation
    
    # Calculate total time lost per lap based on RPM and tire life
    driver_data['TimeLost'] = driver_data['TimeLost_RPM'] + driver_data['TimeLost_TyreLife']
    
    # Plot Time Lost vs Lap Number to visualize degradation over time
    plt.figure(figsize=(10, 6))
    plt.plot(driver_data['LapNumber'], driver_data['TimeLost'], label=f'Time Lost per Lap ({driver})')
    plt.xlabel('Lap Number')
    plt.ylabel('Time Lost (s)')
    plt.title(f'Time Lost due to RPM and Tyre Degradation ({driver})')
    plt.legend()
    plt.show()
    
    return driver_data

def find_optimal_pit_stop(df):
    # Estimate the point where tire life starts to significantly impact lap times
    df['TireImpact'] = df['AvgSpeed'] * df['TyreLife'] / 1000  # Simple impact function
    pit_stop_window = df[df['TireImpact'] > 50]  # Threshold for significant tire impact (adjustable)
    # Visualize potential pit stop window
    plt.figure(figsize=(10, 6))
    plt.plot(pit_stop_window['LapNumber'], pit_stop_window['TireImpact'], label='Tire Impact')
    plt.axhline(50, color='red', linestyle='--', label='Pit Stop Threshold')
    plt.xlabel('Lap Number')
    plt.ylabel('Tire Impact')
    plt.title('Optimal Pit Stop Window')
    plt.legend()
    plt.show()

    return pit_stop_window

# Example Usage:
leclerc_sectors = analyze_time_loss(leclerc_sectors, driver='Leclerc')
verstappen_sectors = analyze_time_loss(verstappen_sectors, driver='Verstappen')

# Find optimal pit stop window for both drivers
leclerc_pit_stop_window = find_optimal_pit_stop(leclerc_sectors)
verstappen_pit_stop_window = find_optimal_pit_stop(verstappen_sectors)

# 30
import pandas as pd

# Assuming you have your data loaded as DataFrame `data`
# This will be used to calculate lap times during stints, accounting for tire degradation and pit stop windows

def calculate_lap_times(data, pit_stop_window):
    """
    Calculate lap times for each stint, considering degradation and pit stop window.
    """
    lap_times = []
    
    for index, row in data.iterrows():
        # Extract data for the current lap
        lap_number = row['LapNumber']
        avg_speed = row['AvgSpeed']
        avg_throttle = row['AvgThrottle']
        avg_brake = row['AvgBrake']
        avg_rpm = row['AvgRPM']
        tyre_life = row['TyreLife']
        compound = row['Compound']
        
        # Convert LapTime to seconds (assuming LapTime is a Timedelta)
        lap_time_seconds = row['LapTime'].total_seconds()  # Convert to seconds

        # Adjust lap time based on tire degradation and other factors
        degradation_factor = 1 + (tyre_life * 0.01)  # Adjust tire degradation factor (can be tweaked)
        time_loss = (avg_rpm * 0.0001) + (avg_speed * 0.0002)  # Adjust time loss based on RPM and speed
        
        # Simulate lap time with degradation
        lap_time = lap_time_seconds * degradation_factor + time_loss
        
        # If lap number is within the pit stop window, adjust lap time (pit stop effect)
        if lap_number in pit_stop_window:
            pit_time = 20  # Simulate pit stop time (this is an example, it can be adjusted)
            lap_time += pit_time
        
        lap_times.append(lap_time)
    
    return lap_times


# Example: Simulate lap times for both drivers
leclerc_lap_times = calculate_lap_times(leclerc_sectors, pit_stop_window=[20, 40, 60])  # Example pit stop window
verstappen_lap_times = calculate_lap_times(verstappen_sectors, pit_stop_window=[50, 60, 78])  # Example pit stop window

# Now, calculate cumulative race times
leclerc_total_time = sum(leclerc_lap_times)
verstappen_total_time = sum(verstappen_lap_times)

# Compare total times and predict race position
if leclerc_total_time < verstappen_total_time:
    print("Leclerc wins the race!")
else:
    print("Verstappen wins the race!")