import fastf1
import numpy as np
from pathlib import Path
import pandas as pd

fastf1.Cache.enable_cache('/Users/nooralindeflaten/f1_ML_predictor/data/cache')  # Enable cache for faster data loading
SAVE_PATH = Path("/Users/nooralindeflaten/f1_ML_predictor/data/processed/laps_with_weather_gaps_aggression_monaco.pkl")


def calculate_driver_aggression(car_data_df):
    """
    Calculate Driver Aggression score from lap CarData.
    
    Args:
        car_data_df (pd.DataFrame): CarData with Throttle, Brake, RPM columns.
        
    Returns:
        float: Aggression Score between 0 and 1.
    """
    # Normalize RPM (assuming max RPM ~ 15000 like F1 engines)
    car_data_df['RPM_norm'] = car_data_df['RPM'] / 15000.0
    car_data_df['RPM_norm'] = car_data_df['RPM_norm'].clip(upper=1.0)

    mean_throttle = car_data_df['Throttle'].mean()  # Usually 0–1
    # Breaks are boolean values in FastF1, to calculate aggression we can sum the True values to get a precentage
    mean_brake = car_data_df['Brake'].sum() / len(car_data_df)  # Usually 0–1
    mean_rpm = car_data_df['RPM_norm'].mean()

    aggression = (0.5 * mean_throttle) + (0.3 * mean_rpm) + (0.2 * mean_brake)

    return aggression



def batch_calculate_driver_aggression(monaco_laps_df):
    """
    Calculate driver aggression scores for all laps in Monaco dataset.
    
    Args:
        monaco_laps_df (pd.DataFrame): Clean Monaco lap data.
        
    Returns:
        pd.DataFrame: Monaco laps with new 'DriverAggressionScore' column.
    """
    # Initialize empty list for scores
    aggression_scores = []

    # Group by session and driver
    grouped = monaco_laps_df.groupby(['year', 'round', 'session_type', 'Driver'])

    for (year, round_, session_type, driver), group in grouped:
        try:
            # Load FastF1 session
            session = fastf1.get_session(year, round_, session_type)
            session.load()

            # Get all laps for the driver
            driver_laps = session.laps[session.laps['Driver'] == driver]

            for idx, lap_row in group.iterrows():
                lap_number = int(lap_row['LapNumber'])

                try:
                    lap_data = driver_laps
                    car_data = lap_data.get_car_data().add_distance()

                    score = calculate_driver_aggression(car_data)

                except Exception as e:
                    score = np.nan  # Missing lap or missing car data
                
                aggression_scores.append(score)

        except Exception as e:
            print(f"⚠️ Failed to process {year} R{round_} {session_type} {driver}: {e}")
            aggression_scores.extend([np.nan] * len(group))

    # Attach to main DataFrame
    monaco_laps_df['DriverAggressionScore'] = aggression_scores

    return monaco_laps_df
