import fastf1
fastf1.Cache.enable_cache('/Users/nooralindeflaten/f1_ML_predictor/data/cache')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
from matplotlib.collections import LineCollection
import pandas as pd


class DriverStyleSessionBased:
    """
    Class to visualize driver telemetry data in a session-based context.
    """
    def __init__(self, session: fastf1.core.Session, driver_name: str):
        self.session = session
        self.driver_name = driver_name
        self.car_data = session.laps.pick_driver(driver_name).get_car_data()
        self.track_data = session.get_track_data()
        self.circuit_info = session.get_circuit_info()
        self.apex_indices = None

    def plot_driver_style(self):
        """
        Plot the driver's telemetry data with a focus on cornering style.
        """
        # Get the apex indices
        if self.apex_indices is None:
            self.apex_indices = self.detect_apex_indices()

        # Plotting logic here...
        
        
class LapTelemetry:
    """
    Class to visualize telemetry data for a specific lap.
    """
    def __init__(self, session: fastf1.core.Session, lap_number: int):
        self.session = session
        self.lap_number = lap_number
        self.car_data = session.laps.pick_lap(lap_number).get_car_data()
        self.track_data = session.get_track_data()
        self.circuit_info = session.get_circuit_info()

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
        
        
        
    def build_brake_zones(self,car_data, brake_zone_indices):
        """
        Takes car_data and list of (start_index, end_index) tuples for brake zones.
        Returns a DataFrame of averaged telemetry data per zone.
        """
        zones = []

        # Iterate through each brake zone and compute averages for telemetry data in that zone
        for start, end in brake_zone_indices:
            zone_data = self.slice_car_data_by_distance(car_data, start, end)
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
                #**compute_telemetry_averages(zone_data)
            })
            
        return pd.DataFrame(zones)