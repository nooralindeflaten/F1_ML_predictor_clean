# models/profiles/circuit_profile.py
"""
Defines static track geometry and per-event layers for F1 circuits.
"""
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any, Optional
import fastf1
import pandas as pd
import pickle
from pathlib import Path
import json
import os

# Enable FastF1 cache
fastf1.Cache.enable_cache('/Users/nooralindeflaten/f1_ML_predictor/data/cache')

class CircuitCornerProfiler:
    def __init__(self, corner_df, apex_df=None, marshall_df=None):
        self.corner_df = corner_df.copy()
        self.apex_df = apex_df.copy() if apex_df is not None else pd.DataFrame()
        self.marshall_df = marshall_df.copy() if marshall_df is not None else pd.DataFrame()

    def classify_corner(self, apex_speed):
        if pd.isna(apex_speed):
            return 'Unknown'
        if apex_speed < 80:
            return 'Slow'
        elif apex_speed < 140:
            return 'Medium-speed'
        else:
            return 'High-speed'

    def classify_corner_gear(self, apex_gear):
        if pd.isna(apex_gear):
            return 'Unknown'
        if apex_gear < 3:
            return 'Low'
        elif apex_gear < 5:
            return 'Medium'
        else:
            return 'High'

    def classify_corner_type(self, corner_angle):
        if abs(corner_angle) > 120:
            return 'hair_pin'
        elif abs(corner_angle) > 60:
            return 'tight'
        elif abs(corner_angle) > 30:
            return 'medium'
        else:
            return 'high_speed'

    def find_flag_zone(self, dist):
        if self.marshall_df.empty:
            return None
        diffs = abs(self.marshall_df['Distance'] - dist)
        return self.marshall_df.loc[diffs.idxmin(), 'Number']

    def enrich_corners(self):
        df = self.corner_df.copy()

        # --- Merge apex data if present ---
        if not self.apex_df.empty:
            df = df.merge(
                self.apex_df[['Corner', 'ApexDist', 'ApexX', 'ApexY', 'ApexSpeed','ApexnGear']],
                how='left', left_on='Number', right_on='Corner'
            )

        # --- Add corner classification ---
        df['CornerType'] = df['ApexSpeed'].apply(self.classify_corner)
        df['CornerGear'] = df['ApexnGear'].apply(self.classify_corner_gear)
        df['CornerClass'] = df['Angle'].apply(self.classify_corner_type)

        # --- Match to flag zones ---
        if not self.marshall_df.empty:
            df['FlagZone'] = df['Distance'].apply(self.find_flag_zone)

        self.corner_df = df
        return df

    def get_profile(self):
        return self.corner_df

    def to_dict(self,df):
        corner_list = []
        for _, corner in df.iterrows():
            corner_list.append({
                'Corner': corner['Corner'],
                'X': corner['X'],
                'Y': corner['Y'],
                'Distance': corner['Distance'],
                'Angle': corner['Angle'],
                'ApexDist': corner['ApexDist'],
                'ApexX': corner['ApexX'],
                'ApexY': corner['ApexY'],
                'CornerType': corner['CornerType'],
                'CornerGear': corner['CornerGear'],
                'CornerClass': corner['CornerClass'],
                'FlagZone': corner['FlagZone']
            })
        return corner_list

class CircuitProfileV2:
    def __init__(
        self,
        circuit_name: str,
        rotation: float,
        marshal_sectors: pd.DataFrame,
        corners
        ):
        self.circuit_name = circuit_name
        self.rotation = rotation
        self.marshal_sectors = marshal_sectors
        self.corners = corners

    def marshal_to_dict(self,ms):
        marshal = []
        for sector in ms:
            marshal.append({
                'marshal_sector': sector['Number'],
                'X': sector['X'],
                'Y': sector['Y'],
                'Distance': sector['Distance'],
                'Angle': sector['Angle']   
            })
        return marshal

    def to_dict(self):
        return {
            "circuit_name": self.circuit_name,
            "marshal_sectors": [],
            "corners": self.corners,
            "rotation": self.rotation
        }


def infer_apexes_per_lap(session, window=30):
    records = []
    track_len = session.laps.pick_quicklaps().iloc[0]\
        .get_telemetry().add_distance()['Distance'].max()
    
    quick_laps = session.laps.pick_quicklaps().iloc[0:5]

    for _, lap in quick_laps.iterlaps():
        tel = lap.get_telemetry().add_distance().add_relative_distance()
        tel['AbsDist'] = tel['RelativeDistance'] * track_len
        for c in session.get_circuit_info().corners.itertuples():
            mask = tel['AbsDist'].between(c.Distance - window,
                                          c.Distance + window)
            seg = tel.loc[mask]
            if seg.empty: 
                continue
            idx = seg['Speed'].idxmin()
            records.append({
                'Driver': lap.Driver,
                'LapNumber': lap.LapNumber,
                'Corner': c.Number,
                'ApexDist': seg.at[idx, 'AbsDist'],
                'ApexX':     seg.at[idx, 'X'],
                'ApexY':     seg.at[idx, 'Y'],
                'ApexSpeed': seg.at[idx, 'Speed'],
                'ApexThrottle': seg.at[idx, 'Throttle'],
                'ApexBrake': seg.at[idx, 'Brake'],
                'ApexRPM': seg.at[idx, 'RPM'],
                'ApexnGear': seg.at[idx, 'nGear'],
            })
    return pd.DataFrame(records)

def build_profile_save(session, OUTPUT_FOLDER, year, circuit_name):
    circuit_info = session.get_circuit_info()
    corner_df = circuit_info.corners
    marshall_df = circuit_info.marshal_lights
    print(f"💾 Loading apexes")
    df_aps = infer_apexes_per_lap(session)
    true_aps = (
        df_aps
        .groupby('Corner')
        .agg({'ApexDist':'median','ApexX':'median','ApexY':'median','ApexSpeed':'median','ApexThrottle':'median','ApexBrake':'median','ApexRPM':'median','ApexnGear':'median'})
        .reset_index()
    )
    apex_df = true_aps
    print(f"🚀 Building corner profile")
    profiler = CircuitCornerProfiler(corner_df=corner_df,apex_df=apex_df, marshall_df=marshall_df)
    print(f"🚗Enrich corners")
    cp = profiler.enrich_corners()
    cp_list = profiler.to_dict(cp)
    marshal_sectors = pd.DataFrame(circuit_info.marshal_sectors)
    circuit_profile = CircuitProfileV2(circuit_name,circuit_info.rotation,marshal_sectors,cp_list)

    # Save the profile to a json file
    out_put_path = OUTPUT_FOLDER / f"{year}_{circuit_name}_circuit_profile.json"
    with open(out_put_path, "w") as f:
        json.dump(circuit_profile.to_dict(), f, indent=4)

def main():
    OUTPUT_FOLDER = Path("/Users/nooralindeflaten/f1_ML_predictor/data/processed/circuit_profiles")
    years = [2019, 2020, 2021, 2022, 2023]
    for year in years:
        for round_number in range(1, 23):
            try:
                print(f"\n📍 Loading session for {year} Round {round_number}...")
                session = fastf1.get_session(year, round_number, 'R')
                session.load()
                circuit_name = session.event['EventName'].lower().replace(" ", "_")
                build_profile_save(session, OUTPUT_FOLDER, year, circuit_name)
                print(f"✅ Saved circuit profile for {year} {circuit_name}")
            except Exception as e:
                print(f"❌ Failed for {year} Round {round_number}: {e}")

if __name__== '__main__':
    main()
