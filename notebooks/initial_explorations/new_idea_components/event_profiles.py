import fastf1
import pandas as pd
from typing import Dict, Union, Optional, Sequence, List, Tuple
from dataclasses import dataclass, field

# fastf1.Cache.enable_cache('/Users/nooralindeflaten/f1_ML_predictor/data/cache')



# race_analyzer.py

class RaceAnalyzer:
    def __init__(self, circuit_profile=None, driver_profiles=None, tyre_profiles=None, weather_data=None, race_control_data=None):
        """
        This class is the BRAIN. 
        It knows how to connect all the smaller modules.
        It can run analyses and simulations across drivers, cars, tracks.
        """
        self.circuit_profile = circuit_profile
        self.driver_profiles = driver_profiles
        self.tyre_profiles = tyre_profiles
        self.weather_data = weather_data
        self.race_control_data = race_control_data

    # --- 1. Basic feature building ---
    def build_features_for_lap(self, lap_data):
        """
        Given a lap, assemble all features:
        - driver aggression
        - car setup / downforce
        - circuit conditions
        - weather at lap time
        - race control status
        """
        features = {}

        driver = lap_data['Driver']
        lap_time = lap_data['LapStartTime']

        # Driver features
        if self.driver_profiles and driver in self.driver_profiles:
            features.update(self.driver_profiles[driver])
        else:
            features['AggressionScore'] = 0.5  # default safe

        # Tyre features
        if 'Compound' in lap_data:
            compound = lap_data['Compound']
            if self.tyre_profiles and compound in self.tyre_profiles:
                features.update(self.tyre_profiles[compound])
            else:
                features['BaselineDegradation'] = 0.03  # generic

        # Weather features
        if self.weather_data is not None:
            features.update(self.get_weather_at_time(lap_time))

        # Circuit features
        if self.circuit_profile is not None:
            features.update(self.circuit_profile.get_general_difficulty())

        # Race control events (yellow flag, slippery etc)
        if self.race_control_data is not None:
            features.update(self.check_race_control_flags(lap_time))

        return features

    # --- 2. Helper: Find weather conditions at a given time ---
    def get_weather_at_time(self, session_time):
        """Returns weather dict for given lap timestamp."""
        # Placeholder logic
        return {
            'TrackTemp': 30.0,
            'AirTemp': 25.0,
            'Rainfall': 0.0,
        }

    # --- 3. Helper: Check race control status ---
    def check_race_control_flags(self, session_time):
        """Returns race control events active at this time."""
        # Placeholder logic
        return {
            'IsYellowFlag': 0,
            'IsSlipperySurface': 0,
        }

    # --- 4. (Later) Add simulation tools ---
    def simulate_stint(self, driver, compound, start_lap_life=1, stint_length=20):
        """
        Simulate a stint for a driver, using the features.
        """
        pass  # Placeholder for later

    # --- 5. (Later) Add strategy evaluation ---
    def evaluate_strategy(self, pit_lap, target_driver):
        """
        Given a pit stop, evaluate the strategic outcome.
        """
        pass  # Placeholder for later

# models/profiles/event_profile.py
"""
Wraps a static CircuitProfile together with all session/season-specific data.
"""
from dataclasses import dataclass, field
from typing import Optional
import pandas as pd
from track_profile_v2 import CircuitProfile
from track_profile_v2 import MarkerProfile, CornerProfile
from event_utils import categorize_race_control_messages

@dataclass
class EventProfile:
    """
    Holds both the static circuit profile and all dynamic event data for a session.
    """
    circuit: CircuitProfile                # static track geometry & markers
    year: int                              # season year
    gp: str                                # Grand Prix name (e.g. 'Monaco')
    session: str                           # session type (e.g. 'Quali','Race')
    weather: pd.DataFrame                  # lap-by-lap weather DataFrame
    apexes: pd.DataFrame                   # corner true-apex DataFrame with ['corner','apex_distance','apex_x','apex_y']
    rcm: pd.DataFrame                      # raw race_control_messages table
    pit_loss: float                        # average pit-stop loss (seconds)
    sector_baseline: Optional[pd.DataFrame] = None  # mean/median sector times

    # Initialized post-construction
    rcm_cat: pd.DataFrame = field(init=False)
    lap_flags: pd.DataFrame = field(init=False)

    def __post_init__(self):
        # 1) Categorize race control messages
        self.rcm_cat = categorize_race_control_messages(self.rcm)

        # 2) Aggregate flags per lap
        df = self.rcm_cat.dropna(subset=['Lap'])
        lf = (
            df.groupby(['Lap','CategoryGroup'])
              .size()
              .unstack(fill_value=0)
              .reset_index()
        )
        self.lap_flags = lf

        # 3) Attach apexes to corners in circuit profile
        for row in self.apexes.itertuples():
            # find matching CornerProfile
            for cp in self.circuit.corners:
                if cp.number == row.corner:
                    cp.set_apex(row.apex_distance, row.apex_x, row.apex_y)
                    break

    def summary(self) -> str:
        """
        Brief overview of this event profile.
        """
        return (
            f"EventProfile: {self.gp} {self.year} {self.session}\n"
            f"Weather rows: {len(self.weather)} | Apexes: {len(self.apexes)}\n"
            f"RCM messages: {len(self.rcm)} | Pit loss: {self.pit_loss:.1f}s\n"
            f"Lap flags summary:\n{self.lap_flags.head()}"
        )
