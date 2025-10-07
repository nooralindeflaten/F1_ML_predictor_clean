# models/profiles/driver_telemetry_profiler.py
"""
Enhanced DriverTelemetryProfiler with robust corner detection,
rolling-window features, and distributional stats.
"""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer
import fastf1
fastf1.Cache.enable_cache('/Users/nooralindeflaten/f1_ML_predictor/data/cache')


def detect_apex_indices(car_data: pd.DataFrame, window_m: float = 30) -> pd.Series:
    """
    For each nominal corner distance, find the index of the min-speed point
    within ±window_m meters: the true apex.
    Returns a Series of apex indices keyed by corner_number.
    """
    apex_indices = {}
    for _, corner in car_data[['Number', 'Distance']].drop_duplicates().iterrows():
        dist = corner['Distance']
        mask = car_data['Distance'].between(dist - window_m, dist + window_m)
        segment = car_data[mask]
        if segment.empty:
            continue
        # apex = row with min speed
        apex_idx = segment['Speed'].idxmin()
        apex_indices[int(corner['Number'])] = apex_idx
    return pd.Series(apex_indices)


def compute_rolling_features(df: pd.DataFrame, col: str, dt_col: str, win_secs: float):
    """
    Compute rolling std and max of derivative for a given telemetry column.
    """
    dt = df[dt_col].diff().fillna(0.0)
    deriv = df[col].diff().fillna(0.0) / dt.replace(0, np.nan)
    win = max(1, int(win_secs / dt.median()))
    return {
        f"{col}_roll_std_{int(win_secs)}s": df[col].rolling(win).std(),
        f"{col}_peak_deriv_{int(win_secs)}s": deriv.rolling(win).max()
    }

def get_corner_segment(self, window_m=30):
    segments = []
    for corner in self.circuit.corners:
        dist = corner.distance
        # build a mask on the Distance column
        d = self.car_data['Distance']
        mask = d.between(dist - window_m, dist + window_m)
        seg  = self.car_data.loc[mask]
        if seg.empty:
            continue
        entry = seg[seg['Distance'] <= dist]
        exit  = seg[seg['Distance'] >= dist]
        segments.append({
          'corner':      corner.number,
          'entry_speed': entry['Speed'].mean(),
          'apex_speed':  seg['Speed'].min(),
          'exit_speed':  exit['Speed'].mean(),
        })
    return pd.DataFrame(segments)


@dataclass
class DriverTelemetryProfiler:
    car_data: pd.DataFrame
    corner_info: pd.DataFrame        # must contain 'corner_number', 'Distance'
    throttle_threshold: float = 80.0
    scaler: QuantileTransformer = field(default_factory=lambda: QuantileTransformer(n_quantiles=100, output_distribution='uniform'))
    _profile_raw: dict = field(init=False, default_factory=dict)

    def __post_init__(self):
        # ensure sorted and necessary columns
        self.car_data = self.car_data.sort_values('SessionTime').reset_index(drop=True)
        for col in ['Speed', 'Throttle', 'Brake', 'SessionTime']:
            if col not in self.car_data.columns:
                raise ValueError(f"Missing telemetry column: {col}")

    def get_corner_segments(self, window_m: float = 20) -> pd.DataFrame:
        """
        Slice around each apex (min speed) ± window_m meters,
        compute entry/exit speeds, and corner shape metrics.
        """
        
        segments = []
        for _, corner in self.corner_info.iterrows():
            dist = corner['Distance']
            slice_data = self.car_data[self.car_data['Distance'].between(dist - window_m, dist + window_m)].copy()
            if slice_data.empty:
                continue
            entry = slice_data[slice_data['Distance'] < dist]
            exit = slice_data[slice_data['Distance'] > dist]
            
            segments.append({
                'corner_number': corner['Number'],
                'entry_speed': entry['Speed'].quantile(0.9),
                'exit_speed': exit['Speed'].quantile(0.1),
                'apex_speed': slice_data['Speed'].min(),
                'corner_width': slice_data['Distance'].max() - slice_data['Distance'].min(),
            })
        return pd.DataFrame(segments)

    def compute_basic_scores(self) -> dict:
        """Compute raw feature scores before normalization."""
        data = self.car_data
        # throttle ramp: mean positive diff per second
        dt = data['SessionTime'].diff().fillna(0.001)
        throttle_diff = data['Throttle'].diff().fillna(0.0) / dt
        self._profile_raw['ThrottleRamp'] = throttle_diff[throttle_diff > 0].quantile(0.75)
        # brake aggression: percentile of brake pedal
        self._profile_raw['BrakeAggression'] = data['Brake'].sum() / len(data)
        # gear aggression: mean gear
        if 'nGear' in data:
            self._profile_raw['GearAggression'] = data['nGear'].mean()
        # rpm aggression
        if 'RPM' in data:
            self._profile_raw['RPMAggression'] = data['RPM'].mean()
        # corner attack: ratio exit/apex averaged
        corners = self.get_corner_segments()
        if not corners.empty:
            ratios = corners['exit_speed'] / corners['apex_speed']
            self._profile_raw['CornerAttack'] = ratios.quantile(0.5)
        else:
            self._profile_raw['CornerAttack'] = 0.5
        # line risk: spread in apex positions
        if 'Lat' in data:
            self._profile_raw['LineRisk'] = data['Lat'].rolling(int(1/dt.median())).std().mean()
        else:
            self._profile_raw['LineRisk'] = 0.5
        # acceleration spike
        speed_diff = data['Speed'].diff().fillna(0.0)
        self._profile_raw['AccSpike'] = np.abs(speed_diff).quantile(0.75)
        return self._profile_raw

    def normalize_scores(self) -> dict:
        """Normalize raw scores into 0–1 via pre-fit QuantileTransformer."""
        raw_vals = np.array(list(self._profile_raw.values())).reshape(-1, 1)
        norm = self.scaler.fit_transform(raw_vals).flatten()
        return dict(zip(self._profile_raw.keys(), norm.tolist()))

    def generate_profile(self) -> dict:
        """Full pipeline: compute raw then normalized scores."""
        self.compute_basic_scores()
        return self.normalize_scores()

    def compute_total_aggression(self, profile: dict, weights: dict = None) -> float:
        """Weighted sum of normalized features."""
        if weights is None:
            weights = {
                'ThrottleRamp': 0.3,
                'BrakeAggression': 0.2,
                'GearAggression': 0.05,
                'RPMAggression': 0.1,
                'CornerAttack': 0.2,
                'LineRisk': 0.1,
                'AccSpike': 0.05,
            }
        total = sum(profile.get(k, 0) * w for k, w in weights.items())
        return total / sum(weights.values())


def main(laps, circuit,session):
    calculated = []
    for _, lap in laps.iterlaps():
        try:
            print("getting car data")
            car_data = lap.get_car_data().add_distance()
            car_data['SessionTime'] = pd.to_timedelta(car_data['SessionTime'])
            profiler = DriverTelemetryProfiler(car_data,circuit)
            print('profiler')
            profile = profiler.generate_profile()
            total_score = profiler.compute_total_aggression(profile)
            print(total_score)
            calculated.append({
                'total_score': total_score,
                **lap,
                **profile
            })
        except Exception as e:
            print('Error')
    return pd.DataFrame(calculated)


if __name__=="__main__":
    session = fastf1.get_session(2023,'monaco','R')
    session.load()
    laps = session.laps[session.laps['Driver'] == 'VER']
    circuit = session.get_circuit_info().corners
    main(laps,circuit,session)