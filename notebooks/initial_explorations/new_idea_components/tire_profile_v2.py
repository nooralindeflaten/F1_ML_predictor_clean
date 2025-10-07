# models/baseline/tire_baseline_adjusted.py
"""
Enhanced tyre baseline with per-lap evolving degradation,
DriverProfile integration, dynamic weather effects,
and support for custom Pirelli degradation curves.
"""
import numpy as np
import pandas as pd
from typing import Dict, Union, Optional, Sequence
import fastf1
from driver_profile_v2 import DriverProfile
fastf1.Cache.enable_cache('/Users/nooralindeflaten/f1_ML_predictor/data/cache')

# --- Default static base degradation rates; can be overridden ---
DEFAULT_TIRE_BASELINES: Dict[str, Dict[str, Union[float, int]]] = {
    'SOFT':   {'base_laptime': 78.0, 'deg_per_lap': 0.08, 'max_laps': 25},
    'MEDIUM': {'base_laptime': 79.5, 'deg_per_lap': 0.05, 'max_laps': 40},
    'HARD':   {'base_laptime': 81.0, 'deg_per_lap': 0.03, 'max_laps': 55},
}


def adjust_degradation(
    base_deg: Union[float, np.ndarray],
    driver_aggression: float,
    wet_performance: float,
    track_temp: float,
    rain_intensity: float
) -> Union[float, np.ndarray]:
    """
    Adjust base_deg (scalar or array) by driver and weather factors.

    Args:
      base_deg: float or np.ndarray of per-lap base degradation rates
      driver_aggression: 0-1
      wet_performance: 0-1
      track_temp: °C
      rain_intensity: 0-1

    Returns:
      Adjusted degradation rate(s) matching base_deg shape.
    """
    # Driver factor: ±30% around neutral
    driver_factor = 1.0 + (driver_aggression - 0.5) * 0.6
    # Wet factor: reduce wear in wet by up to 50% proportional to wet_performance
    wet_factor = 1.0 - rain_intensity * (wet_performance * 0.5)
    # Temperature effect: +2% per °C above 28, -1% per °C below 28
    delta = track_temp - 28.0
    temp_factor = 1.0 + (0.02 * max(0, delta) - 0.01 * max(0, -delta))

    return np.array(base_deg) * driver_factor * wet_factor * temp_factor


def get_adjusted_laptimes(
    compound: str,
    stint_length: int,
    driver_profile: Optional[DriverProfile] = None,
    driver_aggression: Optional[float] = None,
    wet_performance: Optional[float] = None,
    track_temp: float = 30.0,
    rain_intensity: float = 0.0,
    deg_accel: float = 0.0,
    custom_baselines: Optional[pd.DataFrame] = None,
    custom_deg_curve: Optional[Sequence[float]] = None
) -> pd.DataFrame:
    """
    Generate a per-lap degradation curve using either static or custom Pirelli rates.

    Args:
      compound: 'SOFT','MEDIUM','HARD'
      stint_length: laps to simulate
      driver_profile: optional DriverProfile
      driver_aggression, wet_performance: overrides if no profile
      track_temp, rain_intensity: weather inputs
      deg_accel: additional per-lap % increase of adjusted degradation
      custom_baselines: DataFrame indexed by compound ['base_laptime','deg_per_lap','max_laps']
      custom_deg_curve: sequence of Pirelli base_deg values per lap

    Returns:
      DataFrame with columns ['Lap','BaseDeg','RawAdjDeg','AdjDeg','LapTime']
    """
    # Extract driver inputs
    if driver_profile:
        aggr = driver_profile.aggression_score
        wetp = driver_profile.wet_performance_score
    else:
        if driver_aggression is None or wet_performance is None:
            raise ValueError("Provide driver_profile or both driver_aggression and wet_performance")
        aggr = driver_aggression
        wetp = wet_performance

    # Load baseline params
    if custom_baselines is not None:
        if compound not in custom_baselines.index:
            raise KeyError(f"Compound '{compound}' missing in custom_baselines")
        params = custom_baselines.loc[compound]
        base = float(params['base_laptime'])
        default_deg = float(params['deg_per_lap'])
        max_laps = int(params.get('max_laps', stint_length))
    else:
        if compound not in DEFAULT_TIRE_BASELINES:
            raise ValueError(f"Compound '{compound}' not found")
        params = DEFAULT_TIRE_BASELINES[compound]
        base = params['base_laptime']
        default_deg = params['deg_per_lap']
        max_laps = params['max_laps']

    # Determine laps
    total_laps = min(stint_length, max_laps)
    laps = np.arange(1, total_laps + 1)

    # Build base_deg array (from custom curve or flat default)
    if custom_deg_curve is not None:
        arr = np.array(custom_deg_curve)
        if arr.size < total_laps:
            raise ValueError("custom_deg_curve shorter than stint_length")
        base_deg_series = arr[:total_laps]
    else:
        base_deg_series = np.full(total_laps, default_deg)

    # Compute raw adjusted degradation (before accel)
    raw_adj = adjust_degradation(
        base_deg_series, aggr, wetp, track_temp, rain_intensity
    )
    # Apply per-lap accel factor
    if deg_accel:
        accel_factors = 1 + deg_accel * (laps - 1)
        adj_deg = raw_adj * accel_factors
    else:
        adj_deg = raw_adj

    # Compute lap times: base + cumulative previous deg
    cumulative_deg = np.concatenate(([0], np.cumsum(adj_deg)[:-1]))
    lap_times = base + cumulative_deg

    df = pd.DataFrame({
        'Lap': laps,
        'BaseDeg': base_deg_series,
        'RawAdjDeg': raw_adj,
        'AdjDeg': adj_deg,
        'LapTime': lap_times
    })
    return df


# Example: load custom Pirelli curve and use:
# pirelli_curve = pd.read_csv('pirelli_deg_curve.csv')['deg_per_lap']
# df = get_adjusted_laptimes('SOFT', 30, driver_profile=dp,
#                             custom_deg_curve=pirelli_curve)
