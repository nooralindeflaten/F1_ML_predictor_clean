import os
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# Optional but recommended
import fastf1
from fastf1 import plotting as f1plot


# ----------------- Streamlit Page Config -----------------
st.set_page_config(page_title="F1 ML – Minimal Test UI", layout="wide")
st.title("🏎️ F1 ML — Minimal Test UI (sample a few laps)")
st.caption("Load a session, pick two drivers, sample a few laps each, merge nearest weather, and preview.")

# ----------------- FastF1 Cache -----------------
CACHE_DIR = Path("/Users/nooralindeflaten/f1_ML_predictor/data/cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
if fastf1 is not None:
    try:
        fastf1.Cache.enable_cache(str(CACHE_DIR))
    except Exception as e:
        st.warning(f"Could not enable FastF1 cache: {e}")

# ----------------- Helpers -----------------
def _to_timedelta_if_needed(s: pd.Series) -> pd.Series:
    try:
        if pd.api.types.is_timedelta64_dtype(s):
            return s
        # fastf1 sometimes uses object dtype but with string repr of td
        return pd.to_timedelta(s, errors="ignore")
    except Exception:
        return s

@st.cache_data(show_spinner=False)
def preprocess_laps(laps: pd.DataFrame, weather: pd.DataFrame | None) -> pd.DataFrame:
    """
    - Keep timestamp-like columns as timedelta (FastF1-friendly)
    - Convert true durations to seconds
    - Merge nearest weather row on LapStartTime
    """
    laps = laps.copy()

    for c in ["LapStartTime", "Time", "PitInTime", "PitOutTime",
              "Sector1SessionTime", "Sector2SessionTime", "Sector3SessionTime"]:
        if c in laps.columns:
            laps[c] = _to_timedelta_if_needed(laps[c])

    # Convert duration columns to seconds
    for col in ["LapTime", "Sector1Time", "Sector2Time", "Sector3Time"]:
        if col in laps.columns and pd.api.types.is_timedelta64_dtype(laps[col]):
            laps[col + "_s"] = laps[col].dt.total_seconds()
        elif col in laps.columns and col.endswith("Time") and col + "_s" not in laps.columns:
            # if already seconds, keep as-is but uniform naming
            try:
                laps[col + "_s"] = laps[col].astype(float)
            except Exception:
                pass

    laps = laps.sort_values("LapStartTime").reset_index(drop=True)

    if weather is not None and not weather.empty:
        w = weather.copy()
        if "Time" in w.columns:
            w["Time"] = _to_timedelta_if_needed(w["Time"])
            w = w.sort_values("Time").reset_index(drop=True)
            # Select a few sensible weather cols if present
            weather_cols = [c for c in w.columns if c in [
                "AirTemp", "TrackTemp", "Humidity", "Pressure", "WindSpeed", "WindDirection", "Rainfall", "Time"
            ]]
            w = w[weather_cols]
            laps = pd.merge_asof(laps, w, left_on="LapStartTime", right_on="Time", direction="nearest")
    return laps

@st.cache_data(show_spinner=True)
def load_session(year: int, round_: int, sess: str):
    if fastf1 is None:
        raise RuntimeError("fastf1 not available. Install fastf1.")
    s = fastf1.get_session(year, round_, sess)
    s.load(telemetry=True, laps=True, weather=True)
    return s
@st.cache_data(show_spinner=False)
def sample_laps(_session, drivers: list[str], n_per_driver: int = 3) -> pd.DataFrame:
    """Return n_per_driver earliest timed laps per selected driver."""
    laps = _session.laps.copy()   # <-- use the session you pass in
    keep = laps[laps["LapTime"].notna() & laps["Driver"].notna()]
    if drivers:
        keep = keep[keep["Driver"].isin(drivers)]  # <-- was `in`, needs `.isin`
    samples = (
        keep.sort_values(["Driver", "LapNumber"])
            .groupby("Driver", as_index=False)
            .head(max(1, n_per_driver))
            .copy()
    )
    # Add session descriptors from the session object
    samples["Year"] = _session.event.year
    samples["Round"] = _session.event.RoundNumber
    samples["SessionType"] = _session.name.upper()
    return samples

@st.cache_data(show_spinner=False)
def df_head(df: pd.DataFrame, n=50):
    return df.head(n)

# ----------------- UI: Session & Driver Selection -----------------
with st.sidebar:
    st.header("⚙️ Controls")
    colA, colB = st.columns(2)
    year = colA.number_input("Year", min_value=2018, max_value=2025, value=2023, step=1)
    rnd  = colB.number_input("Round", min_value=1, max_value=25, value=7, step=1)
    sess = st.selectbox("Session", ["R","Q","SQ","FP1","FP2","FP3"], index=0,
                        help="Race (R), Qualifying (Q), Sprint Quali (SQ), Practices")

# Load session lazily
try:
    session = load_session(int(year), int(rnd), sess)
except Exception as e:
    st.error(f"Failed to load session: {e}")
    st.stop()

laps_raw = session.laps
weather  = session.weather_data

# Populate drivers from session
drivers = sorted([d for d in laps_raw["Driver"].dropna().unique().tolist()])
preselect = drivers[:2] if len(drivers) >= 2 else drivers

with st.sidebar:
    sel_drivers = st.multiselect("Drivers", drivers, default=preselect)
    n_laps = st.slider("Laps per driver", 1, 10, 3)

if not sel_drivers:
    st.info("Select at least one driver in the sidebar.")
    st.stop()

# ----------------- Build sample & merge weather -----------------
samples = sample_laps(session, sel_drivers, n_per_driver=n_laps)
merged  = preprocess_laps(samples, weather)

st.subheader("Sampled laps (merged with nearest weather)")
st.dataframe(df_head(merged, 100))

# ----------------- Charts -----------------
# Lap Time vs LapNumber
if {"Driver", "LapNumber"}.issubset(merged.columns) and any(c.endswith("LapTime_s") for c in merged.columns):
    lap_col = "LapTime_s" if "LapTime_s" in merged.columns else [c for c in merged.columns if c.endswith("LapTime_s")][0]
    fig = px.line(
        merged.sort_values(["Driver", "LapNumber"]),
        x="LapNumber", y=lap_col, color="Driver",
        markers=True, hover_data=["Compound", "Stint", "TyreLife", "TrackTemp" if "TrackTemp" in merged.columns else None],
        title="Lap Time (s) vs Lap Number"
    )
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Need Driver, LapNumber, and LapTime_s to plot lap pace.")

# By Compound median
if {"Driver", "Compound"}.issubset(merged.columns) and "LapTime_s" in merged.columns:
    agg = merged.groupby(["Driver", "Compound"], dropna=False)["LapTime_s"].median().reset_index(name="MedianLap_s")
    fig2 = px.bar(agg, x="Driver", y="MedianLap_s", color="Compound", barmode="group",
                  title="Median Lap Time by Compound (sampled laps)")
    st.plotly_chart(fig2, use_container_width=True)

st.divider()

# ----------------- Optional: Inspect a single lap's telemetry/pos quickly -----------------
with st.expander("🔬 Inspect one lap's telemetry & position (on-demand)"):
    col1, col2 = st.columns(2)
    d_choice = col1.selectbox("Driver", sel_drivers)
    available_laps = merged.loc[merged["Driver"] == d_choice, "LapNumber"].astype(int).tolist()
    l_choice = col2.selectbox("LapNumber", available_laps)

    if st.button("Load car/pos for selected lap"):
        try:
            # Reload session with telemetry (cached by fastf1)
            s_full = fastf1.get_session(int(year), int(rnd), sess)
            s_full.load(telemetry=True, laps=True, weather=True)
            lap = s_full.laps[(s_full.laps.Driver == d_choice) & (s_full.laps.LapNumber == int(l_choice))]
            if lap.empty:
                st.warning("Lap not found in full session load.")
            else:
                lap_obj = lap.iloc[0]
                car = lap_obj.get_car_data(with_telemetry=True)
                pos = lap_obj.get_pos_data()
                # Normalize dtypes
                for df in (car, pos):
                    if "SessionTime" in df.columns:
                        df["SessionTime"] = pd.to_timedelta(df["SessionTime"])
                # quick charts
                c1, c2 = st.columns(2)
                if set(["Distance", "Speed"]).issubset(car.columns):
                    fig3 = px.line(car, x="Distance", y="Speed", title=f"{d_choice} – Speed vs Distance (Lap {l_choice})")
                    c1.plotly_chart(fig3, use_container_width=True)
                if set(["X", "Y"]).issubset(pos.columns):
                    fig4 = go.Figure()
                    fig4.add_trace(go.Scatter(x=pos["X"], y=pos["Y"], mode="lines", name="Track"))
                    fig4.update_layout(title=f"{d_choice} – XY Trace (Lap {l_choice})", xaxis_title="X", yaxis_title="Y", yaxis_scaleanchor="x", yaxis_scaleratio=1)
                    c2.plotly_chart(fig4, use_container_width=True)
                with st.expander("Raw car/pos head"):
                    st.write(car.head(10))
                    st.write(pos.head(10))
        except Exception as e:
            st.error(f"Failed to load telemetry/pos: {e}")

st.caption("Tip: This app only samples a few laps to stay snappy. Use the expander to peek at full telemetry for one lap.")
