# ui/f1_dark_telemetry_anim_streamlit.py
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import fastf1
from fastf1.core import Laps

# ===================== CONFIG (defaults; you can tweak in sidebar) =====================
YEAR   = 2024
EVENT  = "Singapore"  # or a round number if you like, but here we'll use the event name
SESSION= "R"          # "R" (Race), "Q", "SQ", "FP1"...
DRIVERS = {
    "VER": {"color": "#1E41FF", "label": "Verstappen"},
    "LEC": {"color": "#DC0000", "label": "Leclerc"},
}
LAPS_TO_ANIMATE   = 30       # animate first N laps that both drivers complete
FPS_DEFAULT       = 30       # playback fps
DT_DEFAULT        = 0.20     # seconds per animation step in data grid
TAIL_SECONDS_DEF  = 12.0     # trail length behind car
LAPTIME_REVEAL_DELAY = 4.0   # seconds after lap end before we print the laptime
CACHE_DIR         = "/Users/nooralindeflaten/f1_ML_predictor/data/cache/"
TELEM_WINDOW_S    = 55.0     # seconds shown in the scrolling telemetry window

# Pirelli compound colors
COMPOUND_COLORS = {
    "SOFT":         "#FF1801",
    "MEDIUM":       "#F7D02C",
    "HARD":         "#F2F2F2",
    "INTERMEDIATE": "#43B02A",
    "WET":          "#00A3E0",
}
def compound_color(name: str) -> str:
    if not isinstance(name, str):
        return "#9CA3AF"
    return COMPOUND_COLORS.get(name.strip().upper(), "#9CA3AF")

# ===================== STREAMLIT PAGE =====================
st.set_page_config(page_title="F1 – Dark Telemetry (Streamlit)", layout="wide")
st.title("🏁 F1 Dark Telemetry — Streamlit")
st.caption("Left: live on-track dots + trails • Right: scrolling Speed & Throttle • Bottom: lap times reveal")

# ---- Sidebar controls ----
with st.sidebar:
    st.subheader("Session")
    year = st.number_input("Year", 2018, 2025, YEAR, step=1)
    event_name = st.text_input("Event name", EVENT)
    sess = st.selectbox("Session", ["R", "Q", "SQ", "FP1", "FP2", "FP3"], index=0)

    st.subheader("Drivers")
    # default two codes from config; you can change if needed
    d1 = st.text_input("Driver 1 code", "VER")
    d2 = st.text_input("Driver 2 code", "LEC")

    # style / playback
    st.subheader("Playback")
    fps = st.slider("FPS", 5, 60, FPS_DEFAULT, 1)
    dt  = st.slider("Sampling step Δt (s)", 0.05, 0.5, DT_DEFAULT, 0.05)
    tail_sec = st.slider("Trail length (s)", 3.0, 20.0, TAIL_SECONDS_DEF, 0.5)
    telem_window = st.slider("Telemetry window (s)", 15.0, 90.0, TELEM_WINDOW_S, 5.0)
    laps_to_show = st.slider("Laps to animate", 5, 60, LAPS_TO_ANIMATE, 1)

# ---- FastF1 cache ----
Path(CACHE_DIR).mkdir(parents=True, exist_ok=True)
fastf1.Cache.enable_cache(CACHE_DIR)

@st.cache_data(show_spinner=True)
def load_session(_year: int, _event: str, _sess: str):
    s = fastf1.get_session(_year, _event, _sess)
    s.load(telemetry=True, weather=False)
    return s

session = load_session(int(year), event_name, sess)

# ----------------- Helpers -----------------
def build_driver_stream(session, driver_code: str):
    laps = session.laps.pick_driver(driver_code)
    laps = laps[laps['LapTime'].notna()].copy()
    if laps.empty:
        return None, None

    # Car: add distance here (safe)
    car = laps.get_car_data()             # has SessionTime, Speed, Throttle, Brake, nGear, RPM, DRS
    car['SessionTime'] = pd.to_timedelta(car['SessionTime'])
    car = car.add_distance()              # Distance from speed

    # Position: DO NOT call .add_distance() here
    pos = laps.get_pos_data()             # has X, Y, Z, SessionTime
    if pos is None or pos.empty:
        # no GPS for this driver/session; bail gracefully
        return None, None
    pos['SessionTime'] = pd.to_timedelta(pos['SessionTime'])

    # Merge on SessionTime (stable across the whole session)
    merged = pd.merge_asof(
        pos.sort_values('SessionTime'),
        car.sort_values('SessionTime'),
        on='SessionTime',
        direction='nearest',
        tolerance=pd.Timedelta('50ms')
    )

    keep = ['SessionTime','X','Y','Speed','Throttle','Brake','nGear','RPM','DRS','Distance']
    merged = merged[[c for c in keep if c in merged.columns]].dropna(subset=['X','Y']).copy()
    merged['t_s'] = (merged['SessionTime'] - merged['SessionTime'].iloc[0]).dt.total_seconds()

    # Attach lap info on LapStartTime (asof backward)
    lp = laps[['LapNumber','LapStartTime','LapTime','Compound']].copy()
    lp['lap_start_s'] = lp['LapStartTime'].dt.total_seconds()
    lp['lap_end_s']   = lp['lap_start_s'] + lp['LapTime'].dt.total_seconds()

    merged = pd.merge_asof(
        merged.sort_values('SessionTime'),
        lp.sort_values('LapStartTime'),
        left_on='SessionTime', right_on='LapStartTime',
        direction='backward'
    )
    for col in ['LapNumber', 'Compound', 'lap_start_s', 'lap_end_s']:
        merged[col] = merged[col].ffill()
    merged = merged[merged['LapNumber'].notna()].copy()
    merged['LapNumber'] = merged['LapNumber'].astype(int)

    return merged, laps

# Build streams for selected drivers
driver_meta = {
    d1: {"color": DRIVERS.get(d1, {"color":"#3B82F6","label": d1}).get("color"), "label": DRIVERS.get(d1, {"label": d1}).get("label")},
    d2: {"color": DRIVERS.get(d2, {"color":"#EF4444","label": d2}).get("color"), "label": DRIVERS.get(d2, {"label": d2}).get("label")},
}
streams = {}
lap_tables = {}

for code in [d1, d2]:
    df, laps = build_driver_stream(session, code)
    if df is None or df.empty:
        st.error(f"No laps/telemetry available for {code} in {year} {event_name} {sess}.")
        st.stop()
    streams[code] = df
    lap_tables[code] = laps[['LapNumber','LapTime','Compound','LapStartTime']].copy()

# Build time window: common start to common end after N laps for both drivers
def end_time_for_first_n_laps(laps: pd.DataFrame, n: int) -> float:
    lp = laps[laps['LapTime'].notna()].head(n)
    if lp.empty:
        return np.inf
    end = lp['LapStartTime'] + lp['LapTime']
    return end.max().total_seconds()

t_min = max(df['t_s'].min() for df in streams.values())
t_end_candidates = [end_time_for_first_n_laps(lap_tables[code], laps_to_show) for code in streams]
t_max = min(min(df['t_s'].max() for df in streams.values()), min(t_end_candidates))

# Fixed time grid (uniform sampling for animation)
t_grid = np.arange(t_min, t_max, dt)
TRAIL_LEN = int(tail_sec / dt)

def interp_series(df: pd.DataFrame, col: str, t_grid: np.ndarray) -> np.ndarray:
    if col not in df:
        return np.full_like(t_grid, np.nan, dtype=float)
    x = df['t_s'].to_numpy()
    y = df[col].to_numpy()
    return np.interp(t_grid, x, y)

# Precompute per-driver arrays on the grid
for code, df in streams.items():
    g = pd.DataFrame({'t_s': t_grid})
    for col in ['X','Y','Speed','Throttle']:
        g[col] = interp_series(df, col, t_grid)
    # nearest-value sampling for categorical-ish columns
    x = df['t_s'].to_numpy()
    idx = np.clip(np.searchsorted(x, t_grid, side='right')-1, 0, len(x)-1)
    g['LapNumber'] = df['LapNumber'].to_numpy()[idx]
    g['Compound']  = df['Compound'].to_numpy()[idx]
    g['lap_end_s'] = df['lap_end_s'].to_numpy()[idx]
    streams[code] = g

# Track bounds & outline
all_x = np.concatenate([streams[c]['X'].values for c in streams])
all_y = np.concatenate([streams[c]['Y'].values for c in streams])
pad = max((np.nanmax(all_x)-np.nanmin(all_x)), (np.nanmax(all_y)-np.nanmin(all_y))) * 0.06

ref_code = list(streams.keys())[0]
track_outline = streams[ref_code][['X','Y']].iloc[::10].to_numpy()

# =============== Live rendering helpers (one frame) ===============
def render_frame(frame_idx: int) -> go.Figure:
    """Build a single Plotly figure for the current frame across both drivers."""
    t = float(t_grid[frame_idx])
    left = max(t_grid[0], t - telem_window)

    fig = make_subplots(
        rows=2, cols=2,
        specs=[[{"type":"xy"}, {"type":"xy"}],
               [{"colspan": 2, "type":"table"}, None]],
        column_widths=[0.58, 0.42],
        vertical_spacing=0.1
    )

    # ---- Left: track (outline + dots + trails) ----
    fig.add_trace(go.Scattergl(
        x=track_outline[:,0], y=track_outline[:,1], mode="lines",
        line=dict(width=1), opacity=0.28, name="track", hoverinfo="skip"
    ), row=1, col=1)

    for code, meta in driver_meta.items():
        df = streams[code]
        color = meta["color"]
        label = meta["label"]
        j0 = max(0, frame_idx - TRAIL_LEN)

        fig.add_trace(go.Scattergl(
            x=df["X"].iloc[j0:frame_idx+1], y=df["Y"].iloc[j0:frame_idx+1],
            mode="lines", line=dict(width=3, color=color),
            name=f"{label} trail", hoverinfo="skip", showlegend=False
        ), row=1, col=1)

        fig.add_trace(go.Scattergl(
            x=[df["X"].iloc[frame_idx]], y=[df["Y"].iloc[frame_idx]],
            mode="markers", marker=dict(size=10, color=color),
            name=f"{label}", hoverinfo="skip"
        ), row=1, col=1)

        # small compound square near car (offset a bit)
        comp = str(df["Compound"].iloc[frame_idx])
        fig.add_trace(go.Scattergl(
            x=[df["X"].iloc[frame_idx] + 2.5],
            y=[df["Y"].iloc[frame_idx] + 2.5],
            mode="markers",
            marker=dict(size=12, color=compound_color(comp), symbol="square"),
            name=f"{label} tyre", hoverinfo="skip", showlegend=False
        ), row=1, col=1)

        # lap label near car
        fig.add_trace(go.Scattergl(
            x=[df["X"].iloc[frame_idx] - 3.0],
            y=[df["Y"].iloc[frame_idx] - 3.0],
            mode="text", text=[f"Lap {int(df['LapNumber'].iloc[frame_idx])}"],
            textfont=dict(color="#9CA3AF", size=10),
            showlegend=False, hoverinfo="skip"
        ), row=1, col=1)

    fig.update_yaxes(scaleanchor="x", scaleratio=1, row=1, col=1)
    fig.update_xaxes(range=[np.nanmin(all_x)-pad, np.nanmax(all_x)+pad], row=1, col=1)
    fig.update_yaxes(range=[np.nanmin(all_y)-pad, np.nanmax(all_y)+pad], row=1, col=1)
    fig.update_xaxes(showticklabels=False, row=1, col=1)
    fig.update_yaxes(showticklabels=False, row=1, col=1)

    # ---- Right-top: scrolling telemetry (Speed & Throttle) ----
    # We’ll plot both drivers’ lines and clip x-range to [left, t]
    for code, meta in driver_meta.items():
        df = streams[code]
        label = meta["label"]
        color = meta["color"]

        # speed
        fig.add_trace(go.Scattergl(
            x=df["t_s"], y=df["Speed"], mode="lines",
            line=dict(width=2, color=color), name=f"{label} Speed",
            hoverinfo="skip"
        ), row=1, col=2)

        # throttle (dashed-like opacity)
        fig.add_trace(go.Scattergl(
            x=df["t_s"], y=df["Throttle"], mode="lines",
            line=dict(width=1.8, color=color, dash="dash"), name=f"{label} Throttle",
            opacity=0.8, hoverinfo="skip"
        ), row=1, col=2)

        # cursors at current t
        # nearest index in this driver's grid
        idx = max(0, min(len(df)-1, np.searchsorted(df["t_s"].to_numpy(), t)))
        fig.add_trace(go.Scattergl(
            x=[df["t_s"].iloc[idx]], y=[df["Speed"].iloc[idx]],
            mode="markers", marker=dict(size=8, color=color),
            name=f"{label} speed now", hoverinfo="skip", showlegend=False
        ), row=1, col=2)
        fig.add_trace(go.Scattergl(
            x=[df["t_s"].iloc[idx]], y=[df["Throttle"].iloc[idx]],
            mode="markers", marker=dict(size=7, color=color, symbol="x"),
            name=f"{label} throttle now", hoverinfo="skip", showlegend=False
        ), row=1, col=2)

    all_speed = np.concatenate([streams[c]['Speed'].values for c in streams])
    ymax = float(np.nanmax(all_speed) * 1.1) if np.isfinite(all_speed).any() else 350.0
    fig.update_yaxes(range=[0, ymax], title_text="Speed (km/h) / Throttle (%)", row=1, col=2)
    fig.update_xaxes(range=[left, t], title_text="t (s)", row=1, col=2)

    # ---- Right-bottom: lap times table (reveals after each lap end + delay) ----
    # Build a small table of laps 1..N for both drivers
    headers = ["Lap"]
    for code in streams:
        headers += [f"{driver_meta[code]['label']} Lap Time", "Tyre"]

    rows = []
    for lapnum in range(1, laps_to_show + 1):
        row = [str(lapnum)]
        for code in streams:
            laps = lap_tables[code]
            match = laps[laps["LapNumber"] == lapnum].head(1)
            if match.empty:
                row += ["", ""]
                continue
            laptime = match["LapTime"].iloc[0]
            comp = str(match["Compound"].iloc[0])
            lap_end = (match["LapStartTime"].iloc[0] + laptime).total_seconds()
            if t >= lap_end + LAPTIME_REVEAL_DELAY:
                # format to M:SS.mmm
                total_ms = int(laptime.total_seconds() * 1000)
                m, rem_ms = divmod(total_ms, 60_000)
                s, ms = divmod(rem_ms, 1000)
                txt = f"{m}:{s:02d}.{ms:03d}"
                row += [txt, comp.title()]
            else:
                row += ["—", ""]
        rows.append(row)

    fig.add_trace(go.Table(
        header=dict(values=headers, fill_color="#111827", align="left",
                    font=dict(color="#E5E7EB", size=12)),
        cells=dict(values=list(map(list, zip(*rows))),  # transpose rows->columns
                   fill_color=[["#0b0c10"] * len(rows)] * len(headers),
                   align="left",
                   font=dict(color="#E5E7EB", size=11))
    ), row=2, col=1)

    fig.update_layout(height=900, margin=dict(t=50, r=20, l=20, b=10),
                      title=f"{year} {event_name} — {sess} | Live On-Track + Telemetry + Lap Times")
    return fig

# ===================== Playback controls =====================
if "playing" not in st.session_state:
    st.session_state.playing = False
if "frame_idx" not in st.session_state:
    st.session_state.frame_idx = 0

c1, c2, c3, c4 = st.columns([1,1,2,6])
with c1:
    if st.button("▶ Play", use_container_width=True):
        st.session_state.playing = True
with c2:
    if st.button("⏸ Pause", use_container_width=True):
        st.session_state.playing = False
with c3:
    st.session_state.frame_idx = st.slider("Scrub", 0, len(t_grid)-1, st.session_state.frame_idx, key="scrub")

# Render loop inside a placeholder (no autorefresh needed)
placeholder = st.empty()
frame = int(st.session_state.frame_idx)
if st.session_state.playing:
    # render ~N frames per run to keep UI responsive (adjust if needed)
    steps_this_run = min(40, len(t_grid))
    for _ in range(steps_this_run):
        fig = render_frame(frame)
        placeholder.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        frame = (frame + 1) % len(t_grid)
        time.sleep(1.0 / max(1, int(fps)))
    st.session_state.frame_idx = frame
else:
    fig = render_frame(frame)
    placeholder.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

st.caption("Tip: If performance dips, raise Δt (larger), lower FPS, or shorten the trail length. FastF1 cache makes reruns quick.")
