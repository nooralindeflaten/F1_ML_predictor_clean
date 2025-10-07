# f1_dark_telemetry_anim.py
# ------------------------------------------------------------
# Crisp F1 dark-mode race animation for a few laps.
# - On the left: live on-track dots + trails with tyre compound squares
# - On the right-top: live telemetry (Speed & Throttle) scrolling over time
# - On the right-bottom: Lap times table that fills in after each lap completes
#
# Usage:
#   python f1_dark_telemetry_anim.py
#
# Requirements:
#   pip install fastf1 matplotlib pandas numpy seaborn
#
# Notes:
#   - First run downloads data to the cache; subsequent runs are fast.
#   - If you already have a FastF1 cache, change CACHE_DIR below.
# ------------------------------------------------------------

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.gridspec import GridSpec
import seaborn as sns

import fastf1
from fastf1.core import Laps

# ===================== CONFIG =====================
YEAR   = 2024
EVENT  = "Singapore"     # e.g. "Monaco", "Monza", "Bahrain", or a round number
SESSION= "R"          # "R" (Race), "Q", "SQ", "FP1"...
DRIVERS = {
    "VER": {"color": "#1E41FF", "label": "Verstappen"},  # Red Bull
    "LEC": {"color": "#DC0000", "label": "Leclerc"},     # Ferrari
}
LAPS_TO_ANIMATE = 30        # animate first N laps that both drivers complete
FPS = 30                   # animation framerate
DT  = 0.20                 # seconds per animation step in data grid
TAIL_SECONDS = 12.0        # trail length behind car
LAPTIME_REVEAL_DELAY = 4.0 # seconds after lap end before we print the laptime
CACHE_DIR = '/Users/nooralindeflaten/f1_ML_predictor/data/cache/' 
TELEM_WINDOW_S = 55.0  # seconds shown in the scrolling telemetry window
# change to your existing cache if you want
# ==================================================

# --- Theme / palette ---
sns.set_theme(style="darkgrid")
plt.style.use("dark_background")

BG   = "#0b0c10"
FG   = "#E5E7EB"
GRID = "#1f2937"
ACC  = "#fbbf24"

mpl.rcParams.update({
    "figure.figsize": (16, 9),
    "axes.facecolor": BG, "figure.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": FG, "axes.labelcolor": FG,
    "xtick.color": FG, "ytick.color": FG,
    "grid.color": GRID, "grid.alpha": 0.35,
    "axes.grid": True, "axes.grid.which": "both",
    "legend.frameon": False,
    "font.size": 11,
    "lines.linewidth": 2.0,
})

# Pirelli compound colors
COMPOUND_COLORS = {
    "SOFT":   "#FF1801",  # red
    "MEDIUM": "#F7D02C",  # yellow
    "HARD":   "#F2F2F2",  # white
    "INTERMEDIATE": "#43B02A",  # green
    "WET":    "#00A3E0",  # blue
}
def compound_color(name: str) -> str:
    if not isinstance(name, str):
        return "#9CA3AF"
    key = name.strip().upper()
    return COMPOUND_COLORS.get(key, "#9CA3AF")

# --------------- FastF1 setup & load ---------------
fastf1.Cache.enable_cache(CACHE_DIR)

session = fastf1.get_session(YEAR, EVENT, SESSION)
session.load(telemetry=True, weather=False)

# Helper to build a continuous telemetry+position stream
def build_driver_stream(driver_code: str) -> pd.DataFrame:
    laps: Laps = session.laps.pick_driver(driver_code)
    # keep only laps with valid times
    laps = laps[laps['LapTime'].notna()].copy()

    car = laps.get_car_data().add_distance()  # Time, Speed, Throttle, Brake, nGear, RPM, DRS, Distance
    pos = laps.get_pos_data().add_distance()            # Time, X, Y, Z...

    merged = pd.merge_asof(
        pos.sort_values('Time'),
        car.sort_values('Time'),
        on='Time', direction='nearest', tolerance=pd.Timedelta("50ms")
    )
    keep = ['Time','X','Y','Speed','Throttle','Brake','nGear','RPM','DRS','Distance']
    merged = merged[keep].dropna(subset=['X','Y']).copy()
    merged['t_s'] = merged['Time'].dt.total_seconds()

    # also attach lap info by asof merge on Time
    # attach lap info by asof merge on Time
    lp = laps[['LapNumber','LapStartTime','LapTime','Compound']].copy()
    lp['lap_start_s'] = lp['LapStartTime'].dt.total_seconds()
    lp['lap_end_s']   = lp['lap_start_s'] + lp['LapTime'].dt.total_seconds()

    merged = pd.merge_asof(
        merged.sort_values('Time'),
        lp.sort_values('LapStartTime'),
        left_on='Time', right_on='LapStartTime',
        direction='backward'
    )

    # fill forward, then drop anything still unlabeled (pre-lap)
    for col in ['LapNumber', 'Compound', 'lap_start_s', 'lap_end_s']:
        merged[col] = merged[col].ffill()

    merged = merged[merged['LapNumber'].notna()].copy()  # <- removes pre-lap rows
    merged['LapNumber'] = merged['LapNumber'].astype(int)  # now safe


    return merged, laps

# Build streams & lap tables for each driver
streams = {}
lap_tables = {}
for code in DRIVERS:
    df, laps = build_driver_stream(code)
    streams[code] = df
    # Keep first LAPS_TO_ANIMATE laps only (we will trim time window based on min end among drivers)
    lap_tables[code] = laps[['LapNumber','LapTime','Compound','LapStartTime,Session']].copy()

# Build time window: from common start to common end after N laps
def end_time_for_first_n_laps(laps: pd.DataFrame, n: int) -> float:
    lp = laps[laps['LapTime'].notna()].head(n)
    if lp.empty:
        return np.inf
    end = lp['LapStartTime'] + lp['LapTime']
    return end.max().total_seconds()

t_min = max(df['t_s'].min() for df in streams.values())
t_end_candidates = []
for code in DRIVERS:
    # end after N laps for this driver
    t_end_candidates.append(end_time_for_first_n_laps(lap_tables[code], LAPS_TO_ANIMATE))
t_max = min(min(df['t_s'].max() for df in streams.values()), min(t_end_candidates))

# fixed step grid for smooth animation
t_grid = np.arange(t_min, t_max, DT)

# Interpolate helper
def interp_series(df: pd.DataFrame, col: str, t_grid: np.ndarray) -> np.ndarray:
    if col not in df:
        return np.full_like(t_grid, np.nan, dtype=float)
    x = df['t_s'].values
    y = df[col].values
    return np.interp(t_grid, x, y)

# Precompute per-driver arrays on the grid
for code, df in streams.items():
    g = pd.DataFrame({'t_s': t_grid})
    for col in ['X','Y','Speed','Throttle']:
        g[col] = interp_series(df, col, t_grid)
    # LapNumber, Compound (categorical-ish) -> nearest-value sampling
    # We'll map them using searchsorted into original time axis
    x = df['t_s'].to_numpy()
    idx = np.clip(np.searchsorted(x, t_grid, side='right')-1, 0, len(x)-1)
    g['LapNumber'] = df['LapNumber'].to_numpy()[idx]
    g['Compound']  = df['Compound'].to_numpy()[idx]
    g['lap_end_s'] = df['lap_end_s'].to_numpy()[idx]
    streams[code] = g

# Track bounds & outline
all_x = np.concatenate([streams[c]['X'].values for c in DRIVERS])
all_y = np.concatenate([streams[c]['Y'].values for c in DRIVERS])
pad = max((np.nanmax(all_x)-np.nanmin(all_x)), (np.nanmax(all_y)-np.nanmin(all_y))) * 0.06

ref_code = next(iter(DRIVERS.keys()))
track_outline = streams[ref_code][['X','Y']].iloc[::10].to_numpy()

# ---------------- Figure layout ----------------
fig = plt.figure()
gs = GridSpec(2, 3, figure=fig, width_ratios=[1.45, 1, 1], height_ratios=[1, 1])

ax_track    = fig.add_subplot(gs[:, 0])       # left: track
ax_speed    = fig.add_subplot(gs[0, 1:])      # right-top: live telemetry
ax_laptimes = fig.add_subplot(gs[1, 1:])      # right-bottom: lap table

title = f"{YEAR} {EVENT} — {SESSION} | Live On‑Track + Telemetry + Lap Times"
ax_track.set_title(title)

# Track setup
ax_track.plot(track_outline[:,0], track_outline[:,1], lw=1.2, alpha=0.28, color="#9CA3AF")
ax_track.set_aspect('equal', adjustable='box')
ax_track.set_xlim(np.nanmin(all_x)-pad, np.nanmax(all_x)+pad)
ax_track.set_ylim(np.nanmin(all_y)-pad, np.nanmax(all_y)+pad)
ax_track.set_xticks([]); ax_track.set_yticks([])

# Artists per driver
car_dots, car_trails, tyre_boxes, name_labels, lap_labels = {}, {}, {}, {}, {}
speed_lines, thr_lines = {}, {}

TRAIL_LEN = int(TAIL_SECONDS / DT)

for code, meta in DRIVERS.items():
    color = meta["color"]
    label = meta["label"]

    # on-track
    dot,   = ax_track.plot([], [], marker='o', ms=8, lw=0, color=color, label=label, zorder=3)
    trail, = ax_track.plot([], [], lw=2.2, alpha=0.85, color=color, zorder=2)
    car_dots[code] = dot
    car_trails[code] = trail

    # compound color square near the car
    box = ax_track.scatter([], [], s=140, marker='s', edgecolor="#111827", linewidths=1.0, zorder=4)
    tyre_boxes[code] = box

    # driver label next to car
    txt = ax_track.text(0, 0, label, color=FG, fontsize=10, va='center', ha='left')
    name_labels[code] = txt

    # current lap label next to car
    ltxt = ax_track.text(0, 0, "", color="#9CA3AF", fontsize=9, va='center', ha='right')
    lap_labels[code] = ltxt

    # telemetry lines
    s_line, = ax_speed.plot([], [], lw=1.8, color=color, label=f"{label} Speed")
    t_line, = ax_speed.plot([], [], lw=1.5, linestyle='--', color=color, alpha=0.7, label=f"{label} Throttle")
    speed_lines[code] = s_line
    thr_lines[code]   = t_line

ax_track.legend(loc='upper right', frameon=False)

# Telemetry axes
ax_speed.set_title("Speed & Throttle (live)")
ax_speed.set_ylabel("Speed (km/h) / Throttle (%)")
ax_speed.set_xlabel("t (s)")
ax_speed.set_xlim(t_grid.min(), t_grid.max())
all_speed = np.concatenate([streams[c]['Speed'].values for c in DRIVERS])
ax_speed.set_ylim(0, np.nanmax(all_speed) * 1.1 if np.isfinite(all_speed).any() else 350)
ax_speed.grid(True, which="major", linestyle="--", linewidth=0.6)

# Lap times table axis
ax_laptimes.set_title(f"Lap Times (first {LAPS_TO_ANIMATE} laps)")
ax_laptimes.axis("off")  # we'll draw text ourselves

# storage for shown laps
shown = {code: set() for code in DRIVERS}

def format_laptime(td: pd.Timedelta) -> str:
    # format Timedelta to M:SS.mmm
    total_ms = int(td.total_seconds() * 1000)
    m, rem_ms = divmod(total_ms, 60_000)
    s, ms = divmod(rem_ms, 1000)
    return f"{m}:{s:02d}.{ms:03d}"

def redraw_lap_table(current_t: float):
    ax_laptimes.cla()
    ax_laptimes.set_title(f"Lap Times (first {LAPS_TO_ANIMATE} laps)")
    ax_laptimes.axis("off")

    # header
    ax_laptimes.text(0.02, 0.95, "Lap", color="#9CA3AF", fontsize=10, weight="bold")
    xcol = []
    for i, code in enumerate(DRIVERS.keys()):
        ax_laptimes.text(0.14 + i*0.42, 0.95, DRIVERS[code]['label'], color=DRIVERS[code]['color'], fontsize=10, weight="bold")
        ax_laptimes.text(0.32 + i*0.42, 0.95, "Tyre", color="#9CA3AF", fontsize=10, weight="bold")
    # rows
    y = 0.90
    for lap in range(1, LAPS_TO_ANIMATE+1):
        ax_laptimes.text(0.02, y, f"{lap}", color=FG, fontsize=10)
        for i, code in enumerate(DRIVERS.keys()):
            laps = lap_tables[code]
            row = laps[laps['LapNumber'] == lap].head(1)
            if not row.empty:
                lap_end = (row['LapStartTime'].iloc[0] + row['LapTime'].iloc[0]).total_seconds()
                if current_t >= lap_end + LAPTIME_REVEAL_DELAY:
                    txt = format_laptime(row['LapTime'].iloc[0])
                    comp = str(row['Compound'].iloc[0])
                    ax_laptimes.text(0.14 + i*0.42, y, txt, color=FG, fontsize=10)
                    # tyre swatch
                    ax_laptimes.scatter(0.32 + i*0.42, y+0.005, s=160, marker='s',
                                        color=compound_color(comp), edgecolor="#111827", linewidths=1.0, clip_on=False)
                    ax_laptimes.text(0.34 + i*0.42, y, comp.title(), color="#9CA3AF", fontsize=9, va='center')
        y -= 0.07

def init():
    # empty artists
    for code in DRIVERS:
        car_dots[code].set_data([], [])
        car_trails[code].set_data([], [])
        speed_lines[code].set_data([], [])
        thr_lines[code].set_data([], [])
        tyre_boxes[code].set_offsets(np.array([[np.nan, np.nan]]))
        name_labels[code].set_position((0,0))
        name_labels[code].set_text(DRIVERS[code]['label'])
        lap_labels[code].set_position((0,0))
        lap_labels[code].set_text("")
    redraw_lap_table(t_grid[0])
    return tuple(list(car_dots.values()) + list(car_trails.values()) +
                 list(speed_lines.values()) + list(thr_lines.values()))

def update(frame_idx):
    t = t_grid[frame_idx]
    j0 = max(0, frame_idx - TRAIL_LEN)
    j1 = frame_idx + 1
    ax_thr = ax_speed.twinx(); ax_thr.set_ylim(-5,105)
    ax_thr.set_ylabel("Throttle (%)")
    ax_thr.set_ylim(-5, 105)


    for code, df in streams.items():
        # --- on-track dots + trails ---
        x = df['X'].iloc[frame_idx]
        y = df['Y'].iloc[frame_idx]
        car_dots[code].set_data([x], [y])
        car_trails[code].set_data(df['X'].iloc[j0:j1].values,
                                  df['Y'].iloc[j0:j1].values)

        # --- live telemetry (speed + throttle) ---
        t_series = df['t_s'].iloc[:j1].values
        speed_lines[code].set_data(t_series, df['Speed'].iloc[:j1].values)
        thr_lines[code].set_data(t_series, df['Throttle'].iloc[:j1].values)

        # --- tyre + labels near car ---
        comp = df['Compound'].iloc[frame_idx]
        tyre_boxes[code].set_offsets(np.array([[x, y]]))
        tyre_boxes[code].set_color(compound_color(comp))

        name_labels[code].set_position((x + 2.5, y + 2.5))
        current_lap = int(df['LapNumber'].iloc[frame_idx])
        lap_labels[code].set_text(f"Lap {current_lap}")
        lap_labels[code].set_position((x - 3.0, y - 3.0))

        # --- scrolling telemetry window ---
    left = max(t_grid[0], t - TELEM_WINDOW_S)
    ax_speed.set_xlim(left, t)
        # if you created a twin y-axis for throttle, keep it in sync
    if 'ax_thr' in globals() and ax_thr is not None:
            ax_thr.set_xlim(left, t)

        # --- lap table reveal ---
    redraw_lap_table(t)

    ax_speed.set_title(f"Speed & Throttle — t = {t:.1f}s")

        # return artists (blit=False is fine; if blit=True, include all updated artists)
    return tuple(list(car_dots.values()) + list(car_trails.values())
                    + list(speed_lines.values()) + list(thr_lines.values()))


ani = FuncAnimation(fig, update, frames=len(t_grid), init_func=init,
                    interval=1000/FPS, blit=False, repeat=False)

plt.tight_layout()
# Uncomment to save a video (requires ffmpeg):
# ani.save("f1_live_anim.mp4", fps=FPS, dpi=150)
plt.show()
