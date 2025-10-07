import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.gridspec import GridSpec
import seaborn as sns
import matplotlib as mpl
import fastf1
from fastf1.core import Laps

# -------------------- CONFIG (edit these) --------------------
YEAR    = 2024
EVENT   = "Singapore"   # name or round number
SESSION = "R"        # "R", "Q", "SQ", "FP1", ...
DRIVERS = {
    "VER": {"color": "tab:blue", "label": "Verstappen"},
    "LEC": {"color": "tab:red",  "label": "Leclerc"},
}
FPS = 30            # screen refresh rate
DT  = 0.20          # data step (s) between frames
TAIL_SECONDS = 12.0 # trail length behind each car
TELEM_WINDOW_S = 55.0
LAPS_TO_ANIMATE = 30
LAPTIME_REVEAL_DELAY = 4.0
# -------------------------------------------------------------

fastf1.Cache.enable_cache('/Users/nooralindeflaten/f1_ML_predictor/data/cache/')

session = fastf1.get_session(YEAR, EVENT, SESSION)
session.load(telemetry=True, weather=False)
leclerc_laps = session.laps.pick_driver('LEC')
verstappen_laps = session.laps.pick_driver('VER')
laps_driver_1 = leclerc_laps
laps_driver_2 = verstappen_laps


# Select the fastest lap
fastest_driver_1 = leclerc_laps[leclerc_laps['LapNumber'] == 10]
fastest_driver_2 = verstappen_laps[verstappen_laps['LapNumber'] == 10]



# Retrieve the telemetry and add the distance column
telemetry_driver_1 = fastest_driver_1.get_telemetry().add_distance().add_driver_ahead()
telemetry_driver_2 = fastest_driver_2.get_telemetry().add_distance().add_driver_ahead()


# Make sure whe know the team name for coloring
team_driver_1 = fastest_driver_1['Team']
team_driver_2 = fastest_driver_2['Team']


# ===== Theme / palette =====
sns.set_theme(style="darkgrid")
plt.style.use("dark_background")

BG   = "#0b0c10"      # matte-black background
FG   = "#E5E7EB"      # light gray text
GRID = "#1f2937"      # subtle grid
ACC  = "#fbbf24"      # accent (amber) for delta zero

# Team colors (2024-ish)
FERRARI = "#DC0000"   # LEC
REDBULL = "#1E41FF"   # VER  (you can try "#0600EF" or "#3671C6" too)

# Global rcParams polish
mpl.rcParams.update({
    "figure.figsize": (15, 14),
    "axes.facecolor": BG,
    "figure.facecolor": BG,
    "savefig.facecolor": BG,
    "axes.edgecolor": FG,
    "axes.labelcolor": FG,
    "xtick.color": FG,
    "ytick.color": FG,
    "grid.color": GRID,
    "grid.alpha": 0.35,
    "axes.grid": True,
    "axes.grid.which": "both",
    "axes.titleweight": "bold",
    "axes.titlepad": 10,
    "axes.titlesize": 14,
    "font.size": 11,
    "legend.frameon": False,
    "legend.fontsize": 10,
    "lines.linewidth": 2.0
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


# pip install fastf1 matplotlib pandas numpy
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.gridspec import GridSpec

import fastf1
from fastf1.core import Laps

# -------------------- CONFIG --------------------
YEAR   = 2024
EVENT  = "Monaco"     # e.g. "Monaco", "Monza", "Bahrain", round number also works
SESSION= "R"          # "R" (race), "Q", "SQ", "FP1"...
DRIVERS =  {
    "VER": {"color": "#1E41FF", "label": "Verstappen"},  # Red Bull
    "LEC": {"color": "#DC0000", "label": "Leclerc"},     # Ferrari
}
FPS = 30              # animation framerate
DT  = 0.20            # simulation time-step in seconds between frames (~5 frames/sec move if FPS=25-30)
TAIL_SECONDS = 15.0   # how long the trail behind the car should be
# ------------------------------------------------

# Enable caching (first run will download)
sns.set_theme(style="darkgrid")
plt.style.use("dark_background")


# Helper: combine lap-by-lap telemetry to one continuous time series per driver
def build_driver_stream(driver_code: str) -> pd.DataFrame:
    laps: Laps = session.laps.pick_driver(driver_code)
    # Filter out formation/SC/in/out laps if you want; here we keep all valid times
    laps = laps[~laps['PitOutTime'].notna() | ~laps['PitInTime'].notna() | laps['LapTime'].notna()].copy()

    # High-res telemetry per laps
    car = laps.get_car_data().add_distance()   # Time, Speed, Throttle, Brake, nGear, RPM, DRS, Distance
    pos = laps.get_pos_data()                  # Time, X, Y, Z, etc (depends on FastF1 version)

    # Merge asof on absolute session time
    merged = pd.merge_asof(
        pos.sort_values('Time'), 
        car.sort_values('Time'),
        on='Time', direction='nearest', tolerance=pd.Timedelta("50ms")
    )

    # Minimal columns & dropna
    keep = ['Time', 'X', 'Y', 'Speed', 'Throttle', 'Brake', 'nGear', 'RPM', 'DRS', 'Distance']
    merged = merged[keep].dropna(subset=['X','Y'])
    merged['t_s'] = merged['Time'].dt.total_seconds()
    return merged

streams = {code: build_driver_stream(code) for code in DRIVERS}
lap_tables = {}
for code in DRIVERS:
    df, laps = build_driver_stream(code)
    streams[code] = df
    # Keep first LAPS_TO_ANIMATE laps only (we will trim time window based on min end among drivers)
    lap_tables[code] = laps[['LapNumber','LapTime','Compound','LapStartTime,Session']].copy()
# Build a common time grid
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
    t_end_candidates.append(end_time_for_first_n_laps(lap_tables[code], 40))
t_max = min(min(df['t_s'].max() for df in streams.values()), min(t_end_candidates))
# Use a fixed step (DT) for smooth animation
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
    dfg = pd.DataFrame({'t_s': t_grid})
    dfg['X']        = interp_series(df, 'X',        t_grid)
    dfg['Y']        = interp_series(df, 'Y',        t_grid)
    dfg['Speed']    = interp_series(df, 'Speed',    t_grid) if 'Speed' in df else np.nan
    dfg['Throttle'] = interp_series(df, 'Throttle', t_grid) if 'Throttle' in df else np.nan
    streams[code] = dfg

# Get track extents for nice aspect
all_x = np.concatenate([streams[c]['X'].values for c in DRIVERS])
all_y = np.concatenate([streams[c]['Y'].values for c in DRIVERS])
pad = max((all_x.max()-all_x.min()), (all_y.max()-all_y.min())) * 0.05

# Precompute approximate track outline from one driver’s path (optional)
# We’ll take VER’s path and decimate to draw a faint track background.
ref_code = next(iter(DRIVERS.keys()))
track_outline = streams[ref_code][['X','Y']].iloc[::10].values

# ---------- Matplotlib Figure Layout ----------
fig = plt.figure()
gs = GridSpec(2, 3, figure=fig, width_ratios=[1.45, 1, 1], height_ratios=[1, 1])

ax_track    = fig.add_subplot(gs[:, 0])
ax_speed    = fig.add_subplot(gs[0, 1:])
ax_throttle = fig.add_subplot(gs[1, 1:])
ax_laptimes = fig.add_subplot(gs[1, 1:])      # right-bottom: lap table


ax_track.set_title(f"{YEAR} {EVENT} — {SESSION} | On-track positions")
ax_speed.set_title("Speed (km/h) over time")
ax_throttle.set_title("Throttle (%) over time")

# Track plot setup
# Track setup
ax_track.plot(track_outline[:,0], track_outline[:,1], lw=1.2, alpha=0.28, color="#9CA3AF")
ax_track.set_aspect('equal', adjustable='box')
ax_track.set_xlim(np.nanmin(all_x)-pad, np.nanmax(all_x)+pad)
ax_track.set_ylim(np.nanmin(all_y)-pad, np.nanmax(all_y)+pad)
ax_track.set_xticks([]); ax_track.set_yticks([])


# Per-driver artists
car_dots, car_trails, tyre_boxes, name_labels, lap_labels = {}, {}, {}, {}, {}
speed_lines, throttle_lines = {}, {}

for code, meta in DRIVERS.items():
    color = meta["color"]
    label = meta["label"]
    # On-track dot + trail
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
    throttle_lines[code]   = t_line

ax_track.legend(loc='upper right', frameon=False)
ax_speed.set_ylabel("km/h"); ax_speed.set_xlabel("t (s)")
ax_throttle.set_ylabel("%");  ax_throttle.set_xlabel("t (s)")
ax_speed.set_xlim(t_grid.min(), t_grid.max())
ax_throttle.set_xlim(t_grid.min(), t_grid.max())

# Y-lims from data
all_speed = np.concatenate([streams[c]['Speed'].values for c in DRIVERS])
all_thr   = np.concatenate([streams[c]['Throttle'].values for c in DRIVERS])
ax_speed.set_ylim(0, np.nanmax(all_speed)*1.05 if np.isfinite(all_speed).any() else 400)
ax_throttle.set_ylim(-5, 105)

# ---------- Animation ----------
TRAIL_LEN = int(TAIL_SECONDS / DT)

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
                    txt = row['LapTime'].iloc[0]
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
        throttle_lines[code].set_data([], [])
        tyre_boxes[code].set_offsets(np.array([[np.nan, np.nan]]))
        name_labels[code].set_position((0,0))
        name_labels[code].set_text(DRIVERS[code]['label'])
        lap_labels[code].set_position((0,0))
        lap_labels[code].set_text("")
    redraw_lap_table(t_grid[0])
    return tuple(list(car_dots.values()) + list(car_trails.values()) +
                 list(speed_lines.values()) + list(throttle_lines.values()))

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
        throttle_lines[code].set_data(t_series, df['Throttle'].iloc[:j1].values)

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
                    + list(speed_lines.values()) + list(throttle_lines.values()))


ani = FuncAnimation(fig, update, frames=len(t_grid), init_func=init,
                    interval=1000/FPS, blit=False, repeat=False)


plt.tight_layout()
plt.show()
