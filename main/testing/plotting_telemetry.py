
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import seaborn as sns
import fastf1

fastf1.Cache.enable_cache('/Users/nooralindeflaten/f1_ML_predictor/data/cache/')

session = fastf1.get_session(2024, 'Singapore', 'R')
session.load()
leclerc_laps = session.laps[session.laps['Driver']=='LEC']
verstappen_laps = session.laps[session.laps['Driver']=='VER']

try:
    from scipy.signal import savgol_filter
    HAVE_SAV = True
except Exception:
    HAVE_SAV = False

# --- Theme / palette ---
sns.set_theme(style="darkgrid")
plt.style.use("dark_background")

BG   = "#0b0c10"
FG   = "#E5E7EB"
GRID = "#1f2937"
VER_BLUE = "#1E41FF"   # Red Bull
LEC_RED  = "#DC0000"   # Ferrari
ACCENT   = "#fbbf24"   # amber

mpl.rcParams.update({
    "figure.figsize": (14, 10),
    "axes.facecolor": BG, "figure.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": FG, "axes.labelcolor": FG,
    "xtick.color": FG, "ytick.color": FG,
    "grid.color": GRID, "grid.alpha": 0.35,
    "axes.grid": True, "axes.grid.which": "both",
    "legend.frameon": False, "font.size": 11, "lines.linewidth": 2.0
})
fastest_driver_1 = leclerc_laps[leclerc_laps['LapNumber'] == 10]
car_data = fastest_driver_1.get_telemetry().add_distance()
# --- Data prep ---
df = car_data.copy().dropna(subset=["X","Y","Distance"]).reset_index(drop=True)
# Ensure strictly increasing distance to avoid 0-division in gradients
df = df.sort_values("Distance").drop_duplicates(subset="Distance")

x = df["X"].to_numpy()
y = df["Y"].to_numpy()
s = df["Distance"].to_numpy()  # arc length along lap (m)

# Heading (radians), unwrap to avoid +/-pi jumps
dx = np.gradient(x, s, edge_order=2)
dy = np.gradient(y, s, edge_order=2)
heading = np.unwrap(np.arctan2(dy, dx))        # radians
heading_deg = np.degrees(heading)              # degrees

# Steering "rate": change in heading per metre (deg/m)
steer_rate = np.gradient(heading_deg, s, edge_order=2)

# Optional smoothing (keeps corner shape but reduces sensor noise)
if HAVE_SAV and len(steer_rate) > 21:
    smooth = savgol_filter(steer_rate, 21, 3)   # window 21, poly 3
else:
    # fallback: light rolling mean
    k = 11 if len(steer_rate) > 11 else max(3, len(steer_rate)//2*2+1)
    smooth = pd.Series(steer_rate).rolling(k, center=True, min_periods=1).mean().to_numpy()

# Convenience: speed if available
spd = df["Speed"].to_numpy() if "Speed" in df.columns else None

# --- Figure layout: top = track colored by steering rate, bottom = trace(s) ---
fig = plt.figure()
gs = fig.add_gridspec(3, 1, height_ratios=[2.2, 1.6, 1.2])
ax_track    = fig.add_subplot(gs[0, 0])
ax_steer    = fig.add_subplot(gs[1, 0], sharex=None)
ax_speed    = fig.add_subplot(gs[2, 0]) if spd is not None else None

title = "Steering Dynamics — Darkmode"
try:
    title = f"{session.year} {session.EventName} — {session.name} | Verstappen (fastest lap)"
except Exception:
    pass
ax_track.set_title(title)

# ---- Track colored by steering rate (left/right = negative/positive) ----
points = np.column_stack([x, y]).reshape(-1, 1, 2)
segs   = np.concatenate([points[:-1], points[1:]], axis=1)

norm = mpl.colors.TwoSlopeNorm(vmin=np.percentile(smooth, 2),
                               vcenter=0.0,
                               vmax=np.percentile(smooth, 98))
cmap = mpl.colormaps.get("coolwarm")  # diverging for left/right turn

lc = LineCollection(segs, cmap=cmap, norm=norm)
lc.set_array(smooth[:-1])
lc.set_linewidth(2.5)
ax_track.add_collection(lc)

ax_track.set_aspect("equal", adjustable="box")
ax_track.autoscale()
ax_track.set_xticks([]); ax_track.set_yticks([])
ax_track.spines["top"].set_visible(False)
ax_track.spines["right"].set_visible(False)

# Add colorbar for steering rate
cbar = fig.colorbar(lc, ax=ax_track, orientation="vertical", pad=0.01, fraction=0.035)
cbar.set_label("Steering rate (deg/m)", color=FG)

# ---- Steering rate trace with left/right fill ----
ax_steer.plot(s, smooth, color=FG, lw=1.8, label="Steering rate (smoothed)")
ax_steer.axhline(0, color=ACCENT, lw=1.0, alpha=0.8)

# Fill right turns (>0) in RB blue, left turns (<0) in Ferrari red
pos = np.where(smooth > 0, smooth, 0)
neg = np.where(smooth < 0, smooth, 0)
ax_steer.fill_between(s, 0, pos, color=VER_BLUE, alpha=0.22, label="Right turn")
ax_steer.fill_between(s, 0, neg, color=LEC_RED,  alpha=0.22, label="Left turn")

ax_steer.set_ylabel("deg/m")
ax_steer.legend(loc="upper right")
for spine in ("top","right"):
    ax_steer.spines[spine].set_visible(False)

# ---- Speed trace (optional) to contextualize corners ----
if ax_speed is not None:
    ax_speed.plot(s, spd, color="#9CA3AF", lw=1.8)
    ax_speed.set_ylabel("Speed (km/h)")
    ax_speed.set_xlabel("Lap distance (m)")
    for spine in ("top","right"):
        ax_speed.spines[spine].set_visible(False)

# Subtle caption
fig.text(0.01, 0.01, "FastF1 • Steering rate derived from heading vs distance • Night mode",
         color="#9CA3AF", fontsize=9)

plt.tight_layout()
# plt.savefig("SteeringDarkmode.png", dpi=300, bbox_inches="tight", transparent=True)
plt.show()