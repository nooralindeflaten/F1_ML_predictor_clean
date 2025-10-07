Absolutely—here’s the concrete breakdown from those two scripts:

What they export (the DataFrame attributes)

Both scripts iterate a list named something like DATAFRAMES_TO_EXTRACT and save each as a CSV per session. In your code that list includes (at minimum):

results — official classification / session results

weather_data — air/track temp, humidity, pressure, wind, etc.

race_control_messages — RCM messages with category/codes + timestamps

session_status — session status timeline (e.g., green/red/finished)

track_status — track status timeline (e.g., yellow, VSC, SC, etc.)

(Optionally) laps — only when you include it; you noted you sometimes remove it here because laps are exported elsewhere

Those names match FastF1’s session DataFrames and your code’s attribute getter (getattr(session, attr)).

Where they go (folder structure + filenames)
# fetch_data_from_cache.py (race sessions only)

Root folder:
data/raw/telemetry/races/2023/

File pattern:
One CSV per attribute per round, e.g.
results_2023_r{round:02d}.csv
weather_data_2023_r{round:02d}.csv
race_control_messages_2023_r{round:02d}.csv
session_status_2023_r{round:02d}.csv
track_status_2023_r{round:02d}.csv

Behavior: Skips if the target file already exists (idempotent re-runs).

# fetch_sessions.py (any session type via --type)

Root folder (by type):

R → data/raw/telemetry/races/{year}/

Q → data/raw/telemetry/qualifying/{year}/

S → data/raw/telemetry/sprint/{year}/

FP1 → data/raw/telemetry/practice/FP1/{year}/

FP2 → data/raw/telemetry/practice/FP2/{year}/

FP3 → data/raw/telemetry/practice/FP3/{year}/

File pattern:
{attr}_{year}_r{round:02d}.csv
(same attribute names as above; one file per attribute per round)

Behavior: Loads each session with fastf1.get_session(year, round, session_type).load(), exports only attributes that are actual DataFrames, and prints a warning if an attribute isn’t available for that session.

# session_handler.py — was meant to be your central loader: 
initialize FastF1 cache, wrap get_session(year, round, type).load(), maybe add retries and a uniform return of key DataFrames (laps, results, weather, statuses). You didn’t end up using it, but the intent is clear.

# explore_cache_attributes.py — utility to poke at the FastF1 cache and session objects: 
list what attributes are available, shapes/columns of session. df tables, and sanity-check that cache files exist for given years/rounds.

# Lando Monaco 
Net-net: what this script was meant to produce

A per-sample Norris/Monaco dataset where each telemetry/position row has:

the car telemetry (RPM, speed, nGear, throttle, brake, DRS…),

the track position (X, Y, Z),

a LapNumber tag assigned by checking which lap interval it falls into.

That unlocks lap-sliced heatmaps, racing line plots, and corner entry/exit profiling — exactly what you hinted at (and why a plain laps CSV isn’t enough).

If you want, we can next “read only” the functions you used to create the lap CSV (or any helper like lap_utils.py) the same way — just tell me which file to open next.