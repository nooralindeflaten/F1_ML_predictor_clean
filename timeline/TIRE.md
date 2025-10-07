# weather_rules.py

What it is: tiny rule helpers for wet/dry logic.

is_crossover_to_inters(track_temp, rain_intensity) → track_temp < 30 and rain_intensity > 0.5.

should_stay_out_on_softs(rain_intensity) → rain_intensity < 0.3.

correct_rainfall_based_on_compound(laps_df) → creates Rainfall_Corrected; sets it to 1 when Compound ∈ {INTERMEDIATE, WET}, else keep original Rainfall.
• Assumes columns: Compound, Rainfall.

Notes: very heuristic (fixed thresholds), but handy as guards/patches when rainfall labels are noisy

# tire_model.py

What it is: a scikit-learn PolynomialFeatures + LinearRegression wrapper.

Class: TirePerformanceModel(degree=2)

Pipeline: PolynomialFeatures(degree) → LinearRegression().

Persists with joblib including feature_names and degree.

Has save(path) / load(path) classmethod that restores the pipeline + feature list.

FastF1 cache is enabled (absolute path).

What’s missing/implicit:

The snippet doesn’t show the full fit() / predict() signatures, but you clearly intended a tabular feature vector (you store feature_names). If you fed raw Compound you’d need one-hot before PolynomialFeatures—so either you pre-encoded inputs upstream or had a manual mapping.

Likely pain points you felt:

Categoricals (compound, weather flags) need encoding → polynomial blow-ups get silly fast.

No regularization; Poly+OLS can overfit and extrapolate badly for tyre life extremes.

Absolute cache/path hard-coded.

# compare_real_and_sim.py

What it is: evaluate simple strategy sims against reality.

evaluate_real_vs_simulated(real_data, strategies, model):

Builds weather_inputs from median of real_data (e.g., TrackTemp, Pressure, …).

For each strategy (e.g., [("Soft", 12), ("Medium", 30)]) calls simulate_strategy(strat, model, weather_inputs) (from monaco_test_simulator).

Computes a crude real race time as:
real_data['LapTime'].sum() + 20 * (n_stints - 1) ← fixed 20s pit penalty.

Returns a DataFrame of simulated totals (sorted fastest) and the real total.

Likely pain points you felt:

Using median, constant weather per race ignores evolution.

Fixed 20s pit penalty is track/team dependent.

No modelling of traffic/SC/VSC, tyre warm-up, or fuel load — so sims would feel overly optimistic or off in pattern.

# batch_monaco_tyre.py

What it is: build a Monaco-wide laps+weather dataset → pickle it; plus a tiny inspector.

Enables FastF1 cache (absolute path).

OUTPUT_PATH = .../laps_with_weather_gaps_aggression_monaco_cleaned.pkl

pre_process_laps(laps, weather):

Joins weather to laps and converts times to seconds (docstring lists typical columns).

Cleans/standardizes columns so a model can ingest (e.g., LapTime_s, maybe TyreLife, etc.).

inspect_data():

Loads the pickle, filters e.g. VER 2022, prints head to sanity-check.

Likely pain points you felt:

Feature set still too race-level, missing per-sample dynamics (no line/throttle ramps).

Weather join probably not asof per lap start with tolerance in this version (unclear), and gaps/flags weren’t fully integrated, so labels were noisy.

Absolute paths; single big pickle is clunky to version/control.

# Overlaps & duplicates

Weather merging logic overlaps with the FP notebook helpers we catalogued (attach via merge_asof on times).

Strategy compare partially duplicates later sim scripts (monaco_baseline.py, compare_real_and_sim.py family).

Modeling approach (poly reg on tyre life + weather) overlaps with your later train_tire_model.py and the cluster models.

# Key overlaps / duplicates

Preprocessing: cleaning laps (drop Deleted, IsAccurate, convert times) appears in batch_monaco_tyre.py, train_tire_model.py, monaco_timing_add.py.

Poly regression logic: appears in tire_model.py, train_tire_model.py, notebooks.

Traffic effects: scattered across data_merger.py, train_traffic_model.py, monaco_timing_add.py.

Artifacts: multiple pkl versions of essentially the same poly model.

How these relate to what we’ve already seen

Mirrors the earlier poly-2 approach in tire_model.py / train_tire_model.py, just:

split per compound, and

expanded the dataset beyond Monaco (the “real life” angle).

Overlaps conceptually with your cluster models (different grouping method: cluster vs compound).

What’s useful to keep (for later consolidation)

The artifact API convention (dict with model, feature_names, degree) — consistent with your cluster models.

The *_clean_data.pkl datasets — excellent as frozen fixtures for regression tests and re-training.

Likely gaps you felt (why you moved on)

Still lap-level; no per-corner/per-segment behaviour (no throttle ramp, entry/exit speed, line).

Weather/fuel/traffic effects under-modelled → residuals vary by stint conditions.