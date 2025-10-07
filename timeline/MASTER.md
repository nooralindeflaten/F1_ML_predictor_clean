# Notebooks
## real_life_lap_exploration.ipynb
Purpose: cross-track EDA on laps (beyond Monaco).
Likely: push-lap labelling, weather merge_asof, degradation plots per compound, simple residual checks vs fuel/flags.
Overlap: FP notebook helpers, tire-fit cells (poly-2).

## evalution_laps.ipynb (= evaluation_laps)
Purpose: evaluate model predictions vs actual.
Likely: MAE/R² per compound/stint, error by TyreLife & TrackTemp, pit-loss sensitivity.
Overlap: compare_real_and_sim, explore_tire_model.

## strategy_simulation.ipynb
Purpose: notebook wrapper for sim experiments.
Likely: calls strategy_generator.py + monaco_test_simulator.py, ranks strategies, compares to real race.
Overlap: compare_real_and_sim + baby_strategist_ai.

## master_notebook_v2.ipynb
Purpose: orchestrates v2 “profiles” (driver/tire/track/car) into an event pipeline.
Overlap: all v2 profile modules below.

# Profile modules (v2)

## driver_profile_v2.py
Purpose: per-driver behaviour features per corner/lap.
Likely functions:

### build_driver_profile(laps, corners, car_data_fn)

Metrics like ThrottleRamp, ThrottleConsistency, BrakePointDepth, CornerAttackSpeed, DeviationFromApex.
Inputs/Outputs: FastF1 laps → tidy per-corner/per-lap DataFrame.
Overlap: corner_analysis, lap_utils (sector averages, corner windows).

## tire_profile_v2.py
Purpose: tire behaviour descriptors independent of driver.
Likely: stint segmentation, poly-fit coefs per compound, warm-up penalty, phase tags (early/mid/late).
I/O: laps (+ weather) → per-stint/tire features.
Overlap: train_tire_model, clustering_model_monaco.

## track_profile_v2.py
Purpose: track geometry/traits.
Likely: load true_apexes, corner catalog (type/radius/Distance), straight lengths, pit-loss estimate, sector boundaries.
I/O: circuit meta → dict/DataFrame profile.
Overlap: circuit_utils, geometrick_track_profile.

## car_profile.py
Purpose: car/team characteristics proxy (drag/power/efficiency).
Likely: straight-line speed deltas, gear usage patterns, downforce proxy, compatibility with track profile.
Overlap: car_data_utils, new_idea_components/car_profile.

## driver_telemetry_v2.py
Purpose: utilities to fetch/align per-driver telemetry cleanly.
Likely: get_driver_streams(session, driver), car_data.add_distance(), pos merge, lap tagging, sector slicing.
Overlap: data_retriever, lap_utils, pre_process_lando_monaco.

# Quick duplication flags

Sector averages: in exploratory_analysis, corner notebooks, lap_utils, and here.

Corner window slicers (Distance±window, entry/exit): in corner notebooks + lap_utils + driver_profile_v2.

Weather merges: scattered across FP/tire notebooks and v2 modules.

Sim wrappers: strategy_simulation vs compare_real_and_sim vs baby_strategist_ai.

