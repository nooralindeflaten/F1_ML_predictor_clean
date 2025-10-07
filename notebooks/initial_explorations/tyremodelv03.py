# train_tire_model_v3.py

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# --- CONFIG ---
LAPS_PATH = Path('/Users/nooralindeflaten/f1_ML_predictor/data/processed/monaco_and_test/laps_with_weather_gaps_aggression_monaco_cleaned.pkl')
OUTPUT_DIR = Path("/Users/nooralindeflaten/f1_ML_predictor/models/monaco_simulation/tire_models_v3/")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COMPOUNDS = ['SOFT', 'MEDIUM', 'HARD']
FEATURES = ['TyreLife', 'TrackTemp', 'AirTemp', 'Pressure', 'TotalAggressionScore']

# --- LOAD DATA ---
print(f"Loading laps from: {LAPS_PATH}")
laps_df = pd.read_pickle(LAPS_PATH)

# --- FILTER DATA ---
print("Filtering clean practice and qualifying laps...")
filtered = laps_df[
    (laps_df['session_type'].isin(['FP1', 'FP2', 'FP3', 'Q'])) &
    (laps_df['LapTime'] > 0) &
    (laps_df['TyreLife'] > 0) &
    (laps_df['TrackTemp'] > 0) &
    (laps_df['AirTemp'] > 0) &
    (laps_df['Pressure'] > 0) &
    (laps_df['TotalAggressionScore'] > 0)
].copy()

print(f"✅ Clean laps available: {len(filtered)}")

# --- TRAIN MODELS PER COMPOUND ---

for compound in TARGET_COMPOUNDS:
    print(f"\n🏎️ Training model for {compound} tires...")

    compound_laps = filtered[filtered['Compound'].str.contains(compound, case=False, na=False)].copy()

    if compound_laps.empty:
        print(f"⚠️ No laps found for compound {compound}, skipping...")
        continue

    X = compound_laps[FEATURES]
    y = compound_laps['LapTime']

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=2)),
        ('linreg', LinearRegression())
    ])

    pipeline.fit(X_train, y_train)

    r2_val = pipeline.score(X_val, y_val)
    print(f"✅ Model trained. Validation R²: {r2_val:.4f}")

    model_output = {
        'model': pipeline,
        'feature_names': FEATURES,
        'degree': 2,
        'compound': compound
    }

    save_path = OUTPUT_DIR / f"tire_model_{compound.lower()}.pkl"
    joblib.dump(model_output, save_path)
    print(f"💾 Model saved to: {save_path}")

# --- OPTIONAL: Preview Example Degradation ---

print("\n📈 Plotting example degradation prediction...")

plt.figure(figsize=(10,6))

for compound in TARGET_COMPOUNDS:
    model_file = OUTPUT_DIR / f"tire_model_{compound.lower()}.pkl"
    if not model_file.exists():
        continue

    model_data = joblib.load(model_file)
    model = model_data['model']

    # Simulate degradation across tyre life
    simulated = pd.DataFrame({
        'TyreLife': np.arange(1, 31),
        'TrackTemp': np.full(30, 30),
        'AirTemp': np.full(30, 25),
        'Pressure': np.full(30, 1010),
        'TotalAggressionScore': np.full(30, 0.75)
    })

    predictions = model.predict(simulated)

    plt.plot(simulated['TyreLife'], predictions, label=compound)

plt.xlabel("Lap Number")
plt.ylabel("Predicted Lap Time (seconds)")
plt.title("Predicted Tire Degradation - Monaco Tire Models v3")
plt.legend()
plt.grid(True)
plt.show()

print("\n✅ Done!")
