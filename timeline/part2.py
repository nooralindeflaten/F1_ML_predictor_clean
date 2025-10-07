import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

####
def get_degradation_data(laps,weather_df):
    deg_data = []

    for _, lap in laps.iterlaps():
        try:
            car_data = lap.get_car_data()
            speed_avg = car_data['Speed'].mean()
            tyrelife = lap['TyreLife']
            compound = lap['Compound']
            laptime = lap['LapTime'].total_seconds()
            lap_time = lap['LapStartTime'].to_pytimedelta()

            # Find closest weather timestamp
            weather_row = weather_df.iloc[(weather_df['Time'] - lap_time).abs().argmin()]
            track_temp = weather_row['TrackTemp']
            pressure = weather_row['Pressure']
            air_temp = weather_row['AirTemp']

            deg_data.append({
                'lap_number': lap['LapNumber'],
                'compound': compound,
                'tyrelife': tyrelife,
                'laptime': laptime,
                'speed_avg': speed_avg,
                'track_temp': track_temp,
                'pressure': pressure,
                'air_temp': air_temp
            })
        except Exception as e:
            print(f"Skipping lap due to error: {e}")
    
    return pd.DataFrame(deg_data)

print(get_degradation_data(fp1,fp1.get_weather_data()))
def all_weather(all_laps_by_session):
    for sess in all_laps_by_session:
        weather_df = all_laps_by_session[sess].get_weather_data()
        laps = all_laps_by_session[sess]
        weather_fp1 = get_degradation_data(laps,weather_df)
        sns.lmplot(data=weather_fp1, x='tyrelife', y='speed_avg', hue='compound')
        plt.title("Tyre Degradation – Avg Speed vs Tyre Life")

all_weather(all_laps_by_session=all_laps_by_session)


# Cell 7 
import pandas as pd

def build_practice_df_d(lap_summary_df,practice):
    # Step 1: Parse LapStartTime to align with car data timestamps
    lap_summary_df['LapStartTime'] = pd.to_timedelta(lap_summary_df['LapStartTime'])

    # Step 2: Convert car_data time to timedelta
    # Step 3: Group car data into laps
    lap_aggregates = []

    for _, lap in lap_summary_df.iterlaps():
        try:
            car_data = lap.get_car_data().add_distance()  # You can drop .add_distance() if not needed

            avg_speed = car_data['Speed'].mean()
            avg_rpm = car_data['RPM'].mean()
            avg_throttle = car_data['Throttle'].mean()
            avg_brake = car_data['Brake'].mean()
            weather_data = lap.get_weather_data()

            lap_aggregates.append({
                str(practice): practice,
                'LapNumber': lap['LapNumber'],
                'speed_avg': avg_speed,
                'rpm_avg': avg_rpm,
                'throttle_avg': avg_throttle,
                'brake_avg': avg_brake,
                'TrackTemp': weather_data['TrackTemp'],
                'Pressure': weather_data['Pressure'],
                'AirTemp': weather_data['AirTemp'],
                'Humidity': weather_data['Humidity'],
                'WindSpeed': weather_data['WindSpeed'],
                'Rainfall': weather_data['Rainfall'],
                'WindDirection': weather_data['WindDirection']
            })
        except Exception as e:
            print(f"Skipping lap {lap.LapNumber} due to error: {e}")

    agg_df = pd.DataFrame(lap_aggregates)

    # Step 4: Merge aggregates with lap_summary
    combined_df = lap_summary_df.merge(agg_df, on='LapNumber', how='left')


    return combined_df


weather = {
    'track_temp': 54.7,
    'pressure': 1015.2,
    'humidity': 70.0  # Optional: add what you have
}

# Assuming your raw dataframes are named:
# leclerc_laps, leclerc_car_data
practice_df = build_practice_df_d(fp1,'FP1')

practice_df['FP1']  # View the output!

def label_lap_type(df, push_z=0.75):
    out = df.copy()
    out["LapTime_s"] = out["LapTime"].dt.total_seconds()
    # heuristic baseline: median of accurate, non-pit laps
    base = out.loc[(~out["Deleted"]) & (out["IsAccurate"]) & out["PitOutTime"].isna() & out["PitInTime"].isna(), "LapTime_s"].median()
    # simple z-threshold for push (faster than baseline by fraction)
    out["LapType"] = "COOL"
    out.loc[out["PitOutTime"].notna() | out["PitInTime"].notna(), "LapType"] = "INOUT"
    out.loc[(out["LapTime_s"] <= base * (1 - push_z*0.1)) & (out["LapType"] == "COOL"), "LapType"] = "PUSH"
    return out

def stint_summary(df):
    g = (df[df["LapType"]=="PUSH"]
         .groupby(["Stint","Compound"], dropna=False)
         .agg(n_laps=("LapNumber","count"),
              best_s=("LapTime", lambda x: x.min().total_seconds()),
              mean_s=("LapTime", lambda x: x.mean().total_seconds()),
              tyre_min=("TyreLife","min"), tyre_max=("TyreLife","max"))
         .reset_index())
    return g


import numpy as np
import pandas as pd

def fit_poly_deg(df, deg=2):
    X = df["TyreLife"].astype(float).to_numpy()
    y = df["LapTime"].dt.total_seconds().to_numpy()
    mask = np.isfinite(X) & np.isfinite(y)
    if mask.sum() < deg+1:
        return None
    coefs = np.polyfit(X[mask], y[mask], deg)
    yhat = np.polyval(coefs, X[mask])
    r2 = 1 - ((y[mask]-yhat)**2).sum() / ((y[mask]-y[mask].mean())**2).sum()
    return {"coefs": coefs.tolist(), "r2": float(r2)}

def attach_weather(laps_df, weather_df, tolerance="2s"):
    w = weather_df.copy().sort_values("Time")
    l = laps_df.copy().sort_values("LapStartTime")
    merged = pd.merge_asof(l, w, left_on="LapStartTime", right_on="Time", direction="nearest", tolerance=pd.to_timedelta(tolerance))
    return merged
