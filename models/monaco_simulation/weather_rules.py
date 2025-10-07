# models/monaco_simulation/weather_rules.py
def is_crossover_to_inters(track_temp, rain_intensity):
    return track_temp < 30 and rain_intensity > 0.5

def should_stay_out_on_softs(rain_intensity):
    return rain_intensity < 0.3

def correct_rainfall_based_on_compound(laps_df):
    """
    Correct Rainfall values based on the tire compound.
    
    If a lap is on Intermediate or Wet tires, set Rainfall = 1 (True).
    Otherwise, keep original Rainfall value.
    
    Args:
        laps_df (pd.DataFrame): Laps dataframe with 'Compound' and 'Rainfall' columns.
    
    Returns:
        pd.DataFrame: Corrected laps dataframe.
    """
    laps_df = laps_df.copy()  # Don't modify original df directly (safety)
    
    # Set Rainfall = 1 if driver is on Inters or Wets
    laps_df['Rainfall_Corrected'] = laps_df.apply(
        lambda row: 1 if row['Compound'].upper() in ['INTERMEDIATE', 'WET'] else row['Rainfall'],
        axis=1
    )
    
    return laps_df
