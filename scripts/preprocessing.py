import fastf1

def get_driver_laps(session, driver_code):
    laps = session.laps[session.laps['Driver']==driver_code]
    return laps

def extract_lap_data(laps, lap_number):
    lap = laps[laps['LapNumber'] == lap_number].iloc[0]
    return lap.get_car_data(), lap.get_pos_data()
