# models/profiles/car_profile.py
class CarProfile:
    def __init__(self, team_name, driver_number, year, race_id):
        self.team_name = team_name
        self.driver_number = driver_number
        self.year = year
        self.race_id = race_id
        
        # --- Aerodynamic Components ---
        self.front_wing = None
        self.rear_wing = None
        self.floor = None
        self.diffuser = None
        
        # --- Power Unit Components ---
        self.ice = None  # Internal Combustion Engine
        self.mgu_k = None  # Kinetic Motor Generator Unit
        self.mgu_h = None  # Heat Motor Generator Unit
        self.turbocharger = None
        self.energy_store = None
        self.control_electronics = None
        
        # --- Cooling & Brake Systems ---
        self.brake_ducts = None
        self.brake_fluid_system = None
        self.radiator = None
        self.oil_inlet_system = None
        
        # --- Transmission / Gearbox ---
        self.gearbox_case = None
        self.gearbox_driveline = None
        self.gear_change_mechanism = None
        
        # --- Setup Configuration (guesses later based on track) ---
        self.downforce_level = None
        self.top_speed_bias = None
        self.cornering_bias = None
        
        # --- Reliability Issues ---
        self.pre_race_replacements = []
        self.failures_or_warnings = []

    def load_fia_replacements(self, fia_documents):
        """
        Attach FIA-reported pre-race replacements from parsed reports.
        """
        pass  # Later we'll parse FIA PDFs and fill self.pre_race_replacements

    def infer_track_setup(self, track_profile):
        """
        Guess downforce/top speed settings based on circuit profile.
        """
        pass  # Later we can link it to Monaco style / Monza style etc.

    def summarize_profile(self):
        """
        Print or export the full car technical profile.
        """
        pass
