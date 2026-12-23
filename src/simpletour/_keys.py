"""Fixed codes for keyed draws. Never renumber: a changed code changes every draw that uses it."""

# Step ids, the `step` of every chooser key
WORK_LOCATION = 1
SCHOOL_LOCATION = 2
CAR_OWNERSHIP = 3
TOUR_FREQUENCY = 4
TOUR_DESTINATION = 5
DEPARTURE_MODE = 6
PNR_LOT = 7
KNR_STATION_OUT = 8
KNR_STATION_RET = 9
DEPARTURE_HOURS = 10
STOP_FREQUENCY = 11
STOP_PURPOSE = 12
STOP_LOCATION = 13
WORK_FROM_HOME = 14

PURPOSES = {"work": 1, "education": 2, "escort": 3, "shopping": 4, "personal_business": 5, "social": 6}
MODES = {"car_driver": 1, "car_passenger": 2, "walk_transit": 3, "pnr": 4, "knr": 5, "walk": 6, "bike": 7}

# Internal nodes of a choice tree use NODE_BASE + a code, so they never collide with zone, station or leaf ids
NODE_BASE = 1 << 40
