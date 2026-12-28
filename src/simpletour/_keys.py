"""Fixed codes for keyed draws. Never renumber: a changed code changes every draw that uses it."""

# Step ids, the `step` of every chooser key
WORK_LOCATION = 1
SCHOOL_LOCATION = 2
CAR_OWNERSHIP = 3
TOUR_FREQUENCY = 4
TOUR_DESTINATION = 5
DEPARTURE_MODE = 6
PNR_LOT = 7  # the lots under each park-and-ride period pair
KNR_STATION_OUT = 8  # the (outbound, return) station pairs under each kiss-and-ride period pair
KNR_STATION_RET = 9  # not drawn since 0.3: the return station is part of the pair above
DEPARTURE_HOURS = 10
STOP_FREQUENCY = 11
STOP_PURPOSE = 12
STOP_LOCATION = 13
WORK_FROM_HOME = 14
COMMUTES_TODAY = 15  # whether a worker of a hybrid tier of work from home commutes on the simulated day
FREE_PARKING = 16  # whether a worker parks free at work
CAPACITY_ORDER = 17  # the order in which the choosers of a zone over its capacity keep it, with method cap
STOP_NUMBER = 18  # the number of stops of a leg that has any
OUT_OF_HOME_NUMBER = 19  # the out-of-home tours of an anchor tour
OUT_OF_HOME_PURPOSE = 20
OUT_OF_HOME_DESTINATION = 21
OUT_OF_HOME_HOURS = 22  # the hour of leaving the anchor and the hours away
OUT_OF_HOME_MODE = 23

PURPOSES = {"work": 1, "education": 2, "escort": 3, "shopping": 4, "personal_business": 5, "social": 6}
# The code of a mode named after its kind, unless it gives another
KINDS = {
    "car_driver": 1,
    "car_passenger": 2,
    "transit": 3,
    "park_and_ride": 4,
    "kiss_and_ride": 5,
    "walk": 6,
    "bike": 7,
    "bike_and_ride": 8,
}
# The code of a nest of one of these names, unless it gives another: its node's is NODE_BASE + 100 + code
NESTS = {"car": 0, "transit": 1, "active": 2}

# Internal nodes of a choice tree use NODE_BASE + a code, so they never collide with zone, station or leaf ids
NODE_BASE = 1 << 40
