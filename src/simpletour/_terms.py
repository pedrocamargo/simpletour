"""Fixed vocabularies and dense array layouts shared by the coefficient loader, the kernels and the steps.

The order of every tuple here is part of the kernels' interface: never reorder, only append.
"""

# The kinds of mode, each with its utility formula in the kernels: every mode is an instance of one
KINDS = ("car_driver", "car_passenger", "transit", "park_and_ride", "kiss_and_ride", "walk", "bike", "bike_and_ride")
PARKED_KINDS = ("park_and_ride", "bike_and_ride")  # one station both ways, whose lots have a capacity and a daily cost

# Car sufficiency: 0 no car, 1 fewer cars than adults, 2 at least one car per adult
N_SEGMENTS = 3
# The segments of the destination logsums: the car sufficiencies, then 1 and 2 of persons under the driving age, who
# have no car driver or park-and-ride. In car sufficiency 0 nobody has them. Each fare class of each VoT band has its
# own five, in order: segment (band × fare classes + fare class) × 5 + s.
N_LOGSUM_SEGMENTS = 5

PERSON_TYPES = (
    "full_time_worker",
    "part_time_worker",
    "university_student",
    "non_worker",
    "retired",
    "driving_age_student",
    "school_child",
    "preschool",
)
"""The person types that tour frequency, transit fares and departure time shifts are by"""

# Utility terms of the departure-time and mode choice, one row per purpose (float64[n_purposes, len(MODE_TERMS)])
MODE_TERMS = (
    "car_time",  # per minute of car driver time, both legs
    "car_passenger_time",  # per minute of car passenger time
    "cost",  # per currency unit: operating cost, tolls, parking, fares, lot cost
    "transit_ivt",  # per minute in vehicle
    "transit_wait",  # per minute waiting
    "transit_walk",  # per minute walking (access, egress, transfers)
    "transit_boarding",  # per boarding beyond the first
    "walk_time",  # per minute, walk mode
    "bike_time",  # per minute, bike mode
    "access_car_time",  # per minute of car time to a park-and-ride lot or kiss-and-ride station
    "parking_share",  # multiplier: share of the destination zone's parking cost a tour pays
    "passenger_cost_share",  # multiplier: share of car operating cost and tolls a car passenger pays
    "log_cost",  # per unit of ln(1 + currency) of each payment, beside `cost`
    # Fixed parameters of the cost coefficients, `cost` and `log_cost`, which aren't estimated
    "cost_income_elasticity",  # they are times (income_reference / household income) ^ this
    "income_reference",  # in the households' income unit
    "cost_distance_elasticity",  # they are times (max(road km, minimum) / reference) ^ -this
    "cost_distance_reference",  # km
    "cost_distance_minimum",  # km
)

# The terms that estimation gives a column each, in the kernels' order: those before parking_share, then log_cost
ESTIMATED_TERMS = (*MODE_TERMS[: MODE_TERMS.index("parking_share")], "log_cost")

# Settings-level constants of the level-of-service formulas (float64[len(LOS_PARAMS)])
LOS_PARAMS = (
    "operating_cost_per_km",
    "walk_speed_kmh",
    "bike_speed_kmh",
    "max_walk_km",
    "max_bike_km",
)

# The transit fare of a leg, one row per fare class (float64[n_fares, len(FARE_PARAMS)])
FARE_PARAMS = (
    "base",
    "per_extra_boarding",  # per boarding beyond the first
    "per_km",  # per km of road distance
)

# Skim fields, in the order of the SkimStore arrays' second axis
ROAD_FIELDS = ("time", "distance", "toll")  # minutes, km, currency
TRANSIT_FIELDS = ("ivt", "wait", "walk", "boardings")  # minutes, minutes, minutes, count (0 = no transit)
ACTIVE_FIELDS = ("walk_distance", "bike_distance")  # km

HOURS = 24
