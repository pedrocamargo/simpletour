# distutils: language = c++
# cython: language_level=3, boundscheck=False, wraparound=False
"""Destination logsums and tour departure time and mode choice (departure_mode.hpp).

Both kernels take the objects that hold their arrays: `SkimStore` (skims), `DepartureModeCoefficients`
(coefficients), `Stations` (stations; `Stations.empty` for a region without them) and `Settings` (settings, whose
`mode_table` gives the modes and nests), plus the parking cost of every zone (float64[Z]).
"""

from libc.stdint cimport int8_t, int32_t, int64_t, uint8_t, uint64_t

import numpy as np

from simpletour import _keys as keys
from simpletour import _terms as terms

_PARK_AND_RIDE, _KISS_AND_RIDE = terms.KINDS.index("park_and_ride"), terms.KINDS.index("kiss_and_ride")

cdef extern from "departure_mode.hpp" namespace "simpletour" nogil:
    cdef struct Skims:
        const float* road
        const float* transit
        const float* active
        const float* road_zs
        const float* road_sz
        const float* transit_zs
        const float* transit_sz
        const int32_t* transit_period
        int64_t Z, S
        int32_t P, PT, n_transit

    cdef struct Modes:
        int32_t n, n_ids, n_nests
        const int8_t* kind
        const int32_t* transit
        const int32_t* parent
        const int32_t* id
        const int64_t* code
        const double* speed_kmh
        const double* max_km
        const int64_t* at
        const int32_t* k
        const int32_t* nest_parent
        const int64_t* nest_code

    cdef struct Model:
        Skims skims
        Modes modes
        int32_t n_purposes, n_fares
        const double* mode_terms
        const double* los
        const double* fares
        const int8_t* fare_class
        int32_t n_fare_zones
        const double* zone_fare
        const int32_t* fare_zone
        const int32_t* station_fare_zone
        const double* asc
        const double* nest_scale
        const double* time_scale
        const double* lot_scale
        const int8_t* hour_period
        const double* parking_cost
        const double* daily_cost
        const double* shadow_price
        const int32_t* candidates
        const double* out_hour
        const double* ret_hour
        const double* duration
        const double* out_hour_type
        const double* ret_hour_type
        const double* duration_type
        int32_t n_person_types

    cdef struct Tours:
        int64_t n
        const int64_t* person_id
        const int8_t* purpose
        const int8_t* instance
        const int32_t* origin
        const int32_t* destination
        const int8_t* person_type
        const int8_t* segment
        const uint8_t* can_drive
        const double* person_terms

    cdef struct DrawKeys:
        uint64_t seed, step_mode, step_lot, step_knr, step_hours
        const int64_t* purpose_code
        const int64_t* station_id
        int64_t node_base

    cdef struct Choices:
        int8_t* mode
        int8_t* out_period
        int8_t* ret_period
        int8_t* out_hour
        int8_t* ret_hour
        int32_t* out_station
        int32_t* ret_station

    void destination_logsums_kernel "simpletour::destination_logsums"(const Model& model, float* out) except +
    void simulate_tours_kernel "simpletour::simulate_tours"(
        const Model& model, const Tours& tours, const DrawKeys& keys, const Choices& choices, double* lot_use,
        double* expected) except +


cdef const void* _data(list keep, array, dtype):
    # Data pointer of the array as contiguous dtype; keep holds the reference that the pointer needs
    array = np.ascontiguousarray(array, dtype)
    keep.append(array)
    cdef const uint8_t[::1] view = array.reshape(-1).view(np.uint8)
    return &view[0]


cdef Model _model(list keep, skims, coefficients, stations, settings, parking_cost, zone_fares):
    cdef Model m
    m.skims.P, _, m.skims.Z, _ = skims.road.shape
    m.skims.S = skims.road_zs.shape[3]
    m.skims.PT = skims.transit.shape[0]
    m.skims.n_transit = 1  # the SkimStore's transit arrays are one group
    m.skims.road = <const float*>_data(keep, skims.road, np.float32)
    m.skims.transit = <const float*>_data(keep, skims.transit, np.float32)
    m.skims.active = <const float*>_data(keep, skims.active, np.float32)
    m.skims.road_zs = <const float*>_data(keep, skims.road_zs, np.float32)
    m.skims.road_sz = <const float*>_data(keep, skims.road_sz, np.float32)
    m.skims.transit_zs = <const float*>_data(keep, skims.transit_zs, np.float32)
    m.skims.transit_sz = <const float*>_data(keep, skims.transit_sz, np.float32)
    m.skims.transit_period = <const int32_t*>_data(keep, skims.transit_period_of, np.int32)

    table = settings.mode_table
    m.modes.n = len(table.mode)
    m.modes.n_ids = len(terms.MODES)
    m.modes.n_nests = len(table.nest)
    m.modes.kind = <const int8_t*>_data(keep, table.kind, np.int8)
    m.modes.transit = <const int32_t*>_data(keep, table.transit, np.int32)
    m.modes.parent = <const int32_t*>_data(keep, table.parent, np.int32)
    m.modes.id = <const int32_t*>_data(keep, table.mode, np.int32)
    m.modes.code = <const int64_t*>_data(keep, table.code, np.int64)
    m.modes.speed_kmh = <const double*>_data(keep, table.speed_kmh, np.float64)
    m.modes.max_km = <const double*>_data(keep, table.max_km, np.float64)
    m.modes.nest_parent = <const int32_t*>_data(keep, table.nest_parent, np.int32)
    m.modes.nest_code = <const int64_t*>_data(keep, table.nest_code, np.int64)
    # the candidates of each station-access mode, one table after the other: lots, or kiss-and-ride stations
    candidates = {_PARK_AND_RIDE: stations.pnr_candidates, _KISS_AND_RIDE: stations.knr_candidates}
    of_mode = [candidates.get(kind) for kind in table.kind.tolist()]
    sizes = [0 if c is None else c.size for c in of_mode]
    m.modes.k = <const int32_t*>_data(keep, [0 if c is None else c.shape[1] for c in of_mode], np.int32)
    m.modes.at = <const int64_t*>_data(keep, np.cumsum([0, *sizes[:-1]]), np.int64)
    tables = [np.empty(0, np.int32), *(c.ravel() for c in of_mode if c is not None)]
    m.candidates = <const int32_t*>_data(keep, np.concatenate(tables), np.int32)

    m.n_purposes = coefficients.mode_terms.shape[0]
    m.mode_terms = <const double*>_data(keep, coefficients.mode_terms, np.float64)
    m.los = <const double*>_data(keep, settings.los_params, np.float64)
    m.fares = <const double*>_data(keep, settings.fares, np.float64)
    m.n_fares = settings.fares.shape[0]
    m.fare_class = <const int8_t*>_data(keep, settings.fare_class, np.int8)
    m.n_fare_zones = 0
    if zone_fares is not None:
        m.n_fare_zones = zone_fares.fare.shape[1]
        m.zone_fare = <const double*>_data(keep, zone_fares.fare, np.float64)
        m.fare_zone = <const int32_t*>_data(keep, zone_fares.zone, np.int32)
        m.station_fare_zone = <const int32_t*>_data(keep, zone_fares.station, np.int32)
    m.asc = <const double*>_data(keep, coefficients.asc[:, :, table.mode], np.float64)
    m.nest_scale = <const double*>_data(keep, coefficients.nest_scale[:, table.nest], np.float64)
    m.time_scale = <const double*>_data(keep, coefficients.time_scale, np.float64)
    m.lot_scale = <const double*>_data(keep, coefficients.lot_scale, np.float64)
    m.hour_period = <const int8_t*>_data(keep, settings.hour_period, np.int8)
    m.parking_cost = <const double*>_data(keep, parking_cost, np.float64)
    m.daily_cost = <const double*>_data(keep, stations.daily_cost, np.float64)
    # a lot without capacity is closed
    shadow_price = np.where(stations.capacity > 0, stations.shadow_price, -np.inf)
    m.shadow_price = <const double*>_data(keep, shadow_price, np.float64)
    m.out_hour = <const double*>_data(keep, coefficients.out_hour, np.float64)
    m.ret_hour = <const double*>_data(keep, coefficients.ret_hour, np.float64)
    m.duration = <const double*>_data(keep, coefficients.duration, np.float64)
    m.out_hour_type = <const double*>_data(keep, coefficients.out_hour_pt, np.float64)
    m.ret_hour_type = <const double*>_data(keep, coefficients.ret_hour_pt, np.float64)
    m.duration_type = <const double*>_data(keep, coefficients.duration_pt, np.float64)
    m.n_person_types = coefficients.out_hour_pt.shape[1]
    return m


def destination_logsums(skims, coefficients, stations, settings, parking_cost, float[:, :, :, ::1] out,
                        zone_fares=None):
    """
    Departure time and mode logsum for every origin, purpose, logsum segment and destination.

    It is the root logsum of the nested logit over all modes and period pairs, with the purpose-level departure terms
    and without person terms. The logsum segments are the car sufficiencies 0, 1 and 2, then 1 and 2 without car driver
    and park-and-ride, for persons who can't drive; these five are repeated for every fare class.

    Parameters
    ----------
    skims : SkimStore
        Road, transit and active level of service between zones, and between zones and stations.
    coefficients : DepartureModeCoefficients
        Departure time and mode coefficients. The purposes are the rows of its arrays.
    stations : Stations
        Stations with the candidates of every zone set; `Stations.empty` for a region without them. A lot with capacity
        0 is closed.
    settings : Settings
        Periods, level of service parameters and enabled modes.
    parking_cost : numpy.ndarray
        float64[Z], the parking cost of every zone.
    out : numpy.ndarray
        float32 (Z, NP, 5 * fare classes, Z), filled with the logsums by origin, purpose, logsum segment and
        destination.
    zone_fares : ZoneFares, optional
        The fares between fare zones, where the settings give them.

    Returns
    -------
    None
        The logsums are written into `out`, -inf where no mode is available.
    """
    cdef list keep = []
    cdef Model model = _model(keep, skims, coefficients, stations, settings, parking_cost, zone_fares)
    with nogil:
        destination_logsums_kernel(model, &out[0, 0, 0, 0])


def simulate_tours(skims, coefficients, stations, settings, parking_cost, person_id, purpose, instance, origin,
                   destination, person_type, segment, can_drive, person_terms=None, expected=False, zone_fares=None):
    """
    Departure time, mode, hours and stations of every tour.

    The tours of a person must be contiguous and in scheduling order: a tour can't overlap the hours of the person's
    tours before it.

    Parameters
    ----------
    skims : SkimStore
        Road, transit and active level of service between zones, and between zones and stations.
    coefficients : DepartureModeCoefficients
        Departure time and mode coefficients. The purposes are the rows of its arrays.
    stations : Stations
        Stations with the candidates of every zone set; `Stations.empty` for a region without them. A lot with capacity
        0 is closed, and the others add their `shadow_price` to the utility of parking there.
    settings : Settings
        Periods, level of service parameters, enabled modes and the seed of the draws.
    parking_cost : numpy.ndarray
        float64[Z], the parking cost of every zone.
    person_id : numpy.ndarray
        int64[n], the person who makes each tour; a key of the draws.
    purpose : numpy.ndarray
        int8[n], the tour's purpose index.
    instance : numpy.ndarray
        int8[n], the number of the tour among the person's tours of its purpose, from 1.
    origin : numpy.ndarray
        int32[n], the home zone index.
    destination : numpy.ndarray
        int32[n], the destination zone index.
    person_type : numpy.ndarray
        int8[n], the person's index in `terms.PERSON_TYPES`.
    segment : numpy.ndarray
        int8[n], the household's car sufficiency: 0 no car, 1 fewer cars than adults, 2 otherwise.
    can_drive : numpy.ndarray
        bool[n], whether the person is of driving age.
    person_terms : numpy.ndarray, optional
        float64[n, 7], utility added to each mode from person and household columns.
    expected : bool, optional
        Also return the sums of the tours' probabilities by mode, period pair, outbound hour and return hour.
    zone_fares : ZoneFares, optional
        The fares between fare zones, where the settings give them.

    Returns
    -------
    dict of str to numpy.ndarray
        Arrays by name. The first eight are fields of `Tours`, -1 where not set:

        - `mode`: int8[n], index in `terms.MODES`; -1 when no mode is available, and then every other field is -1 too.
        - `out_period`: int8[n], outbound period index.
        - `ret_period`: int8[n], return period index.
        - `out_hour`: int8[n], outbound hour, counted from `day_start`.
        - `ret_hour`: int8[n], return hour, counted from `day_start`.
        - `pnr_lot`: int32[n], station index of the park-and-ride lot.
        - `knr_out_station`: int32[n], station index of the outbound kiss-and-ride station.
        - `knr_ret_station`: int32[n], station index of the return kiss-and-ride station.
        - `expected_lot_use`: float64[S], the sum over tours of the probability of parking at each station.
        - `expected_mode`: float64[NP, 7], with `expected`: the sum of probabilities by purpose and mode.
        - `expected_pair`: float64[NP, n_pairs], with `expected`: by purpose and period pair, as `Settings.pairs`.
        - `expected_out_hour`: float64[NP, 24], with `expected`: by purpose and outbound hour, as `out_hour`.
        - `expected_ret_hour`: float64[NP, 24], with `expected`: by purpose and return hour, as `ret_hour`.
    """
    cdef list keep = []
    cdef Model model = _model(keep, skims, coefficients, stations, settings, parking_cost, zone_fares)
    cdef Py_ssize_t n = len(person_id)
    result = {name: np.empty(n, np.int8) for name in ("mode", "out_period", "ret_period", "out_hour", "ret_hour")}
    result |= dict.fromkeys(("pnr_lot", "knr_out_station", "knr_ret_station"))  # from the stations of each tour
    stations_of = {name: np.empty(n, np.int32) for name in ("out", "ret")}

    cdef Tours tours
    tours.n = n
    tours.person_id = <const int64_t*>_data(keep, person_id, np.int64)
    tours.purpose = <const int8_t*>_data(keep, purpose, np.int8)
    tours.instance = <const int8_t*>_data(keep, instance, np.int8)
    tours.origin = <const int32_t*>_data(keep, origin, np.int32)
    tours.destination = <const int32_t*>_data(keep, destination, np.int32)
    tours.person_type = <const int8_t*>_data(keep, person_type, np.int8)
    tours.segment = <const int8_t*>_data(keep, segment, np.int8)
    tours.can_drive = <const uint8_t*>_data(keep, can_drive, np.uint8)
    tours.person_terms = NULL
    if person_terms is not None:
        tours.person_terms = <const double*>_data(keep, person_terms, np.float64)

    cdef DrawKeys draws
    draws.seed = settings.seed
    draws.step_mode = keys.DEPARTURE_MODE
    draws.step_lot = keys.PNR_LOT
    draws.step_knr = keys.KNR_STATION_OUT
    draws.step_hours = keys.DEPARTURE_HOURS
    draws.purpose_code = <const int64_t*>_data(keep, settings.purpose_codes, np.int64)
    draws.station_id = <const int64_t*>_data(keep, stations.centroid_id, np.int64)
    draws.node_base = keys.NODE_BASE

    cdef Choices choices
    choices.mode = <int8_t*>_data(keep, result["mode"], np.int8)
    choices.out_period = <int8_t*>_data(keep, result["out_period"], np.int8)
    choices.ret_period = <int8_t*>_data(keep, result["ret_period"], np.int8)
    choices.out_hour = <int8_t*>_data(keep, result["out_hour"], np.int8)
    choices.ret_hour = <int8_t*>_data(keep, result["ret_hour"], np.int8)
    choices.out_station = <int32_t*>_data(keep, stations_of["out"], np.int32)
    choices.ret_station = <int32_t*>_data(keep, stations_of["ret"], np.int32)

    result["expected_lot_use"] = np.empty(model.skims.S)
    cdef double* lot_use = <double*>_data(keep, result["expected_lot_use"], np.float64)
    cdef double* sums = NULL
    if expected:
        n_modes, n_pairs = len(terms.MODES), model.skims.P * (model.skims.P + 1) // 2
        table = np.empty((model.n_purposes, n_modes + n_pairs + 2 * terms.HOURS))
        result["expected_mode"] = table[:, :n_modes]
        result["expected_pair"] = table[:, n_modes:-2 * terms.HOURS]
        result["expected_out_hour"] = table[:, -2 * terms.HOURS:-terms.HOURS]
        result["expected_ret_hour"] = table[:, -terms.HOURS:]
        sums = <double*>_data(keep, table, np.float64)
    with nogil:
        simulate_tours_kernel(model, tours, draws, choices, lot_use, sums)
    # The kind of each mode; the last entry, -1, is that of no mode
    kind = np.full(len(terms.MODES) + 1, -1, np.int8)
    kind[settings.mode_table.mode] = settings.mode_table.kind
    park, kiss = kind[result["mode"]] == _PARK_AND_RIDE, kind[result["mode"]] == _KISS_AND_RIDE
    result["pnr_lot"] = np.where(park, stations_of["out"], -1)
    result["knr_out_station"] = np.where(kiss, stations_of["out"], -1)
    result["knr_ret_station"] = np.where(kiss, stations_of["ret"], -1)
    return result
