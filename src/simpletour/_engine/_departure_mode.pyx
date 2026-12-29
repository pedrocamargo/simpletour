# distutils: language = c++
# cython: language_level=3, boundscheck=False, wraparound=False
"""Destination logsums and tour departure time and mode choice (departure_mode.hpp).

Both kernels take the objects that hold their arrays: `SkimStore` (skims, with the bike distances to the stations
where a mode is bike-and-ride), `DepartureModeCoefficients` (coefficients), `Stations` (stations; `Stations.empty` for a
region without them) and `Settings` (settings, whose `mode_table` gives the modes and nests), plus the candidate stations
of every station-access mode and the parking cost of every zone (float64[Z]). A zone may also charge by the hour
(`parking`), and some car drivers park free. A mode's constants, person terms and
expected sums are at its row in the table, in the last axis of `coefficients.asc`. The VoT bands are the columns of
`coefficients.cost_by_band`: each has its own cost coefficient, and the other terms of `mode_terms`.

Where a purpose has `log_cost`, `cost_income_elasticity` or `cost_distance_elasticity`, the utility of a payment of
`paid` currency on a leg of d km of road is f * (max(d, dmin) / d0) ^ -alpha * (cost * paid + log_cost * ln(1 + paid)),
with f the factor of the tour's income. The payments are each car leg's driving cost and tolls, each transit fare, the
destination's parking, its hourly charge and the lot's daily cost; those paid once a tour take the road distance from
home to the destination in the reference period. Between zones without a road path, the damping is 1.
"""

from libc.stdint cimport int8_t, int32_t, int64_t, uint8_t, uint64_t, uintptr_t

import numpy as np

from simpletour import _keys as keys
from simpletour import _terms as terms

_BIKE_AND_RIDE = terms.KINDS.index("bike_and_ride")
_PARKED = (terms.KINDS.index("park_and_ride"), _BIKE_AND_RIDE)  # the kinds that leave a vehicle at the station

cdef extern from "departure_mode.hpp" namespace "simpletour" nogil:
    cdef struct Skims:
        const float* road
        const float* transit
        const float* active
        const float* road_zs
        const float* road_sz
        const float* transit_zs
        const float* transit_sz
        const float* bike_zs
        const float* bike_sz
        const int32_t* transit_period
        int64_t Z, S
        int32_t P, PT, n_transit

    cdef struct Modes:
        int32_t n, n_nests
        const int8_t* kind
        const int32_t* transit
        const int32_t* nest
        const int64_t* code
        const double* speed_kmh
        const double* max_km
        const int64_t* at
        const int32_t* k
        const uint8_t* priced
        const int32_t* nest_parent
        const int64_t* nest_code

    cdef struct Model:
        Skims skims
        Modes modes
        int32_t n_purposes, n_fares, n_bands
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
        const double* mode_out_hour
        const double* mode_ret_hour
        const double* mode_duration
        const double* parking_rate
        const double* parking_cap
        const double* free_share
        const double* zone_terms
        const double* zone_segment_terms
        const float* const* distance_terms
        int32_t ref_period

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
        const int8_t* band
        const double* person_terms
        const uint8_t* free_parking
        const double* cost_scale

    cdef struct Observed:
        const int8_t* mode
        const int8_t* out_hour
        const int8_t* ret_hour
        double* terms
        double* offset
        double* departure
        uint8_t* window
        double* log_probability
        double* parking_hours
        double* parking_pairs
        double* shift_pairs
        float* paid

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
        double* expected, bint by_mode) except +
    void observed_tours_kernel "simpletour::observed_tours"(
        const Model& model, const Model& probes, const Tours& tours, const Observed& observed) except +


cdef const void* _data(list keep, array, dtype):
    # Data pointer of the array as contiguous dtype; keep holds the reference that the pointer needs
    array = np.ascontiguousarray(array, dtype)
    keep.append(array)
    cdef const uint8_t[::1] view = array.reshape(-1).view(np.uint8)
    return &view[0]


cdef Model _model(list keep, skims, coefficients, stations, candidates, settings, parking_cost, zone_fares,
                  parking=None, band_scale=None):
    cdef Model m
    m.skims.P, _, m.skims.Z, _ = skims._road.shape
    m.skims.S = skims._road_zs.shape[3]
    m.skims.PT = len(skims.transit_periods)
    m.skims.n_transit = len(skims.transit_groups)
    m.skims.road = <const float*>_data(keep, skims._road, np.float32)
    m.skims.transit = <const float*>_data(keep, skims._transit, np.float32)
    m.skims.active = <const float*>_data(keep, skims._active, np.float32)
    m.skims.road_zs = <const float*>_data(keep, skims._road_zs, np.float32)
    m.skims.road_sz = <const float*>_data(keep, skims._road_sz, np.float32)
    m.skims.transit_zs = <const float*>_data(keep, skims._transit_zs, np.float32)
    m.skims.transit_sz = <const float*>_data(keep, skims._transit_sz, np.float32)
    m.skims.transit_period = <const int32_t*>_data(keep, skims._transit_period_of, np.int32)

    table = settings._mode_table
    m.skims.bike_zs = NULL  # read by bike-and-ride only
    m.skims.bike_sz = NULL
    if _BIKE_AND_RIDE in table.kind:
        if skims._bike_zs is None:
            raise ValueError("bike_and_ride needs the bike distances to the stations: SkimStore(bike_to_stations=True)")
        m.skims.bike_zs = <const float*>_data(keep, skims._bike_zs, np.float32)
        m.skims.bike_sz = <const float*>_data(keep, skims._bike_sz, np.float32)
    m.modes.n, m.modes.n_nests = len(table.names), len(table.nests)
    if len(candidates) != m.modes.n:
        raise ValueError(f"expected the candidates of {m.modes.n} modes, got {len(candidates)}")
    if coefficients.asc.shape[2] != m.modes.n or coefficients.nest_scale.shape[1] != m.modes.n_nests:
        raise ValueError(f"expected the constants of {m.modes.n} modes and the scales of {m.modes.n_nests} nests")
    m.modes.kind = <const int8_t*>_data(keep, table.kind, np.int8)
    m.modes.transit = <const int32_t*>_data(keep, table.transit, np.int32)
    m.modes.nest = <const int32_t*>_data(keep, table.nest, np.int32)
    m.modes.code = <const int64_t*>_data(keep, table.code, np.int64)
    m.modes.speed_kmh = <const double*>_data(keep, table.speed_kmh, np.float64)
    m.modes.max_km = <const double*>_data(keep, table.max_km, np.float64)
    # the parked modes with a capacity, whose lots are priced (_steps.departure_mode._price_lots)
    m.modes.priced = <const uint8_t*>_data(keep, [bool(column) for column in table.capacity], np.uint8)
    m.modes.nest_parent = <const int32_t*>_data(keep, table.nest_parent, np.int32)
    m.modes.nest_code = <const int64_t*>_data(keep, table.nest_code, np.int64)
    # the candidates of each station-access mode, one table after the other
    sizes = [0 if c is None else c.size for c in candidates]
    m.modes.k = <const int32_t*>_data(keep, [0 if c is None else c.shape[1] for c in candidates], np.int32)
    m.modes.at = <const int64_t*>_data(keep, np.cumsum(sizes) - sizes, np.int64)
    tables = [np.empty(0, np.int32), *(np.ravel(c) for c in candidates if c is not None)]
    m.candidates = <const int32_t*>_data(keep, np.concatenate(tables), np.int32)

    m.n_purposes = coefficients.mode_terms.shape[0]
    # the terms of each purpose with the cost of each VoT band
    m.n_bands = coefficients.cost_by_band.shape[1]
    mode_terms = np.repeat(coefficients.mode_terms[:, None], m.n_bands, axis=1)
    mode_terms[:, :, terms.MODE_TERMS.index("cost")] = coefficients.cost_by_band
    if band_scale is not None:  # the cost coefficients of each purpose and band times its income factor
        mode_terms[:, :, [terms.MODE_TERMS.index("cost"), terms.MODE_TERMS.index("log_cost")]] *= band_scale[..., None]
    m.ref_period = settings._reference_index
    m.mode_terms = <const double*>_data(keep, mode_terms, np.float64)
    m.los = <const double*>_data(keep, settings._los_params, np.float64)
    # the fare of every fare class on every transit group
    m.n_fares = settings._fares.shape[0]
    fares = np.reshape(settings._fares, (m.n_fares, m.skims.n_transit, len(terms.FARE_PARAMS)))
    m.fares = <const double*>_data(keep, fares, np.float64)
    # a person type of the kernels may be a pair of person type and departure segment
    pairs = coefficients.out_hour_pt.shape[1] // len(settings._fare_class)
    m.fare_class = <const int8_t*>_data(keep, np.repeat(settings._fare_class, pairs), np.int8)
    m.n_fare_zones = 0
    if zone_fares is not None:
        m.n_fare_zones = zone_fares.fare.shape[zone_fares.fare.ndim - 1]  # not [-1]: wraparound is off
        between = np.reshape(zone_fares.fare, (m.n_fares, m.skims.n_transit, m.n_fare_zones, m.n_fare_zones))
        m.zone_fare = <const double*>_data(keep, between, np.float64)
        m.fare_zone = <const int32_t*>_data(keep, zone_fares.zone, np.int32)
        m.station_fare_zone = <const int32_t*>_data(keep, zone_fares.station, np.int32)
    m.asc = <const double*>_data(keep, coefficients.asc, np.float64)
    m.nest_scale = <const double*>_data(keep, coefficients.nest_scale, np.float64)
    m.time_scale = <const double*>_data(keep, coefficients.time_scale, np.float64)
    m.lot_scale = <const double*>_data(keep, coefficients.lot_scale, np.float64)
    m.hour_period = <const int8_t*>_data(keep, settings._hour_period, np.int8)
    m.parking_cost = <const double*>_data(keep, parking_cost, np.float64)
    m.parking_rate = m.parking_cap = m.free_share = m.zone_terms = m.zone_segment_terms = NULL
    m.distance_terms = NULL
    if parking is not None:  # the hourly rate and the cap of every zone
        m.parking_rate = <const double*>_data(keep, parking[0], np.float64)
        m.parking_cap = <const double*>_data(keep, parking[1], np.float64)
    # the lots of each parked mode; a lot without capacity is closed
    lots = (np.count_nonzero(np.isin(table.kind, _PARKED)), m.skims.S)
    m.daily_cost = <const double*>_data(keep, np.broadcast_to(stations.daily_cost, lots), np.float64)
    shadow_price = np.where(stations.capacity > 0, stations.shadow_price, -np.inf)
    m.shadow_price = <const double*>_data(keep, np.broadcast_to(shadow_price, lots), np.float64)
    m.out_hour = <const double*>_data(keep, coefficients.out_hour, np.float64)
    m.ret_hour = <const double*>_data(keep, coefficients.ret_hour, np.float64)
    m.duration = <const double*>_data(keep, coefficients.duration, np.float64)
    m.out_hour_type = <const double*>_data(keep, coefficients.out_hour_pt, np.float64)
    m.ret_hour_type = <const double*>_data(keep, coefficients.ret_hour_pt, np.float64)
    m.duration_type = <const double*>_data(keep, coefficients.duration_pt, np.float64)
    m.n_person_types = coefficients.out_hour_pt.shape[1]
    m.mode_out_hour = m.mode_ret_hour = m.mode_duration = NULL
    if coefficients.out_hour_mode.any() or coefficients.ret_hour_mode.any() or coefficients.duration_mode.any():
        if coefficients.out_hour_mode.shape[1] != m.modes.n:
            raise ValueError(f"expected the hour shifts of {m.modes.n} modes")
        m.mode_out_hour = <const double*>_data(keep, coefficients.out_hour_mode, np.float64)
        m.mode_ret_hour = <const double*>_data(keep, coefficients.ret_hour_mode, np.float64)
        m.mode_duration = <const double*>_data(keep, coefficients.duration_mode, np.float64)
    return m


cdef Tours _tours(list keep, person_id, purpose, instance, origin, destination, person_type, segment, can_drive, band,
                  person_terms, free_parking=None, cost_scale=None):
    cdef Tours tours
    tours.n = len(person_id)
    tours.person_id = <const int64_t*>_data(keep, person_id, np.int64)
    tours.purpose = <const int8_t*>_data(keep, purpose, np.int8)
    tours.instance = <const int8_t*>_data(keep, instance, np.int8)
    tours.origin = <const int32_t*>_data(keep, origin, np.int32)
    tours.destination = <const int32_t*>_data(keep, destination, np.int32)
    tours.person_type = <const int8_t*>_data(keep, person_type, np.int8)
    tours.segment = <const int8_t*>_data(keep, segment, np.int8)
    tours.can_drive = <const uint8_t*>_data(keep, can_drive, np.uint8)
    tours.band = NULL
    if band is not None:
        tours.band = <const int8_t*>_data(keep, band, np.int8)
    tours.person_terms = NULL
    if person_terms is not None:
        tours.person_terms = <const double*>_data(keep, person_terms, np.float64)
    tours.free_parking = NULL
    if free_parking is not None:
        tours.free_parking = <const uint8_t*>_data(keep, free_parking, bool)
    tours.cost_scale = NULL
    if cost_scale is not None:
        tours.cost_scale = <const double*>_data(keep, cost_scale, np.float64)
    return tours


def destination_logsums(skims, coefficients, stations, candidates, settings, parking_cost, float[:, :, :, ::1] out,
                        zone_fares=None, parking=None, free_share=None, band_scale=None, zone_terms=None,
                        zone_segment_terms=None, distance_terms=None):
    """
    Departure time and mode logsum for every origin, purpose, logsum segment and destination.

    It is the root logsum of the nested logit over all modes and period pairs, with the purpose-level departure terms
    and `zone_terms`, and without person terms. The logsum segments are the car sufficiencies 0, 1 and 2, then 1 and 2
    without the modes that need a driver, for persons who can't drive; these five are repeated for every fare class, and
    those of the fare classes for every VoT band: segment (band * fare classes + fare class) * 5 + s.

    Parameters
    ----------
    skims : SkimStore
        Road, transit and active level of service between zones, and between zones and stations; by bike too where a
        mode is bike-and-ride.
    coefficients : DepartureModeCoefficients
        Departure time and mode coefficients. The purposes are the rows of its arrays, and the VoT bands the columns of
        its `cost_by_band`.
    stations : Stations
        Stations; `Stations.empty` for a region without them. Its `daily_cost`, `capacity` and `shadow_price` have one
        row per parked mode, park-and-ride or bike-and-ride, in table order, or are by station where there is one
        parked mode or none. A lot with capacity 0 is closed.
    candidates : list
        One entry per mode of the table: int32 (Z, k), the candidate stations of a station-access mode from each zone,
        padded with -1; None for the other modes.
    settings : Settings
        Periods, level of service parameters, the mode table (`mode_table`) and `fares`: float64 (fare classes, transit
        groups, 3), the fare of each class on each transit group, or (fare classes, 3) with one group.
    parking_cost : numpy.ndarray
        float64[Z], the parking cost of every zone.
    out : numpy.ndarray
        float32 (Z, NP, 5 * fare classes * VoT bands, Z), filled with the logsums by origin, purpose, logsum segment
        and destination.
    zone_fares : ZoneFares, optional
        The fares between fare zones, where the settings give them: `fare` by fare class and transit group, or by fare
        class with one group.
    parking : tuple of numpy.ndarray, optional
        (rate, cap), float64[Z] each: the hourly parking charge of every zone and the most a tour pays of it, inf
        without a cap. A car driver pays it by the hours from `out_hour` to `ret_hour`, at least one.
    free_share : numpy.ndarray, optional
        float64 (NP, Z): the share of each purpose's car drivers who pay no parking at each zone, neither its cost nor
        its hourly charge. A logsum is the mean of that with and without parking, by this share.
    band_scale : numpy.ndarray, optional
        float64 (NP, VoT bands): the income factor of the cost coefficients of each purpose and band; 1 without.
    zone_terms : numpy.ndarray, optional
        float64 (NP, modes of the table, Z): utility added to each mode by the destination zone; none without.
    zone_segment_terms : numpy.ndarray, optional
        float64 (VoT bands, car sufficiencies, modes of the table, Z): what the travellers of each VoT band and car
        sufficiency add to `zone_terms`; none without.
    distance_terms : dict, optional
        By the row of a mode in the table, float32 (Z, Z): utility added to it by origin and destination.

    Returns
    -------
    None
        The logsums are written into `out`, -inf where no mode is available.
    """
    cdef list keep = []
    cdef Model model = _model(keep, skims, coefficients, stations, candidates, settings, parking_cost, zone_fares,
                              parking, band_scale)
    if free_share is not None:
        model.free_share = <const double*>_data(keep, free_share, np.float64)
    if zone_terms is not None:
        model.zone_terms = <const double*>_data(keep, zone_terms, np.float64)
    if zone_segment_terms is not None:
        model.zone_segment_terms = <const double*>_data(keep, zone_segment_terms, np.float64)
    if distance_terms:
        addresses = np.zeros(model.modes.n, np.uintp)
        for m, values in distance_terms.items():
            addresses[m] = <uintptr_t>_data(keep, values, np.float32)
        model.distance_terms = <const float* const*>_data(keep, addresses, np.uintp)
    with nogil:
        destination_logsums_kernel(model, &out[0, 0, 0, 0])


def simulate_tours(skims, coefficients, stations, candidates, settings, parking_cost, person_id, purpose, instance,
                   origin, destination, person_type, segment, can_drive, band=None, person_terms=None, expected=False,
                   zone_fares=None, parking=None, free_parking=None, cost_scale=None, by_mode=False):
    """
    Departure time, mode, hours and stations of every tour.

    The tours of a person must be contiguous and in scheduling order: a tour can't overlap the hours of the person's
    tours before it.

    Parameters
    ----------
    skims : SkimStore
        Road, transit and active level of service between zones, and between zones and stations; by bike too where a
        mode is bike-and-ride.
    coefficients : DepartureModeCoefficients
        Departure time and mode coefficients. The purposes are the rows of its arrays.
    stations : Stations
        Stations, as `destination_logsums` takes them. An open lot adds its `shadow_price` to the utility of parking
        there.
    candidates : list
        The candidate stations of every station-access mode, as `destination_logsums` takes them.
    settings : Settings
        As `destination_logsums` takes them, and the seed of the draws.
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
        int8[n], the person's index in `Settings.person_types`.
    segment : numpy.ndarray
        int8[n], the household's car sufficiency: 0 no car, 1 fewer cars than adults, 2 otherwise.
    can_drive : numpy.ndarray
        bool[n], whether the person is of driving age.
    band : numpy.ndarray, optional
        int8[n], the VoT band of the person, a column of `coefficients.cost_by_band`; all in the first without.
    person_terms : numpy.ndarray, optional
        float64 (n, modes of the table), utility added to each mode from person and household columns, zone terms and
        distance terms.
    expected : bool, optional
        Also return the sums of the tours' probabilities by mode, period pair, outbound hour, return hour and the hours
        between the two.
    zone_fares : ZoneFares, optional
        As `destination_logsums` takes them.
    parking : tuple of numpy.ndarray, optional
        As `destination_logsums` takes it.
    free_parking : numpy.ndarray, optional
        bool[n], the tours that pay no parking at their destination; all pay without.
    cost_scale : numpy.ndarray, optional
        float64[n], the factor of each tour's cost coefficients by its household's income, read where its purpose has
        a form of cost; 1 without.
    by_mode : bool, optional
        With `expected`, also return the sums by mode and outbound hour, and by mode and return hour.

    Returns
    -------
    dict of str to numpy.ndarray
        Arrays by name. The first seven are fields of `Tours`, -1 where not set:

        - `mode`: int8[n], the mode's row in the mode table; -1 when no mode is available, and then every other field
          is -1 too.
        - `out_period`: int8[n], outbound period index.
        - `ret_period`: int8[n], return period index.
        - `out_hour`: int8[n], outbound hour, counted from `day_start`.
        - `ret_hour`: int8[n], return hour, counted from `day_start`.
        - `out_station`: int32[n], the station index of the outbound leg of a station-access mode: its lot, or the
          station where its traveller is dropped.
        - `ret_station`: int32[n], that of the return leg: the same lot, or the station where its traveller is met.
        - `expected_lot_use`: float64 (parked modes, S), the sum over tours of the probability of parking at each
          station by each park-and-ride and bike-and-ride mode, in table order: complete for the modes with a
          capacity, whose lots are priced, and for the others only with `expected`.
        - `expected_mode`: float64 (NP, modes of the table), with `expected`: the sum of probabilities by purpose and
          mode.
        - `expected_pair`: float64[NP, n_pairs], with `expected`: by purpose and period pair, as `Settings._pairs`.
        - `expected_out_hour`: float64[NP, 24], with `expected`: by purpose and outbound hour, as `out_hour`.
        - `expected_ret_hour`: float64[NP, 24], with `expected`: by purpose and return hour, as `ret_hour`.
        - `expected_duration`: float64[NP, 24], with `expected`: by purpose and hours from `out_hour` to `ret_hour`.
        - `expected_out_hour_mode`: float64 (NP, modes, 24), with `expected` and `by_mode`: by purpose, mode and
          outbound hour.
        - `expected_ret_hour_mode`: float64 (NP, modes, 24), likewise by return hour.
    """
    cdef list keep = []
    cdef Model model = _model(keep, skims, coefficients, stations, candidates, settings, parking_cost, zone_fares,
                              parking)
    cdef Py_ssize_t n = len(person_id)
    result = {name: np.empty(n, np.int8) for name in ("mode", "out_period", "ret_period", "out_hour", "ret_hour")}
    result |= {name: np.empty(n, np.int32) for name in ("out_station", "ret_station")}

    cdef Tours tours = _tours(keep, person_id, purpose, instance, origin, destination, person_type, segment, can_drive,
                              band, person_terms, free_parking, cost_scale)

    cdef DrawKeys draws
    draws.seed = settings.seed
    draws.step_mode = keys.DEPARTURE_MODE
    draws.step_lot = keys.PNR_LOT
    draws.step_knr = keys.KNR_STATION_OUT
    draws.step_hours = keys.DEPARTURE_HOURS
    draws.purpose_code = <const int64_t*>_data(keep, settings._purpose_codes, np.int64)
    draws.station_id = <const int64_t*>_data(keep, stations.centroid_id, np.int64)
    draws.node_base = keys.NODE_BASE

    cdef Choices choices
    choices.mode = <int8_t*>_data(keep, result["mode"], np.int8)
    choices.out_period = <int8_t*>_data(keep, result["out_period"], np.int8)
    choices.ret_period = <int8_t*>_data(keep, result["ret_period"], np.int8)
    choices.out_hour = <int8_t*>_data(keep, result["out_hour"], np.int8)
    choices.ret_hour = <int8_t*>_data(keep, result["ret_hour"], np.int8)
    choices.out_station = <int32_t*>_data(keep, result["out_station"], np.int32)
    choices.ret_station = <int32_t*>_data(keep, result["ret_station"], np.int32)

    parked = np.count_nonzero(np.isin(settings._mode_table.kind, _PARKED))
    result["expected_lot_use"] = np.empty((parked, model.skims.S))
    cdef double* lot_use = <double*>_data(keep, result["expected_lot_use"], np.float64)
    cdef double* sums = NULL
    if expected:
        n_modes, n_pairs = model.modes.n, model.skims.P * (model.skims.P + 1) // 2
        hours = n_modes + n_pairs  # where the sums by hour start
        table = np.empty((model.n_purposes, hours + (3 + (2 * n_modes if by_mode else 0)) * terms.HOURS))
        result["expected_mode"] = table[:, :n_modes]
        result["expected_pair"] = table[:, n_modes:hours]
        for name in ("out_hour", "ret_hour", "duration"):
            result[f"expected_{name}"] = table[:, hours:hours + terms.HOURS]
            hours += terms.HOURS
        if by_mode:
            for name in ("out_hour", "ret_hour"):
                by_hour = table[:, hours:hours + n_modes * terms.HOURS]
                result[f"expected_{name}_mode"] = by_hour.reshape(model.n_purposes, n_modes, terms.HOURS)
                hours += n_modes * terms.HOURS
        sums = <double*>_data(keep, table, np.float64)
    cdef bint mode_sums = by_mode
    with nogil:
        simulate_tours_kernel(model, tours, draws, choices, lot_use, sums, mode_sums)
    return result


def observed_tours(skims, coefficients, probes, stations, candidates, settings, parking_cost, person_id, purpose,
                   instance, origin, destination, person_type, segment, can_drive, band, person_terms, mode, out_hour,
                   ret_hour, zone_fares=None, parking=None, free_parking=None, cost_scale=None, paid=False):
    """
    The leaves of observed tours, for estimation: what each utility term multiplies, the rest, and the probabilities.

    Nothing is drawn, and it runs on one thread. The arguments are those of `simulate_tours`, and the observed choices.

    Parameters
    ----------
    probes : DepartureModeCoefficients
        `coefficients` with a purpose for every (purpose, estimated term): row `r * K + t` of `mode_terms` has 1 in
        of the t-th estimated term, the shares and the fixed cost parameters of purpose `r` and 0 elsewhere,
        `cost_by_band` has one band, and the other arrays repeat row `r`. The estimated terms are the K of
        `terms.ESTIMATED_TERMS`.
    destination : numpy.ndarray
        int32[n], the destination zone index, -1 where unknown.
    mode : numpy.ndarray
        int8[n], the observed mode's row in the mode table, -1 where unknown.
    out_hour : numpy.ndarray
        int8[n], the observed outbound hour, counted from `day_start`, -1 where unknown.
    ret_hour : numpy.ndarray
        int8[n], the observed return hour, likewise.
    zone_fares, parking, free_parking, cost_scale : optional
        As `simulate_tours` takes them.
    paid : bool, optional
        Give `paid` too.

    Returns
    -------
    dict of str to numpy.ndarray
        Pairs are the period pairs in the order of `Settings._pairs`.

        - `terms`: float64 (n, modes, pairs, K), what term `t` multiplies on the mode and period pair: minutes,
          currency, boardings beyond the first; for `cost` and `log_cost` with their income factor and damping. 0 where
          `offset` is -inf.
        - `offset`: float64 (n, modes, pairs), what the legs hold beyond the terms: 0 for a mode without stations, -inf
          where the mode can't make the pair or the person can't use the mode. For a car driver who pays an hourly
          charge, the `cost` term holds the mean charge of the pair's hour pairs too, and `offset` the rest of what the
          charge adds to the departure term. The utility of a leaf is the mode's constant and person terms +
          `departure` + `shift_pairs` + the tour's coefficients times `terms` + `offset`.
        - `departure`: float64 (n, pairs), the departure term of the tour over the hour pairs that the person's earlier
          observed tours leave free, on the purpose's hour terms; -inf for a pair with none.
        - `shift_pairs`: float64 (n, modes, pairs), what a mode's shifts of the hour terms add to `departure` for that
          mode; 0 for a mode without.
        - `window`: bool (n, 24, 24), the free hour pairs.
        - `log_probability`: float64 (n, 2), ln P(observed mode) and ln P(observed hours given that mode); NaN where not
          observed, -inf where the model rules it out.
        - `parking_hours`: float64 (n, 24), the utility of the hourly charge of a car driver by the hours from
          `out_hour` to `ret_hour`; 0 for a tour that pays none.
        - `parking_pairs`: float64 (n, pairs), what that charge adds to `departure` for a car driver; 0 for a tour that
          pays none.
        - `paid`, with `paid`: float32 (n, modes, pairs, 2, 3), what of the `cost` and `log_cost` terms the outbound
          legs, the return legs and what is paid once a tour hold.

        A tour without a destination has no legs: its `terms` are 0, its `offset` -inf and its `log_probability` NaN.
    """
    cdef list keep = []
    cdef Model model = _model(keep, skims, coefficients, stations, candidates, settings, parking_cost, zone_fares,
                              parking)
    cdef Model probe = _model(keep, skims, probes, stations, candidates, settings, parking_cost, zone_fares)
    # a probe's lot cost is its daily cost alone
    parked = np.count_nonzero(np.isin(settings._mode_table.kind, _PARKED))
    probe.shadow_price = <const double*>_data(keep, np.zeros((parked, model.skims.S)), np.float64)
    cdef Tours tours = _tours(keep, person_id, purpose, instance, origin, destination, person_type, segment, can_drive,
                              band, person_terms, free_parking, cost_scale)

    n, n_modes, n_pairs = len(person_id), model.modes.n, model.skims.P * (model.skims.P + 1) // 2
    result = {
        "terms": np.zeros((n, n_modes, n_pairs, len(terms.ESTIMATED_TERMS))),
        "offset": np.full((n, n_modes, n_pairs), -np.inf),
        "departure": np.empty((n, n_pairs)),
        "window": np.empty((n, terms.HOURS, terms.HOURS), bool),
        "log_probability": np.full((n, 2), np.nan),
        "parking_hours": np.zeros((n, terms.HOURS)),
        "parking_pairs": np.zeros((n, n_pairs)),
        "shift_pairs": np.zeros((n, n_modes, n_pairs)),
    }
    cdef Observed observed
    observed.mode = <const int8_t*>_data(keep, mode, np.int8)
    observed.out_hour = <const int8_t*>_data(keep, out_hour, np.int8)
    observed.ret_hour = <const int8_t*>_data(keep, ret_hour, np.int8)
    observed.terms = <double*>_data(keep, result["terms"], np.float64)
    observed.offset = <double*>_data(keep, result["offset"], np.float64)
    observed.departure = <double*>_data(keep, result["departure"], np.float64)
    observed.window = <uint8_t*>_data(keep, result["window"], bool)
    observed.log_probability = <double*>_data(keep, result["log_probability"], np.float64)
    observed.parking_hours = <double*>_data(keep, result["parking_hours"], np.float64)
    observed.parking_pairs = <double*>_data(keep, result["parking_pairs"], np.float64)
    observed.shift_pairs = <double*>_data(keep, result["shift_pairs"], np.float64)
    observed.paid = NULL
    if paid:
        result["paid"] = np.zeros((n, n_modes, n_pairs, 2, 3), np.float32)
        observed.paid = <float*>_data(keep, result["paid"], np.float32)
    with nogil:
        observed_tours_kernel(model, probe, tours, observed)
    return result
