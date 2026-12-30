import dataclasses
import shutil

import numpy as np
import pandas as pd
import pytest
from region import (
    BIKE,
    CAR_DRIVER,
    CAR_PASSENGER,
    KNR,
    MODES,
    PNR,
    WALK,
    WALK_TRANSIT,
    SyntheticSupply,
    matrix,
    set_skims,
)
from test_model import bike_and_ride_model
from test_settings import edit
from test_welfare import copy_of

from simpletour import DemandModel
from simpletour import _terms as terms
from simpletour._data.containers import Tours
from simpletour._data.modes import load_modes
from simpletour._engine import _rng
from simpletour._steps import departure_mode, logsums, long_term, tours
from simpletour._terms import ACTIVE_FIELDS


@pytest.fixture
def model(ctx):
    """The context with the tours and destinations of the steps before this one"""
    long_term.run(ctx)
    tours.run(ctx)
    return ctx


@pytest.fixture
def expected_use(monkeypatch):
    """The expected lot use of every run of the step"""
    runs, simulate = [], departure_mode._departure_mode.simulate_tours

    def record(*args, **kwargs):
        result = simulate(*args, **kwargs)
        runs.append(result["expected_lot_use"][0])  # of the one parked mode, park-and-ride
        return result

    monkeypatch.setattr(departure_mode._departure_mode, "simulate_tours", record)
    return runs


def test_choices_are_complete_and_consistent(model):
    n = len(model.tours)
    departure_mode.run(model)
    tours, settings, population = model.tours, model.settings, model.population

    assert len(tours) == n and (tours.mode >= 0).all()
    order = tours.person_index.astype(np.int64) * 100 + tours.purpose * 10 + tours.instance
    assert (np.diff(order) > 0).all()
    assert (tours.out_hour >= 0).all() and (tours.ret_hour >= tours.out_hour).all()
    np.testing.assert_array_equal(tours.out_period, settings._hour_period[tours.out_hour])
    np.testing.assert_array_equal(tours.ret_period, settings._hour_period[tours.ret_hour])

    no_car = model.segment[tours.household_index] == 0
    too_young = population.age[tours.person_index] < settings.driving_age
    drives = np.isin(tours.mode, (CAR_DRIVER, PNR))
    assert no_car.any() and (too_young & ~no_car).any() and drives.any()
    assert not drives[no_car | too_young].any()

    pnr, knr = tours.mode == PNR, tours.mode == KNR
    assert pnr.any() and knr.any()
    np.testing.assert_array_equal(tours.ret_station[pnr], tours.out_station[pnr])  # the lot, both ways
    for station in (tours.out_station, tours.ret_station):
        assert (station[~(pnr | knr)] == -1).all()
        for used, candidates in ((pnr, model.stations.candidates["pnr"]), (knr, model.stations.candidates["knr"])):
            assert (station[used, None] == candidates[tours.origin[used]]).any(axis=1).all()

    # No two tours of a person overlap: in order of departure, each starts when the one before it is back
    day = np.lexsort((tours.ret_hour, tours.out_hour, tours.person_index))
    person, out, ret = tours.person_index[day], tours.out_hour[day], tours.ret_hour[day]
    same = person[1:] == person[:-1]
    assert same.any() and (out[1:][same] >= ret[:-1][same]).all()


def test_same_choices_and_lot_prices_for_any_thread_count(model):
    tours, stations = model.tours, model.stations
    stations.capacity[:] = 1  # every lot in use gets a price, from sums over the tours
    results = []
    try:
        for threads in (0, 1):
            _rng.set_num_threads(threads)
            model.tours, stations.shadow_price[:] = tours.take(slice(None)), 0
            departure_mode.run(model)
            results.append((model.tours, stations.shadow_price.copy()))
    finally:
        _rng.set_num_threads(0)
    (first, price), (second, other) = results
    np.testing.assert_array_equal(other, price)
    for field in dataclasses.fields(Tours):
        np.testing.assert_array_equal(getattr(second, field.name), getattr(first, field.name), field.name)


def test_expected_departure(model):
    tours = model.tours.take(slice(None))
    model.stations.capacity[:] = 1  # several passes of the lot prices, whose sums are still over every tour
    departure_mode.run(model)
    assert not model.expected_departure
    chosen = model.tours.mode
    model.tours, model.stations.shadow_price[:] = tours, 0
    departure_mode.run(model, expected=True)

    np.testing.assert_array_equal(model.tours.mode, chosen)
    n_purposes = len(model.settings.purposes)
    per_purpose = np.bincount(model.tours.purpose, minlength=n_purposes)
    assert model.expected_departure["mode"].shape == (n_purposes, len(MODES))
    assert model.expected_departure["out_hour"].shape == (n_purposes, terms.HOURS)
    assert model.expected_departure["ret_hour"].shape == (n_purposes, terms.HOURS)
    assert model.expected_departure["duration"].shape == (n_purposes, terms.HOURS)
    for sums in model.expected_departure.values():
        np.testing.assert_allclose(sums.sum(axis=1), per_purpose)


def test_closed_and_unused_lots(model, expected_use):
    stations = model.stations
    unused = np.flatnonzero(~stations.serves["pnr"])[0]  # no zone's candidate lot
    stations.capacity[unused], stations.shadow_price[unused] = 1, -2.0
    tours = model.tours.take(slice(None))
    departure_mode.run(model)
    assert expected_use[-1][unused] == 0 and stations.shadow_price[unused] == 0  # a price that nobody pays goes

    closed = np.argmax(expected_use[-1])
    stations.capacity[closed] = 0
    model.tours = tours
    departure_mode.run(model)
    parked = model.tours.mode == PNR
    assert expected_use[-1][closed] == 0 and not (model.tours.out_station[parked] == closed).any()


def test_lot_prices_bring_use_to_capacity(model, expected_use):
    model.coefficients.departure_mode.asc[:, :, PNR] += 3  # enough park-and-ride tours to fill the lots
    stations, tours = model.stations, model.tours.take(slice(None))
    stations.capacity[:] = np.inf  # no limit
    departure_mode.run(model)
    assert len(expected_use) == 1 and not stations.shadow_price.any()  # one pass where no lot is full
    stations.capacity[:] = np.ceil(expected_use[0] / 2)
    full = stations.capacity > 0

    model.tours = tours.take(slice(None))
    departure_mode.run(model)
    passes = len(expected_use) - 1
    np.testing.assert_allclose(expected_use[-1][full] / stations.capacity[full], 1, atol=0.01)
    assert 1 < passes < 10 and (stations.shadow_price[full] < 0).all()

    # The next run is one pass over every tour at the same prices, which chooses as the passes did
    chosen, model.tours = model.tours, tours.take(slice(None))
    departure_mode.run(model)
    assert len(expected_use) == passes + 2
    for field in dataclasses.fields(Tours):
        np.testing.assert_array_equal(getattr(model.tours, field.name), getattr(chosen, field.name), field.name)

    stations.capacity[full] *= 100  # room for everyone: the prices go back to 0
    stations.capacity[np.argmax(full)] = np.inf  # one with a price loses its limit altogether
    model.tours = tours
    departure_mode.run(model)
    assert not stations.shadow_price.any()


def test_person_and_household_columns(model):
    coefficients = model.coefficients.departure_mode
    coefficients.person_columns = {"car_passenger": {"sex": {"form": "linear", "value": 100.0}}}
    departure_mode.run(model)
    boosted = model.population.person_columns["sex"][model.tours.person_index] == 1
    passenger = model.tours.mode == CAR_PASSENGER
    assert passenger[boosted].all() and not passenger[~boosted].all()

    coefficients.person_columns = {"car_passenger": {"hh_size": {"form": "linear", "value": 100.0}}}
    departure_mode.run(model)
    assert (model.tours.mode == CAR_PASSENGER).all()

    bands = {"form": "bands", "edges": [40.0], "values": [0.0, 100.0]}
    coefficients.person_columns = {"car_passenger": {"age": bands}}
    departure_mode.run(model)
    older = model.population.age[model.tours.person_index] >= 40
    passenger = model.tours.mode == CAR_PASSENGER
    assert passenger[older].all() and not passenger[~older].all()


def test_zone_columns_of_the_destination(model):
    coefficients = model.coefficients.departure_mode
    zones = len(model.landuse.zone_ids)
    model.landuse.columns["centre"] = (np.arange(zones) < zones // 2).astype(np.float64)
    departure_mode.run(model)
    before = model.tours.mode == WALK_TRANSIT

    def shopping_logsums():
        logsums.reset(model)
        position = logsums.need(model, model.settings.purposes.index("shopping"))
        return model.logsums[:, position].copy()

    without = shopping_logsums()
    coefficients.zone_columns = {"walk_transit": {"centre": {"form": "linear", "value": 2.0}}}
    gain = shopping_logsums() - without  # by origin, segment and destination
    assert np.nanmax(gain[..., : zones // 2]) > 0.1 and not np.nan_to_num(gain[..., zones // 2 :]).any()
    departure_mode.run(model)
    after = model.tours.mode == WALK_TRANSIT
    central = model.landuse.column("centre")[model.tours.destination] == 1
    assert after[central].sum() > before[central].sum()
    # Tours elsewhere see the same utilities; but for the later tours of a person, whose hours the earlier ones take
    first = np.r_[True, model.tours.person_index[1:] != model.tours.person_index[:-1]]
    np.testing.assert_array_equal(after[first & ~central], before[first & ~central])


def test_a_mode_shift_moves_that_mode_s_departures(model):
    tours, coefficients = model.tours.take(slice(None)), model.coefficients.departure_mode
    hour = 7 - model.settings.day_start

    def departures():
        """The expected departures of each mode at the hour, and the work logsums of every segment"""
        model.tours, model.stations.shadow_price[:] = tours.take(slice(None)), 0
        departure_mode.run(model, expected=True, by_mode=True)
        logsums.reset(model)
        position = logsums.need(model, 0)
        at_hour = model.expected_departure["out_hour_mode"].sum(axis=0)[:, hour]
        return at_hour, model.logsums[:, position].copy()

    before, logsum = departures()
    coefficients.out_hour_mode[:, CAR_DRIVER, hour] = 1.0
    after, shifted = departures()
    assert after[CAR_DRIVER] > 1.5 * before[CAR_DRIVER]
    assert (np.delete(after, CAR_DRIVER) < np.delete(before, CAR_DRIVER)).all()
    np.testing.assert_array_equal(shifted[:, 0], logsum[:, 0])  # without a car
    assert (shifted[:, 1:3] >= logsum[:, 1:3]).all() and (shifted[:, 1:3] > logsum[:, 1:3]).mean() > 0.9


def test_a_segment_shift_moves_that_segment_s_departures(model):
    tours, coefficients = model.tours.take(slice(None)), model.coefficients.departure_mode
    hour = 7 - model.settings.day_start

    def departures():
        model.tours, model.stations.shadow_price[:] = tours.take(slice(None)), 0
        departure_mode.run(model)
        return model.tours.out_hour.copy()

    before = departures()
    coefficients.segment_by, coefficients.segment_values = "car_sufficiency", (1, 2)
    for term in ("out_hour", "ret_hour", "duration"):
        setattr(coefficients, f"{term}_seg", np.zeros((len(model.settings.purposes), 3, 24)))
    coefficients.out_hour_seg[:, 1, hour] = 3.0  # fewer cars than adults
    after = departures()
    shifted = model.segment[model.tours.household_index] == 1
    assert (after[shifted] == hour).sum() > 1.5 * (before[shifted] == hour).sum()
    first = np.r_[True, model.tours.person_index[1:] != model.tours.person_index[:-1]]
    np.testing.assert_array_equal(after[first & ~shifted], before[first & ~shifted])


def test_a_table_of_zero_shifts_is_no_table(region, tmp_path):
    folder = shutil.copytree(region.parent, tmp_path / "region", ignore=shutil.ignore_patterns("output"))
    path = folder / "coefficients" / "departure_mode.yml"
    (path.parent / "modes.csv").write_text("purpose,mode,term,hour,value\nwork,car_driver,out_hour,4,0.0\n")
    (path.parent / "sizes.csv").write_text("purpose,segment,term,hour,value\nwork,2,out_hour,4,0.0\n")
    edit(folder / region.name, ["skims", "fare", "person_type"], {"part_time_worker": {"base": 1.0}})
    results = []
    for name, segments in ((None, None), ("modes.csv", {"by": "hh_size", "file": "sizes.csv"})):
        edit(path, ["mode_departure"], name)
        edit(path, ["segment_departure"], segments)
        model = DemandModel(folder / region.name)
        set_skims(model, SyntheticSupply(folder))
        model.run()
        results.append(model.tours)
    pd.testing.assert_frame_equal(results[1], results[0], check_exact=True)


def test_tours_without_a_mode_are_dropped(model):
    driver = {"car_driver": {"kind": "car_driver", "nest": "car"}}  # a model of that one mode, the region's first
    table = load_modes(driver, {"car": {}}, "settings.yml", ("transit",), model.settings._los_params)
    model.settings = dataclasses.replace(model.settings, _mode_table=table)
    coefficients = model.coefficients.departure_mode  # with its constants and its nest's scale only
    coefficients.asc, coefficients.nest_scale = coefficients.asc[..., :1], coefficients.nest_scale[:, :1]
    n = len(model.tours)
    departure_mode.run(model)
    assert 0 < len(model.tours) < n and (model.tours.mode == CAR_DRIVER).all()


def bike_and_ride_tours(model):
    """The context of a model with its candidates, and the tours and destinations of the steps before this one"""
    model._prepare()
    long_term.run(model._context)
    tours.run(model._context)
    return model._context


# Anyone may ride to a station and park the bike there, with or without a car; the bike parks over capacity get a
# price, which brings their expected use to their capacity, and those within it don't
def test_bike_and_ride(region, tmp_path, monkeypatch):
    ctx = bike_and_ride_tours(bike_and_ride_model(region, tmp_path / "bike"))
    table, stations = ctx.settings._mode_table, ctx.stations
    bike = table.names.index("bike_and_ride")
    runs, simulate = [], departure_mode._departure_mode.simulate_tours

    def record(*args, **kwargs):
        result = simulate(*args, **kwargs)
        runs.append(result["expected_lot_use"][1])  # of bike-and-ride, the second parked mode
        return result

    monkeypatch.setattr(departure_mode._departure_mode, "simulate_tours", record)
    stations.capacity[1] = np.inf  # no limit
    chosen = ctx.tours.take(slice(None))
    departure_mode.run(ctx)
    ridden = ctx.tours.mode == bike
    assert ridden.sum() > 50 and not stations.shadow_price[1].any()
    np.testing.assert_array_equal(ctx.tours.ret_station[ridden], ctx.tours.out_station[ridden])
    candidates = stations.candidates["bike_and_ride"][ctx.tours.origin[ridden]]
    assert (ctx.tours.out_station[ridden, None] == candidates).any(axis=1).all()
    no_car = ctx.segment[ctx.tours.household_index] == 0
    too_young = ctx.population.age[ctx.tours.person_index] < ctx.settings.driving_age
    assert (ridden & no_car).any() and (ridden & too_young).any()

    use = runs[-1]
    full = use > 0.2 * use.max()
    stations.capacity[1] = np.where(full, np.ceil(use / 2), np.inf)
    ctx.tours = chosen
    departure_mode.run(ctx)
    np.testing.assert_allclose(runs[-1][full] / stations.capacity[1][full], 1, atol=0.01)
    assert (stations.shadow_price[1][full] < 0).all() and not stations.shadow_price[1][~full].any()


# The bike leg reads the bike skims alone: a station that they don't reach, or beyond the range, is never a candidate
# of bike-and-ride, though the car reaches it
def test_a_station_the_bike_skims_do_not_reach_is_never_a_candidate(region, tmp_path):
    model = bike_and_ride_model(region, tmp_path / "bike")
    table = model.settings._mode_table
    bike_and_ride = table.names.index("bike_and_ride")
    walk, bike = SyntheticSupply(tmp_path / "bike").active_distances()
    zones = len(model.zone_ids)
    unreachable, too_far = model._context.stations.index[:2]  # stations 0 and 1
    bike[:zones, unreachable] = np.inf
    bike[:zones, too_far] = table.max_km[bike_and_ride] + 0.5
    model.skims.set_active(matrix(model.centroid_ids, ACTIVE_FIELDS, np.stack([walk, bike])))
    ctx = bike_and_ride_tours(model)
    candidates = ctx.stations.candidates
    assert not np.isin(candidates["bike_and_ride"], [0, 1]).any() and (candidates["bike_and_ride"] >= 0).any()
    assert np.isin(candidates["pnr"], [0, 1]).any()
    departure_mode.run(ctx)
    ridden = ctx.tours.mode == bike_and_ride
    assert ridden.any() and not np.isin(ctx.tours.out_station[ridden], [0, 1]).any()


# The tours of a run fed back as observed, each with every mode in turn: the probabilities, with the time windows of the
# observed earlier tours and the cost of each band, add up to the expected sums of the run
def test_observed_tours_of_a_run(region, tmp_path):
    ctx = bike_and_ride_tours(bike_and_ride_model(region, tmp_path / "bike"))  # every kind of mode
    three_bands(ctx.population)
    coefficients = ctx.coefficients.departure_mode
    coefficients.cost_by_band = coefficients.cost_by_band * (1.6, 1.0, 0.4)
    ctx.stations.capacity[:] = np.inf  # no lot prices, which the last pass of the run would have moved
    departure_mode.run(ctx, expected=True)
    tours, n_purposes = ctx.tours, len(ctx.settings.purposes)

    data = departure_mode.observed(ctx, tours)
    assert np.isfinite(data["log_probability"]).all()
    some = slice(np.flatnonzero(np.diff(tours.person_index))[99] + 1, None)  # whole persons
    for name, values in departure_mode.observed(ctx, tours, some).items():
        np.testing.assert_array_equal(values, data[name][some], name)

    for m in range(len(ctx.settings._mode_table.names)):
        forced = dataclasses.replace(tours, mode=np.full(len(tours), m, np.int8))
        probabilities = np.exp(departure_mode.observed(ctx, forced)["log_probability"][:, 0])
        sums = np.bincount(tours.purpose, probabilities, n_purposes)
        np.testing.assert_allclose(sums, ctx.expected_departure["mode"][:, m], rtol=1e-10)


# ---- VoT bands ----


def three_bands(population):
    """Income bands of households alike: the band of each is its position modulo 3"""
    population.income_band = (np.arange(len(population.household_id)) % 3).astype(np.int8)


# Each tour takes the cost of its household's band: the tours of a band choose as they do where every band has its cost
def test_tours_take_the_cost_of_their_households_band(model):
    three_bands(model.population)
    model.stations.capacity[:] = np.inf  # no lot prices, which would tie the tours of the bands together
    coefficients, tours = model.coefficients.departure_mode, model.tours
    cost, factors = coefficients.cost_by_band, (3.0, 1.0, 0.3)
    coefficients.cost_by_band = cost * factors
    model.tours = tours.take(slice(None))
    departure_mode.run(model)
    by_band = model.tours
    band = model.population.income_band[by_band.household_index]
    shares = [np.bincount(by_band.mode[band == b], minlength=128) / np.count_nonzero(band == b) for b in (0, 2)]
    assert np.abs(shares[0] - shares[1]).sum() > 0.05  # the bands choose differently
    for b, factor in enumerate(factors):
        coefficients.cost_by_band = cost * factor  # one band, at the cost of band b
        model.tours = tours.take(slice(None))
        departure_mode.run(model)
        own = model.population.income_band[model.tours.household_index] == b
        for field in dataclasses.fields(Tours):
            if (values := getattr(model.tours, field.name)) is not None:  # not of further stops
                np.testing.assert_array_equal(getattr(by_band, field.name)[band == b], values[own], field.name)


# The design's gate: income bands that share one cost, run as three bands in the kernels, make every choice of one band
def test_three_bands_with_one_cost_choose_as_one_band(region):
    runs = []
    for bands in (1, 3):
        demand_model = DemandModel(region)
        set_skims(demand_model, SyntheticSupply(region.parent))
        demand_model._prepare()
        ctx = demand_model._context
        three_bands(ctx.population)
        coefficients = ctx.coefficients.departure_mode
        coefficients.cost_by_band = np.repeat(coefficients.cost_by_band, bands, axis=1)
        long_term.run(ctx)
        tours.run(ctx)
        departure_mode.run(ctx)
        runs.append(ctx)
    one, three = runs
    assert (one.bands, three.bands) == (1, 3)
    # The segments of a band follow those of the band before it: (band * fare classes + fare class) * 5 + segment
    per_band = len(one.settings._fares) * terms.N_LOGSUM_SEGMENTS
    segment, band = three.person_segment(three.segment), three.population.income_band[three.population.household_index]
    np.testing.assert_array_equal(segment, band * per_band + one.person_segment(one.segment))
    for name in ("work_zone", "school_zone", "wfh_tier", "cars"):
        np.testing.assert_array_equal(getattr(three, name), getattr(one, name), name)
    for field in dataclasses.fields(Tours):
        np.testing.assert_array_equal(getattr(three.tours, field.name), getattr(one.tours, field.name), field.name)
    np.testing.assert_array_equal(three.stations.shadow_price, one.stations.shadow_price)


# Costs that differ by band through every step: a model of three bands whose households are all in the last one makes
# the choices of the model of one band with that band's cost, the long-term decisions included
def test_the_last_of_three_bands_chooses_as_one_band_of_its_cost(region, tmp_path):
    def last_band(settings):  # every income reaches both limits
        settings["population"]["income_bands"] = [0, 1]

    one = copy_of(region, tmp_path / "one", utility={"cost": -0.1})
    three = copy_of(region, tmp_path / "three", last_band, {"cost": [-0.4, -0.25, -0.1]})
    one.run()
    three.run()
    assert three._context.bands == 3 and (three._context.population.income_band == 2).all()
    households = [model.households.drop(columns="income_band") for model in (three, one)]
    pd.testing.assert_frame_equal(households[0], households[1])
    pd.testing.assert_frame_equal(three.persons, one.persons)
    tours = [model.tours.drop(columns="income_band") for model in (three, one)]
    pd.testing.assert_frame_equal(tours[0], tours[1])


# The choices of the tours with a cost of -0.5 and `values` in every purpose's utility: whether each walks or
# cycles, which costs nothing. No lot prices, which would tie the tours together
def free_modes(model, tours, **values) -> np.ndarray:
    base = model.coefficients.departure_mode
    mode_terms = base.mode_terms.copy()
    for term, value in ({"cost": -0.5} | values).items():
        mode_terms[:, terms.MODE_TERMS.index(term)] = value
    cost = np.full_like(base.cost_by_band, -0.5)
    model.coefficients.departure_mode = dataclasses.replace(base, mode_terms=mode_terms, cost_by_band=cost)
    model.stations.capacity[:] = np.inf
    model.tours = tours.take(slice(None))
    departure_mode.run(model)
    model.coefficients.departure_mode = base
    assert len(model.tours) == len(tours)
    return np.isin(model.tours.mode, (WALK, BIKE))


def test_a_log_cost_moves_tours_off_the_modes_that_cost(model):
    tours = model.tours
    assert free_modes(model, tours, log_cost=-1.0).mean() > free_modes(model, tours).mean() + 0.01


def test_an_income_elasticity_makes_low_incomes_more_sensitive_to_cost(model):
    tours = model.tours
    income = model.population.income[tours.household_index]
    low, high = income < np.quantile(income, 0.25), income > np.quantile(income, 0.75)
    base = free_modes(model, tours)
    free = free_modes(model, tours, cost_income_elasticity=1.0, income_reference=float(np.median(income)))
    assert free[low].mean() > base[low].mean() + 0.01
    assert free[high].mean() < base[high].mean() - 0.01


def test_distance_damping_makes_long_trips_less_sensitive_to_cost(model):
    tours = model.tours
    distance = model.skims._road[model.settings._reference_index, 1, tours.origin, tours.destination]
    near, far = np.quantile(distance, [0.3, 0.7])
    base = free_modes(model, tours)
    values = {"cost_distance_elasticity": 0.8, "cost_distance_reference": near, "cost_distance_minimum": near}
    free = free_modes(model, tours, **values)
    assert free[distance > far].mean() < base[distance > far].mean() - 0.005


# The bands' incomes scale the cost, so the logsums and the long-term choices have every band, at one cost in the file
def test_an_income_elasticity_gives_a_vot_band_per_income_band(region, tmp_path):
    def bands(settings):
        settings["population"]["income_bands"] = [30_000, 60_000]

    utility = {"cost_income_elasticity": 0.8, "income_reference": 40_000, "log_cost": -0.2}
    model = copy_of(region, tmp_path / "bands", bands, utility)
    model.run()
    assert model.vot_bands == 3
    mode_terms = model._context.coefficients.departure_mode.mode_terms
    factors = departure_mode.band_income_factors(model._context, mode_terms)
    assert (np.diff(factors) < 0).all()  # the higher the band, the less a unit of currency weighs


def test_zone_columns_by_car_sufficiency_in_the_logsums(model):
    coefficients = model.coefficients.departure_mode
    zones = len(model.landuse.zone_ids)
    model.landuse.columns["centre"] = (np.arange(zones) < zones // 2).astype(np.float64)

    def shopping_logsums(term):
        coefficients.zone_columns = {"walk_transit": {"centre": term}}
        logsums.reset(model)
        position = logsums.need(model, model.settings.purposes.index("shopping"))
        return model.logsums[:, position].copy()

    own, carless = ({"form": "linear", "value": value} for value in (0.6, 1.5))
    by = {"form": "by", "by": "car_sufficiency", "codes": [0], "term": own, "values": {0: carless}}
    values = shopping_logsums(by)  # by origin, logsum segment and destination
    none = np.arange(values.shape[1]) % 5 == 0  # the segments without a car
    np.testing.assert_allclose(values[:, none], shopping_logsums(carless)[:, none], rtol=0, atol=1e-6)  # float32
    np.testing.assert_array_equal(values[:, ~none], shopping_logsums(own)[:, ~none])
