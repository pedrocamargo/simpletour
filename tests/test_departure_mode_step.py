import dataclasses

import numpy as np
import pytest
from region import SyntheticSupply
from test_model import bike_and_ride_model

from simpletour import _terms as terms
from simpletour._data.containers import Tours
from simpletour._data.modes import load_modes
from simpletour._engine import _rng
from simpletour._steps import departure_mode, long_term, tours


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

    def record(*args):
        result = simulate(*args)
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
    np.testing.assert_array_equal(tours.out_period, settings.hour_period[tours.out_hour])
    np.testing.assert_array_equal(tours.ret_period, settings.hour_period[tours.ret_hour])

    no_car = model.segment[tours.household_index] == 0
    too_young = population.age[tours.person_index] < settings.driving_age
    drives = np.isin(tours.mode, (terms.CAR_DRIVER, terms.PNR))
    assert no_car.any() and (too_young & ~no_car).any() and drives.any()
    assert not drives[no_car | too_young].any()

    pnr, knr = tours.mode == terms.PNR, tours.mode == terms.KNR
    assert pnr.any() and knr.any()
    np.testing.assert_array_equal(tours.ret_station[pnr], tours.out_station[pnr])  # the lot, both ways
    for station in (tours.out_station, tours.ret_station):
        assert (station[~(pnr | knr)] == -1).all()
        for used, candidates in ((pnr, model.stations.pnr_candidates), (knr, model.stations.knr_candidates)):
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
    assert model.expected_departure["mode"].shape == (n_purposes, len(terms.MODES))
    assert model.expected_departure["out_hour"].shape == (n_purposes, terms.HOURS)
    assert model.expected_departure["ret_hour"].shape == (n_purposes, terms.HOURS)
    for sums in model.expected_departure.values():
        np.testing.assert_allclose(sums.sum(axis=1), per_purpose)


def test_closed_and_unused_lots(model, expected_use):
    stations = model.stations
    unused = np.flatnonzero(~stations.pnr)[0]  # no zone's candidate lot
    stations.capacity[unused], stations.shadow_price[unused] = 1, -2.0
    tours = model.tours.take(slice(None))
    departure_mode.run(model)
    assert expected_use[-1][unused] == 0 and stations.shadow_price[unused] == 0  # a price that nobody pays goes

    closed = np.argmax(expected_use[-1])
    stations.capacity[closed] = 0
    model.tours = tours
    departure_mode.run(model)
    parked = model.tours.mode == terms.PNR
    assert expected_use[-1][closed] == 0 and not (model.tours.out_station[parked] == closed).any()


def test_lot_prices_bring_use_to_capacity(model, expected_use):
    model.coefficients.departure_mode.asc[:, :, terms.PNR] += 3  # enough park-and-ride tours to fill the lots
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
    coefficients.person_columns = {"car_passenger": {"sex": 100.0}}
    departure_mode.run(model)
    boosted = model.population.person_columns["sex"][model.tours.person_index] == 1
    passenger = model.tours.mode == terms.CAR_PASSENGER
    assert passenger[boosted].all() and not passenger[~boosted].all()

    coefficients.person_columns = {"car_passenger": {"hh_size": 100.0}}
    departure_mode.run(model)
    assert (model.tours.mode == terms.CAR_PASSENGER).all()


def test_tours_without_a_mode_are_dropped(model):
    driver = {"car_driver": {"kind": "car_driver", "nest": "car"}}  # a model of that one mode
    table = load_modes(driver, {"car": {}}, "settings.yml", ("transit",), model.settings.los_params)
    model.settings = dataclasses.replace(model.settings, declared_modes=table)
    n = len(model.tours)
    departure_mode.run(model)
    assert 0 < len(model.tours) < n and (model.tours.mode == terms.CAR_DRIVER).all()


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
    table, stations = ctx.settings.mode_table, ctx.stations
    bike = table.column[table.names.index("bike_and_ride")]
    runs, simulate = [], departure_mode._departure_mode.simulate_tours

    def record(*args):
        result = simulate(*args)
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
    table = model.settings.mode_table
    bike_and_ride = table.names.index("bike_and_ride")
    walk, bike = SyntheticSupply(tmp_path / "bike").active_distances()
    zones = len(model.zone_ids)
    unreachable, too_far = model._context.stations.index[:2]  # stations 0 and 1
    bike[:zones, unreachable] = np.inf
    bike[:zones, too_far] = table.max_km[bike_and_ride] + 0.5
    model.skims.set_active(walk_distance=walk, bike_distance=bike)
    ctx = bike_and_ride_tours(model)
    candidates = ctx.stations.candidates
    assert not np.isin(candidates["bike_and_ride"], [0, 1]).any() and (candidates["bike_and_ride"] >= 0).any()
    assert np.isin(candidates["pnr"], [0, 1]).any()
    departure_mode.run(ctx)
    ridden = ctx.tours.mode == table.column[bike_and_ride]
    assert ridden.any() and not np.isin(ctx.tours.out_station[ridden], [0, 1]).any()
