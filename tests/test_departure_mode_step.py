import dataclasses

import numpy as np
import pytest

from simpletour import _terms as terms
from simpletour._data.containers import Tours
from simpletour._engine import _rng
from simpletour._steps import cars, departure_mode, destination, frequency, location, logsums


@pytest.fixture
def model(ctx):
    """The context with the tours and destinations of the steps before this one"""
    for step in (logsums, location, cars, frequency, destination):
        step.run(ctx)
    return ctx


@pytest.fixture
def expected_use(monkeypatch):
    """The expected lot use of every run of the step"""
    runs, simulate = [], departure_mode._departure_mode.simulate_tours

    def record(*args):
        result = simulate(*args)
        runs.append(result["expected_lot_use"])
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
    for station, used, candidates in (
        (tours.pnr_lot, pnr, model.stations.pnr_candidates),
        (tours.knr_out_station, knr, model.stations.knr_candidates),
        (tours.knr_ret_station, knr, model.stations.knr_candidates),
    ):
        assert (station[~used] == -1).all() and (station[used] >= 0).all()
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


def test_lot_capacity(model, expected_use):
    stations = model.stations
    unused = np.flatnonzero(~stations.pnr)[0]  # no zone's candidate lot
    stations.capacity[:] = 1
    stations.shadow_price[unused] = -2.0
    departure_mode.run(model)

    use, count = expected_use[-1], (model.tours.mode == terms.PNR).sum()
    assert (use > 1).any() and use[unused] == 0
    lot_scale = model.coefficients.departure_mode.lot_scale.min()
    np.testing.assert_allclose(stations.shadow_price[use > 1], -lot_scale * np.log(use[use > 1]))
    assert stations.shadow_price[unused] == 0

    departure_mode.run(model)  # the next choices pay the price
    assert (model.tours.mode == terms.PNR).sum() < count

    closed = np.argmax(expected_use[-1])
    stations.capacity[closed] = 0
    departure_mode.run(model)
    assert expected_use[-1][closed] == 0 and not (model.tours.pnr_lot == closed).any()


def test_lot_prices_bring_use_to_capacity(model, expected_use):
    model.coefficients.departure_mode.asc[:, :, terms.PNR] += 3  # enough park-and-ride tours to fill the lots
    stations = model.stations
    stations.capacity[:] = np.inf  # no limit
    departure_mode.run(model)
    stations.capacity[:] = np.ceil(expected_use[-1] / 2)
    full = stations.capacity > 0

    for _ in range(12):
        departure_mode.run(model)
    ratios = np.array([use[full] / stations.capacity[full] for use in expected_use[1:]])
    assert ratios[0].min() > 1.5
    np.testing.assert_allclose(ratios[-3:], 1, atol=0.01)


def test_person_and_household_columns(model):
    coefficients = model.coefficients.departure_mode
    coefficients.person_columns = {"car_passenger": {"sex": 100.0}}
    departure_mode.run(model)
    boosted = model.population.sex[model.tours.person_index] == 1
    passenger = model.tours.mode == terms.CAR_PASSENGER
    assert passenger[boosted].all() and not passenger[~boosted].all()

    coefficients.person_columns = {"car_passenger": {"hh_size": 100.0}}
    departure_mode.run(model)
    assert (model.tours.mode == terms.CAR_PASSENGER).all()


def test_tours_without_a_mode_are_dropped(model):
    only_driver = np.array([mode == "car_driver" for mode in terms.MODES], np.uint8)
    model.settings = dataclasses.replace(model.settings, modes_enabled=only_driver)
    n = len(model.tours)
    departure_mode.run(model)
    assert 0 < len(model.tours) < n and (model.tours.mode == terms.CAR_DRIVER).all()
