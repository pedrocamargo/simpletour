"""Parking priced by the hour and free parking at work, end to end on the tests' region."""

import shutil

import numpy as np
import pandas as pd
import pytest
import yaml
from region import SyntheticSupply, price_parking, set_skims
from test_settings import edit

from simpletour import DemandModel
from simpletour import _keys as keys

KEYS = ("parking_rate_column", "parking_cap_column", "free_parking_column")
CAR = keys.KINDS["car_driver"]  # the code of the car driver in the tours


def model_of(folder):
    model = DemandModel(folder / "settings.yml")
    set_skims(model, SyntheticSupply(folder))
    return model


def variant(folder, path, without):
    """A copy of the folder's model without the `without` keys of its skims"""
    shutil.copytree(folder, path)
    settings = yaml.safe_load((path / "settings.yml").read_text(encoding="utf-8"))
    for key in without:
        del settings["skims"][key]
    (path / "settings.yml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def priced(region, tmp_path_factory):
    folder = shutil.copytree(region.parent, tmp_path_factory.mktemp("parking") / "priced")
    price_parking(folder)
    return folder


@pytest.fixture(scope="module")
def runs(priced, tmp_path_factory):
    """Runs of the priced region, of its files without the three keys, and priced without a cap"""
    base = tmp_path_factory.mktemp("parking_runs")
    models = {
        "priced": model_of(priced),
        "unpriced": model_of(variant(priced, base / "unpriced", KEYS)),
        "uncapped": model_of(variant(priced, base / "uncapped", ["parking_cap_column"])),
    }
    for model in models.values():
        model.run()
    return models


def car_tours(model, zones):
    """The share of car drivers among the tours to `zones`, and the mean hours away of their car driver tours"""
    tours = model.tours
    tours = tours[tours.destination_id.isin(zones)]
    driven = tours[tours["mode"] == CAR]
    return len(driven) / len(tours), ((driven.ret_clock_hour - driven.out_clock_hour) % 24).mean()


def test_zero_rate_and_share_are_no_parking(region, tmp_path):
    folder = shutil.copytree(region.parent, tmp_path / "zero")
    path = folder / "landuse.parquet"
    pd.read_parquet(path).assign(parking_rate=0.0, free_parking=0.0).to_parquet(path, index=False)
    edit(folder / "settings.yml", ["skims", "parking_rate_column"], "parking_rate")
    edit(folder / "settings.yml", ["skims", "free_parking_column"], "free_parking")
    with_keys, without = (model_of(f) for f in (folder, region.parent))
    for model in (with_keys, without):
        model.run()
    assert not with_keys.persons.free_parking.any()
    pd.testing.assert_frame_equal(with_keys.persons.drop(columns="free_parking"), without.persons, check_exact=True)
    for name in ("households", "tours", "trips"):
        pd.testing.assert_frame_equal(getattr(with_keys, name), getattr(without, name), check_exact=True)
    for purpose in ("work", "shopping"):
        np.testing.assert_array_equal(with_keys.destination_logsums(purpose), without.destination_logsums(purpose))


def test_pricing_moves_tours_locations_and_cars(priced, runs):
    land = pd.read_parquet(priced / "landuse.parquet")
    zones = land.zone_id[land.parking_rate > 0]
    unpriced, with_prices = runs["unpriced"], runs["priced"]

    assert car_tours(with_prices, zones)[0] < car_tours(unpriced, zones)[0]
    assert car_tours(runs["uncapped"], zones)[1] < car_tours(unpriced, zones)[1]

    # Shadow pricing holds the workers of a zone at its jobs: the price rises, and who works there changes
    prices = [model._context.shadow_prices["work"].mean(axis=0) for model in (with_prices, unpriced)]
    rate = land.parking_rate.to_numpy()
    assert np.average(prices[0] - prices[1], weights=rate) > (prices[0] - prices[1])[rate == 0].mean()

    car_per_adult, cars, at_home = [], [], []
    for model in (with_prices, unpriced):
        population = model._context.population
        households = model.households.set_index("household_id").cars
        persons = model.persons
        there = persons.work_zone_id.isin(zones).to_numpy()
        owned = households.to_numpy()[population.household_index]
        car_per_adult.append(np.mean(owned[there] >= population.adults[population.household_index[there]]))
        cars.append(households.to_numpy()[np.unique(population.household_index[there])].mean())
        at_home.append(persons.works_from_home[population.worker > 0].mean())
    assert car_per_adult[0] < car_per_adult[1]
    assert cars[0] <= cars[1]
    assert at_home[0] >= at_home[1]


def test_free_parking(priced, runs, tmp_path):
    # A share of 1: the work logsums are those without the keys, and the other purposes' are not
    folder = shutil.copytree(priced, tmp_path / "free")
    path = folder / "landuse.parquet"
    pd.read_parquet(path).assign(free_parking=1.0).to_parquet(path, index=False)
    free, unpriced = model_of(folder), model_of(variant(priced, tmp_path / "unpriced", KEYS))
    np.testing.assert_allclose(free.destination_logsums("work"), unpriced.destination_logsums("work"), atol=1e-5)
    other = free.destination_logsums("shopping") - unpriced.destination_logsums("shopping")
    assert np.nanmin(other) < -1e-3

    # A share between: those who park free drive to work more
    model = runs["priced"]
    land = pd.read_parquet(priced / "landuse.parquet")
    persons = model.persons[["person_id", "free_parking"]]
    tours = model.tours.merge(persons, on="person_id")
    tours = tours[
        (tours.purpose == model.settings.purposes.index("work"))
        & tours.destination_id.isin(land.zone_id[land.parking_rate > 0])
    ]
    driven = tours.groupby("free_parking")["mode"].agg(lambda mode: (mode == CAR).mean())
    assert driven[True] > driven[False]
