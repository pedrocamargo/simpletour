import numpy as np
import pandas as pd
import pytest
import yaml
from region import FILES
from test_modes import MEDIUM_CITY, MOUNT_ISA, table_of

from simpletour._data.centroids import Stations, read_centroids
from simpletour._data.settings import load_settings

ZONES = np.array([1, 2, 3])
# Stations 7, 4 and 30 of the park-and-ride mode pnr, 9 and 30 of the kiss-and-ride mode knr, and a traffic generator 8
TABLE = pd.DataFrame(
    {
        "centroid_id": [7, 8, 9, 4, 30],
        "capacity": [100, None, None, 20, 5],
        "daily_cost": [5.0, None, None, 2.5, 0.0],
        "pnr": [1, None, 0, 1, 1],
        "knr": [0, None, 1, None, 1],
        "kind": ["lot", "generator", "drop-off", "lot", "lot"],
    }
)
# The stations of the medium city's three station-access modes to rail, and a traffic generator 8
CITY = pd.DataFrame(
    {
        "centroid_id": [7, 8, 9, 4, 30],
        "park_and_ride": [1, 0, 0, 1, None],
        "kiss_and_ride": [1, 0, 1, None, 0],
        "bike_and_ride": [0, 0, 1, 1, 1],
        "capacity": [100, None, None, 20, None],
        "daily_cost": [5.0, None, None, 2.5, None],
        "bike_spaces": [None, None, 10, 0, 40],
    }
)


def today():
    """The mode table of the tests' region, the seven modes of 0.3, whose pnr and knr have the stations of TABLE"""
    return load_settings(FILES / "settings.yml")._mode_table


def read(tmp_path, table, suffix=".csv", modes=None):
    path = tmp_path / f"centroids{suffix}"
    table.to_csv(path, index=False) if suffix == ".csv" else table.to_parquet(path)
    return read_centroids(path, ZONES, today() if modes is None else modes, "settings.yml")


def city(drop=()):
    """The mode table of the medium city, without the modes named"""
    cfg = yaml.safe_load(MEDIUM_CITY)
    for name in drop:
        del cfg["modes"][name]
    return table_of(cfg)


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
def test_stations_among_the_centroids(tmp_path, suffix):
    centroid_ids, stations = read(tmp_path, TABLE, suffix)
    np.testing.assert_array_equal(centroid_ids, [1, 2, 3, 7, 8, 9, 4, 30])
    np.testing.assert_array_equal(stations.centroid_id, [7, 9, 4, 30])
    np.testing.assert_array_equal(centroid_ids[stations.index], stations.centroid_id)
    np.testing.assert_array_equal(stations.serves["pnr"], [True, False, True, True])
    np.testing.assert_array_equal(stations.serves["knr"], [False, True, False, True])
    np.testing.assert_array_equal(stations.capacity, [100, 0, 20, 5])
    np.testing.assert_array_equal(stations.daily_cost, [5.0, 0.0, 2.5, 0.0])


def test_flags_are_optional_without_station_access(tmp_path):
    centroid_ids, stations = read(tmp_path, TABLE[["centroid_id"]], modes=table_of(yaml.safe_load(MOUNT_ISA)))
    np.testing.assert_array_equal(centroid_ids, [1, 2, 3, 7, 8, 9, 4, 30])
    assert len(stations.centroid_id) == 0 and not stations.serves


@pytest.mark.parametrize(
    ("table", "message"),
    [
        (TABLE.drop(columns="capacity"), "'capacity' needs a number wherever pnr is 1"),
        (TABLE.assign(daily_cost=None), "'daily_cost' needs a number wherever pnr is 1"),
        (TABLE.assign(centroid_id=[7, 8, 9, 4, 2]), "unlike any zone id: 2"),
        (TABLE.assign(centroid_id=[7, 8, 9, 4, 8]), "unlike any zone id: 8"),
        (TABLE.assign(knr=[2, 0, 0, 0, 0]), "column 'knr' must be 0 or 1"),
    ],
)
def test_bad_tables(tmp_path, table, message):
    with pytest.raises(ValueError, match=message):
        read(tmp_path, table)


def test_stations_of_every_station_access_mode(tmp_path):
    centroid_ids, stations = read(tmp_path, CITY, modes=city())
    np.testing.assert_array_equal(stations.centroid_id, [7, 9, 4, 30])  # not the generator
    np.testing.assert_array_equal(centroid_ids[stations.index], stations.centroid_id)
    served = {name: values.tolist() for name, values in stations.serves.items()}
    assert served == {
        "park_and_ride": [True, False, True, False],
        "kiss_and_ride": [True, True, False, False],
        "bike_and_ride": [False, True, True, True],
    }
    # The lots of the two parked modes, in table order; bike-and-ride has no daily cost
    np.testing.assert_array_equal(stations.capacity, [[100, 0, 20, 0], [0, 10, 0, 40]])
    np.testing.assert_array_equal(stations.daily_cost, [[5.0, 0, 2.5, 0], [0, 0, 0, 0]])
    np.testing.assert_array_equal(stations.shadow_price, np.zeros((2, 4)))

    # One parked mode: its lots alone; bike-and-ride without a capacity column has no limit
    cfg = yaml.safe_load(MEDIUM_CITY)
    del cfg["modes"]["park_and_ride"], cfg["modes"]["bike_and_ride"]["capacity"]
    stations = read(tmp_path, CITY, modes=table_of(cfg))[1]
    np.testing.assert_array_equal(stations.capacity, [0, np.inf, np.inf, np.inf])
    np.testing.assert_array_equal(stations.daily_cost, np.zeros(4))
    stations = read(tmp_path, CITY, modes=city(drop=["bike_and_ride", "park_and_ride"]))[1]
    np.testing.assert_array_equal(stations.centroid_id, [7, 9])
    assert stations.capacity.shape == (2,) and not stations.capacity.any()


@pytest.mark.parametrize(
    ("table", "message"),
    [
        (CITY.assign(kiss_and_ride=0), "no centroid with kiss_and_ride = 1, a station of kiss_and_ride"),
        (CITY.drop(columns="bike_and_ride"), "no centroid with bike_and_ride = 1, a station of bike_and_ride"),
        (CITY.assign(capacity=[100, None, None, None, None]), "'capacity' needs a number wherever park_and_ride is 1"),
        (CITY.drop(columns="bike_spaces"), "'bike_spaces' needs a number wherever bike_and_ride is 1"),
        (CITY.assign(park_and_ride=[1, 0, 0, 2, 0]), "column 'park_and_ride' must be 0 or 1"),
    ],
)
def test_every_station_access_mode_needs_its_stations(tmp_path, table, message):
    with pytest.raises(ValueError, match=message):
        read(tmp_path, table, modes=city())


def test_a_model_with_station_access_needs_centroids():
    message = "my_model.yml: modes.park_and_ride: needs inputs.centroids, a table with its stations"
    with pytest.raises(ValueError, match=message):
        read_centroids(None, ZONES, city(), "my_model.yml")
    centroid_ids, stations = read_centroids(None, ZONES, table_of(yaml.safe_load(MOUNT_ISA)), "my_model.yml")
    np.testing.assert_array_equal(centroid_ids, ZONES)
    assert len(stations.centroid_id) == 0


def test_candidates():
    stations = Stations.empty()
    stations.serves = {"pnr": np.array([True, True, False, True]), "knr": np.array([False, True, True, False])}
    inf = np.inf
    car_time = np.array([[5, 3, 1, 3], [inf, inf, 2, 9], [inf, inf, inf, inf]], np.float32)

    # More candidates (5) than the three park-and-ride stations; a tie between stations 1 and 3
    stations.set_mode_candidates(today(), car_time)
    assert stations.candidates["pnr"].tolist() == [[1, 3, 0, -1, -1], [3, -1, -1, -1, -1], [-1] * 5]
    assert stations.candidates["knr"].tolist() == [[2, 1, -1], [2, -1, -1], [-1] * 3]
    assert stations.candidates["pnr"].dtype == np.int32


def test_candidates_of_every_station_access_mode(tmp_path):
    stations = read(tmp_path, CITY, modes=city())[1]
    inf = np.inf
    car_time = np.array([[5, 3, 1, 3], [inf, inf, 2, 9], [inf, inf, inf, inf]], np.float32)
    bike_km = np.array([[1, 25, 2, 3], [9, 30, 31, inf], [4, 4, 1, 0.5]], np.float32)
    with pytest.raises(ValueError, match="bike_and_ride: bike-and-ride needs the bike distances"):
        stations.set_mode_candidates(city(), car_time)
    stations.set_mode_candidates(city(), car_time, bike_km)
    # Park-and-ride (5 candidates) and kiss-and-ride (3) by car time; bike-and-ride (3) by bike distance within 20 km
    found = {name: values.tolist() for name, values in stations.candidates.items()}
    assert found == {
        "park_and_ride": [[2, 0, -1, -1, -1], [2, -1, -1, -1, -1], [-1] * 5],
        "kiss_and_ride": [[1, 0, -1], [-1, -1, -1], [-1, -1, -1]],
        "bike_and_ride": [[2, 3, -1], [-1, -1, -1], [3, 2, 1]],
    }
