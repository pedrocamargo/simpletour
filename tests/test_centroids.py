import numpy as np
import pandas as pd
import pytest

from simpletour._data.centroids import Stations, read_centroids

ZONES = np.array([1, 2, 3])
# Park-and-ride stations 7 and 3, kiss-and-ride stations 3 and 9, park-and-ride station 4, and a traffic generator 8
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


def read(tmp_path, table, suffix=".csv"):
    path = tmp_path / f"centroids{suffix}"
    table.to_csv(path, index=False) if suffix == ".csv" else table.to_parquet(path)
    return read_centroids(path, ZONES)


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
def test_stations_among_the_centroids(tmp_path, suffix):
    centroid_ids, stations = read(tmp_path, TABLE, suffix)
    np.testing.assert_array_equal(centroid_ids, [1, 2, 3, 7, 8, 9, 4, 30])
    np.testing.assert_array_equal(stations.centroid_id, [7, 9, 4, 30])
    np.testing.assert_array_equal(centroid_ids[stations.index], stations.centroid_id)
    np.testing.assert_array_equal(stations.pnr, [True, False, True, True])
    np.testing.assert_array_equal(stations.knr, [False, True, False, True])
    np.testing.assert_array_equal(stations.capacity, [100, 0, 20, 5])
    np.testing.assert_array_equal(stations.daily_cost, [5.0, 0.0, 2.5, 0.0])


def test_flags_are_optional(tmp_path):
    centroid_ids, stations = read(tmp_path, TABLE[["centroid_id"]])
    np.testing.assert_array_equal(centroid_ids, [1, 2, 3, 7, 8, 9, 4, 30])
    assert len(stations.centroid_id) == 0 and stations.pnr_candidates is None
    empty = read_centroids(None, ZONES)[1].pnr_candidates
    assert empty is not None and empty.shape == (3, 0)


@pytest.mark.parametrize(
    ("table", "message"),
    [
        (TABLE.drop(columns="capacity"), "'capacity' needs a number wherever pnr is 1"),
        (TABLE.assign(daily_cost=None), "'daily_cost' needs a number wherever pnr is 1"),
        (TABLE.assign(centroid_id=[7, 8, 9, 4, 2]), "unlike any zone id: 2"),
        (TABLE.assign(centroid_id=[7, 8, 9, 4, 8]), "unlike any zone id: 8"),
        (TABLE.assign(knr=[2, 0, 0, 0, 0]), "pnr and knr must be 0 or 1"),
    ],
)
def test_bad_tables(tmp_path, table, message):
    with pytest.raises(ValueError, match=message):
        read(tmp_path, table)


def test_candidates():
    stations = Stations.empty(3)
    stations.pnr, stations.knr = np.array([True, True, False, True]), np.array([False, True, True, False])
    inf = np.inf
    car_time = np.array([[5, 3, 1, 3], [inf, inf, 2, 9], [inf, inf, inf, inf]], np.float32)

    # More candidates than the three park-and-ride stations; a tie between stations 1 and 3
    stations.set_candidates(car_time, k_pnr=5, k_knr=1)
    np.testing.assert_array_equal(stations.pnr_candidates, [[1, 3, 0, -1, -1], [3, -1, -1, -1, -1], [-1] * 5])
    np.testing.assert_array_equal(stations.knr_candidates, [[2], [2], [-1]])
    assert stations.pnr_candidates is not None and stations.pnr_candidates.dtype == np.int32
