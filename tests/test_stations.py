import numpy as np
import pandas as pd
import pytest

from simpletour.data.stations import Stations

TABLE = pd.DataFrame(
    {
        "station_id": [7, 3, 9, 4],
        "capacity": [100, 50, 0, 20],
        "daily_cost": [5.0, 0.0, 0.0, 2.5],
        "pnr": [1, 1, 0, 1],
        "knr": [0, 1, 1, 0],
    }
)


def test_read(tmp_path):
    TABLE.to_csv(tmp_path / "stations.csv", index=False)
    TABLE.assign(node_id=[90, 91, 92, 93]).to_parquet(tmp_path / "stations.parquet")

    stations = Stations.read(tmp_path / "stations.csv")
    np.testing.assert_array_equal(stations.station_id, [7, 3, 9, 4])
    np.testing.assert_array_equal(stations.node_id, [7, 3, 9, 4])
    np.testing.assert_array_equal(stations.pnr, [True, True, False, True])
    np.testing.assert_array_equal(stations.shadow_price, 0.0)
    np.testing.assert_array_equal(Stations.read(tmp_path / "stations.parquet").node_id, [90, 91, 92, 93])


def test_read_rejects(tmp_path):
    TABLE.drop(columns="capacity").to_csv(tmp_path / "stations.csv", index=False)
    with pytest.raises(ValueError, match="missing columns capacity"):
        Stations.read(tmp_path / "stations.csv")


def test_candidates(tmp_path):
    TABLE.to_csv(tmp_path / "stations.csv", index=False)
    stations = Stations.read(tmp_path / "stations.csv")
    inf = np.inf
    car_time = np.array([[5, 3, 1, 3], [inf, inf, 2, 9], [inf, inf, inf, inf]], np.float32)

    # More candidates than the three park-and-ride stations; a tie between stations 1 and 3
    stations.set_candidates(car_time, k_pnr=5, k_knr=1)
    np.testing.assert_array_equal(stations.pnr_candidates, [[1, 3, 0, -1, -1], [3, -1, -1, -1, -1], [-1] * 5])
    np.testing.assert_array_equal(stations.knr_candidates, [[2], [2], [-1]])
    assert stations.pnr_candidates.dtype == np.int32

    empty = Stations.empty(3)
    assert len(empty.station_id) == 0
    assert empty.pnr_candidates.shape == empty.knr_candidates.shape == (3, 0)
