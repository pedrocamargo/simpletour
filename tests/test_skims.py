import os
import subprocess
import sys

import numpy as np
import pytest

from simpletour.data.skims import SkimStore

Z, S = 5, 2
N = Z + S


def constant(value: float, n_fields: int = 3) -> np.ndarray:
    return np.full((n_fields, N, N), value)


def random_skims(rng: np.random.Generator, n_fields: int = 3, n: int = N) -> np.ndarray:
    new = rng.uniform(1.0, 50.0, (n_fields, n, n))
    new[:, rng.random((n, n)) < 0.2] = np.inf
    return new


def test_road_msa():
    store = SkimStore(Z, S, 1, np.array([0]))
    first = constant(10.0)
    first[:, 0, 1] = np.inf
    store.update_road(0, first, 1)
    assert np.all(store.road[0, :, 0, 1] == np.inf) and np.all(store.road[0, :, 0, 2] == 10)

    second = constant(20.0)
    second[:, 1, 2] = np.nan
    store.update_road(0, second, 2)
    assert np.all(store.road[0, :, 0, 1] == 20)  # only the new value is finite
    assert np.all(store.road[0, :, 1, 2] == np.inf)  # the new value is not
    assert np.all(store.road[0, :, 2, 3] == 15)
    assert np.all(store.road[0, :, 0, 0] == 7.5)  # intrazonal values 5 and 10
    assert np.all(store.road_zs[0] == 15) and np.all(store.road_sz[0] == 15)

    store.update_road(0, first, 1)
    assert np.all(store.road[0, :, 0, 1] == np.inf) and np.all(store.road[0, :, 1, 2] == 10)


@pytest.mark.parametrize("ratio", [0.5, 0.25])
def test_intrazonal_is_a_ratio_of_the_nearest_zone_of_the_row(ratio):
    new = np.random.default_rng(1).uniform(10.0, 50.0, (3, N, N))
    new[:, :Z, Z:] = 0.1  # stations don't count
    new[:, np.arange(N), np.arange(N)] = 0.0
    new[0, 2] = np.inf  # a zone with no way out stays unavailable
    store = SkimStore(Z, S, 1, np.array([0]), ratio)
    store.update_road(0, new, 1)
    store.set_active(new[:2, :Z, :Z])

    zones = new[:, :Z, :Z].copy()
    zones[:, np.eye(Z, dtype=bool)] = np.inf
    expected = (ratio * zones.min(axis=2)).astype(np.float32)
    np.testing.assert_array_equal(np.diagonal(store.road[0], axis1=1, axis2=2), expected)
    np.testing.assert_array_equal(np.diagonal(store.active, axis1=1, axis2=2), expected[:2])


def test_station_blocks_come_from_the_centroid_space():
    rng = np.random.default_rng(2)
    road, transit = rng.uniform(1.0, 50.0, (3, N, N)), rng.uniform(1.0, 50.0, (4, N, N))
    store = SkimStore(Z, S, 2, np.array([1, 0]))
    store.update_road(1, road, 1)
    store.update_transit(0, transit, 1)

    off = ~np.eye(Z, dtype=bool)
    for new, zz, zs, sz in (
        (road, store.road[1], store.road_zs[1], store.road_sz[1]),
        (transit, store.transit[0], store.transit_zs[0], store.transit_sz[0]),
    ):
        new = new.astype(np.float32)
        np.testing.assert_array_equal(zz[:, off], new[:, :Z, :Z][:, off])
        np.testing.assert_array_equal(zs, new[:, :Z, Z:])
        np.testing.assert_array_equal(sz, new[:, Z:, :Z])
    assert np.all(store.road[0] == np.inf) and not store.transit[1].any()


def test_region_without_stations():
    store = SkimStore(Z, 0, 1, np.array([0]))
    store.update_road(0, np.full((3, Z, Z), 4.0), 1, np.ones((Z, Z)))
    store.update_transit(0, np.full((4, Z, Z), 1.0), 1)
    assert store.road_zs.shape == (1, 3, Z, 0) and store.transit_sz.shape == (1, 4, 0, Z)
    assert store.road[0, 0, 0, 1] == 4 and store.transit[0, 0, 0, 1] == 1


def test_transit_availability_and_msa():
    first = constant(10.0, 4)
    first[3] = 1.0
    first[3, 0, 1] = 0.0
    first[1, 0, 2] = np.inf
    first[2, 0, 3] = np.nan
    store = SkimStore(Z, S, 1, np.array([0]))
    store.update_transit(0, first, 1)
    assert not store.transit[0][:, 0, :4].any()  # intrazonal, no boardings, not finite
    np.testing.assert_array_equal(store.transit[0][:, 0, 4], [10, 10, 10, 1])

    second = constant(20.0, 4)
    second[3] = 2.0
    second[3, 1, 2] = 0.0
    store.update_transit(0, second, 2)
    np.testing.assert_array_equal(store.transit[0][:, 0, 1], [20, 20, 20, 2])  # only the new pair is available
    np.testing.assert_array_equal(store.transit[0][:, 1, 2], 0)  # the new pair is not
    np.testing.assert_array_equal(store.transit[0][:, 2, 3], [15, 15, 15, 1.5])
    np.testing.assert_array_equal(store.transit_zs[0][:, 2, 0], [15, 15, 15, 1.5])
    assert not np.diagonal(store.transit[0], axis1=1, axis2=2).any()


def test_change_is_the_demand_weighted_relative_change_of_car_time():
    rng = np.random.default_rng(3)
    old, new = random_skims(rng), random_skims(rng)
    demand = rng.uniform(0.0, 5.0, (N, N))

    def car_time(skims):
        time = skims[0].copy()
        zones = time[:Z, :Z]
        np.fill_diagonal(zones, np.inf)
        np.fill_diagonal(zones, 0.5 * zones.min(axis=1))
        time[Z:, Z:] = np.inf  # station x station is dropped
        return time.astype(np.float32).astype(np.float64)

    a, b = car_time(old), car_time(new)
    finite = np.isfinite(a) & np.isfinite(b)
    expected = (demand[finite] * np.abs(b[finite] - a[finite])).sum() / (demand[finite] * a[finite]).sum()

    store = SkimStore(Z, S, 1, np.array([0]))
    assert store.update_road(0, old, 1, demand) == 0.0  # nothing was finite before
    np.testing.assert_allclose(store.update_road(0, new, 4, demand), expected, rtol=1e-12)


def _run_updates(path: str) -> None:
    rng = np.random.default_rng(4)
    z, s = 300, 20
    n = z + s
    store = SkimStore(z, s, 1, np.array([0]))
    store.update_road(0, random_skims(rng, n=n), 1)
    change = store.update_road(0, random_skims(rng, n=n), 3, rng.uniform(0.0, 5.0, (n, n)))
    store.update_transit(0, random_skims(rng, 4, n), 1)
    store.set_active(random_skims(rng, 2, z))
    np.savez(path, change=change, **vars(store))


def test_results_do_not_depend_on_the_thread_count(tmp_path):
    results = []
    for threads in (1, os.cpu_count()):
        path = tmp_path / f"{threads}.npz"
        env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
        subprocess.run([sys.executable, __file__, str(path)], env=env, check=True)
        results.append(np.load(path))
    one, many = results
    for name in one.files:
        np.testing.assert_array_equal(one[name], many[name])


if __name__ == "__main__":
    _run_updates(sys.argv[1])
