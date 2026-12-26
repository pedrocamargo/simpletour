import numpy as np
import pytest
from aequilibrae.matrix import AequilibraeMatrix

from simpletour import DemandModel
from simpletour._data.skims import SkimStore
from simpletour._engine import _rng
from simpletour._terms import ACTIVE_FIELDS, ROAD_FIELDS, TRANSIT_FIELDS

Z, S = 5, 2
N = Z + S
ARRAYS = ("_road", "_road_zs", "_road_sz", "_transit", "_transit_zs", "_transit_sz", "_active")


def skim_store(
    z: int = Z, s: int = S, periods: int = 1, transit_period_of=(0,), ratio: float = 0.5, **options
) -> SkimStore:
    names = [f"p{i}" for i in range(periods)]
    transit = [f"t{i}" for i in range(max(transit_period_of) + 1)]
    ids = 100 + np.arange(z + s)  # centroid ids, which are not positions
    return SkimStore(ids, z, np.arange(z, z + s), names, transit, transit_period_of, ratio, **options)


def matrix(cores, values, ids) -> AequilibraeMatrix:
    result = AequilibraeMatrix(index=ids)
    result.update(dict(zip(cores, values, strict=True)))
    return result


def set_road(store: SkimStore, new: np.ndarray, period: int = 0, k: int = 1, demand=None) -> float:
    ids = store.centroid_ids
    trips = None if demand is None else matrix(["car"], [demand], ids)
    return store.set_road(f"p{period}", matrix(ROAD_FIELDS, new, ids), weight=1 / k, demand=trips)


def set_transit(store: SkimStore, new: np.ndarray, tperiod: int = 0, k: int = 1, group=None) -> None:
    store.set_transit(f"t{tperiod}", matrix(TRANSIT_FIELDS, new, store.centroid_ids), weight=1 / k, group=group)


def set_active(store: SkimStore, new: np.ndarray) -> None:
    store.set_active(matrix(ACTIVE_FIELDS, new, store.centroid_ids))


def constant(value: float, n_fields: int = 3) -> np.ndarray:
    return np.full((n_fields, N, N), value)


def random_skims(rng: np.random.Generator, n_fields: int = 3, n: int = N) -> np.ndarray:
    new = rng.uniform(1.0, 50.0, (n_fields, n, n))
    new[:, rng.random((n, n)) < 0.2] = np.inf
    return new


def test_road_msa():
    store = skim_store()
    first = constant(10.0)
    first[:, 0, 1] = np.inf
    set_road(store, first)
    assert np.all(store._road[0, :, 0, 1] == np.inf) and np.all(store._road[0, :, 0, 2] == 10)

    second = constant(20.0)
    second[:, 1, 2] = np.nan
    set_road(store, second, k=2)
    assert np.all(store._road[0, :, 0, 1] == 20)  # only the new value is finite
    assert np.all(store._road[0, :, 1, 2] == np.inf)  # the new value is not
    assert np.all(store._road[0, :, 2, 3] == 15)
    assert np.all(store._road[0, :, 0, 0] == 7.5)  # intrazonal values 5 and 10
    assert np.all(store._road_zs[0] == 15) and np.all(store._road_sz[0] == 15)

    set_road(store, first)
    assert np.all(store._road[0, :, 0, 1] == np.inf) and np.all(store._road[0, :, 1, 2] == 10)


def test_no_toll_by_default():
    store = skim_store()
    store.set_road("p0", matrix(["time", "distance"], np.full((2, N, N), [[[10.0]], [[4.0]]]), store.centroid_ids))
    assert np.all(store._road[0, 2] == 0) and np.all(store._road_zs[0, 2] == 0)


@pytest.mark.parametrize("ratio", [0.5, 0.25])
def test_intrazonal_is_a_ratio_of_the_nearest_zone_of_the_row(ratio):
    new = np.random.default_rng(1).uniform(10.0, 50.0, (3, N, N))
    new[:, :Z, Z:] = 0.1  # stations don't count
    new[:, np.arange(N), np.arange(N)] = 0.0
    new[0, 2] = np.inf  # a zone with no way out stays unavailable
    store = skim_store(ratio=ratio)
    set_road(store, new)
    set_active(store, new[:2])

    zones = new[:, :Z, :Z].copy()
    zones[:, np.eye(Z, dtype=bool)] = np.inf
    expected = (ratio * zones.min(axis=2)).astype(np.float32)
    np.testing.assert_array_equal(np.diagonal(store._road[0], axis1=1, axis2=2), expected)
    np.testing.assert_array_equal(np.diagonal(store._active, axis1=1, axis2=2), expected[:2])


def test_station_blocks_come_from_the_centroids():
    rng = np.random.default_rng(2)
    road, transit = rng.uniform(1.0, 50.0, (3, N + 1, N + 1)), rng.uniform(1.0, 50.0, (4, N + 1, N + 1))
    stations = np.array([Z, Z + 2])  # a centroid between them is no station
    store = SkimStore(np.arange(N + 1), Z, stations, ["p0", "p1"], ["t0", "t1"], [1, 0])
    set_road(store, road, period=1)
    set_transit(store, transit)

    off = ~np.eye(Z, dtype=bool)
    for new, zz, zs, sz in (
        (road, store._road[1], store._road_zs[1], store._road_sz[1]),
        (transit, store._transit[0], store._transit_zs[0], store._transit_sz[0]),
    ):
        new = new.astype(np.float32)
        np.testing.assert_array_equal(zz[:, off], new[:, :Z, :Z][:, off])
        np.testing.assert_array_equal(zs, new[:, :Z][:, :, stations])
        np.testing.assert_array_equal(sz, new[:, stations][:, :, :Z])
    assert np.all(store._road[0] == np.inf) and not store._transit[1].any()


def test_region_without_stations():
    store = skim_store(s=0)
    set_road(store, np.full((3, Z, Z), 4.0), demand=np.ones((Z, Z)))
    set_transit(store, np.full((4, Z, Z), 1.0))
    assert store._road_zs.shape == (1, 3, Z, 0) and store._transit_sz.shape == (1, 4, 0, Z)
    assert store._road[0, 0, 0, 1] == 4 and store._transit[0, 0, 0, 1] == 1


def test_transit_availability_and_msa():
    first = constant(10.0, 4)
    first[3] = 1.0
    first[3, 0, 1] = 0.0
    first[1, 0, 2] = np.inf
    first[2, 0, 3] = np.nan
    store = skim_store()
    set_transit(store, first)
    assert not store._transit[0][:, 0, :4].any()  # intrazonal, no boardings, not finite
    np.testing.assert_array_equal(store._transit[0][:, 0, 4], [10, 10, 10, 1])

    second = constant(20.0, 4)
    second[3] = 2.0
    second[3, 1, 2] = 0.0
    set_transit(store, second, k=2)
    np.testing.assert_array_equal(store._transit[0][:, 0, 1], [20, 20, 20, 2])  # only the new pair is available
    np.testing.assert_array_equal(store._transit[0][:, 1, 2], 0)  # the new pair is not
    np.testing.assert_array_equal(store._transit[0][:, 2, 3], [15, 15, 15, 1.5])
    np.testing.assert_array_equal(store._transit_zs[0][:, 2, 0], [15, 15, 15, 1.5])
    assert not np.diagonal(store._transit[0], axis1=1, axis2=2).any()


def test_transit_groups_take_turns_in_the_first_axis():
    new = random_skims(np.random.default_rng(5), 4)
    one = skim_store(transit_period_of=(1,))
    set_transit(one, new, tperiod=1)
    store = skim_store(transit_period_of=(1,), transit_groups=("bus", "rail"))
    set_transit(store, new, tperiod=1, group="rail")
    for name in ("transit", "transit_zs", "transit_sz"):
        grouped = getattr(store, f"_{name}")
        assert grouped.shape[0] == 4 and not grouped[:2].any()  # the two transit periods of bus, not set
        np.testing.assert_array_equal(grouped[2:], getattr(one, f"_{name}"))
    with pytest.raises(ValueError, match="give the transit group: one of bus, rail"):
        set_transit(store, new)
    with pytest.raises(ValueError, match="unknown transit group 'tram'; expected one of bus, rail"):
        set_transit(store, new, group="tram")


def test_bike_distances_to_and_from_stations(tmp_path):
    walk, bike = random_skims(np.random.default_rng(6), 2)
    bike[0, Z] = np.nan
    assert skim_store()._bike_zs is None
    store = skim_store(bike_to_stations=True)
    set_active(store, np.stack([walk, bike]))
    expected = np.where(np.isfinite(bike), bike, np.inf).astype(np.float32)
    np.testing.assert_array_equal(store._bike_zs, expected[:Z, Z:])
    np.testing.assert_array_equal(store._bike_sz, expected[Z:, :Z])

    # Saved in the bike distances of active.omx, and loaded where they are kept
    store.save(tmp_path)
    again = skim_store(bike_to_stations=True)
    again.load(tmp_path)
    np.testing.assert_array_equal(again._bike_zs, store._bike_zs)
    np.testing.assert_array_equal(again._bike_sz, store._bike_sz)


def test_version_counts_the_changes(demand_model, region, tmp_path):
    store = skim_store()
    assert store.version == 0
    set_road(store, constant(1.0))
    set_transit(store, constant(1.0, 4))
    set_active(store, constant(1.0, 2))
    assert store.version == 3
    before = store._road.copy()
    store.get_road("p0")["time"][:] = 2.0  # a copy: no change
    assert store.version == 3 and np.array_equal(store._road, before)

    demand_model.skims.save(tmp_path)
    model = DemandModel(region)
    model.skims.load(tmp_path)
    assert model.skims.version == 1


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

    store = skim_store()
    assert set_road(store, old, demand=demand) == 0.0  # nothing was finite before
    np.testing.assert_allclose(set_road(store, new, k=4, demand=demand), expected, rtol=1e-12)


def test_unknown_period_centroid_and_core():
    store = skim_store()
    ids = store.centroid_ids
    with pytest.raises(ValueError, match="unknown period 'am'; expected one of p0"):
        store.set_road("am", matrix(ROAD_FIELDS, constant(1.0), ids))
    with pytest.raises(ValueError, match=r"set_road\('p0'\): the matrix's index has no centroid 105"):
        store.set_road("p0", matrix(ROAD_FIELDS, np.ones((3, Z, Z)), ids[:Z]))  # zones only
    with pytest.raises(ValueError, match="set_transit\\('t0'\\): the matrix has no core 'boardings'"):
        store.set_transit("t0", matrix(TRANSIT_FIELDS[:3], constant(1.0), ids))


# The cores are matched to the centroids by the matrix's index, which may be in any order and hold other centroids
def test_matrices_by_centroid_id():
    rng = np.random.default_rng(7)
    store, ids = skim_store(), skim_store().centroid_ids
    road, transit, active = random_skims(rng), random_skims(rng, 4), random_skims(rng, 2)
    set_road(store, road)
    set_transit(store, transit)
    set_active(store, active)

    other = skim_store()
    order = np.r_[rng.permutation(N), N]  # shuffled, with a centroid of another model last
    shuffled = np.append(ids, 999)[order]

    def permuted(values):
        bigger = np.pad(values, ((0, 0), (0, 1), (0, 1)), constant_values=-1.0)
        return bigger[:, order][:, :, order]

    other.set_road("p0", matrix(ROAD_FIELDS, permuted(road), shuffled))
    other.set_transit("t0", matrix(TRANSIT_FIELDS, permuted(transit), shuffled))
    other.set_active(matrix(ACTIVE_FIELDS, permuted(active), shuffled))
    for name in ARRAYS:
        np.testing.assert_array_equal(getattr(other, name), getattr(store, name), name)


# The getters give what the setters take: set again, they store the same
def test_getters_round_trip():
    rng = np.random.default_rng(8)
    store = skim_store()
    set_road(store, random_skims(rng))
    set_transit(store, random_skims(rng, 4))
    set_active(store, random_skims(rng, 2))
    road, transit, active = store.get_road("p0"), store.get_transit("t0"), store.get_active()
    for got, cores in ((road, ROAD_FIELDS), (transit, TRANSIT_FIELDS), (active, ACTIVE_FIELDS)):
        assert list(got) == list(cores) and np.array_equal(got.index, store.centroid_ids)
        assert all(got[core].shape == (N, N) and got[core].dtype == np.float32 for core in cores)
    again = skim_store()
    again.set_road("p0", road)
    again.set_transit("t0", transit)
    again.set_active(active)
    off = ~np.eye(Z, dtype=bool)  # the intrazonal values are formed again from the rounded ones
    for name in ARRAYS:
        mine, theirs = getattr(again, name), getattr(store, name)
        if name in ("_road", "_transit", "_active"):
            mine, theirs = mine[..., off], theirs[..., off]
        np.testing.assert_array_equal(mine, theirs, name)


def _updates() -> dict:
    rng = np.random.default_rng(4)
    z, s = 300, 20
    n = z + s
    store = skim_store(z, s)
    set_road(store, random_skims(rng, n=n))
    change = set_road(store, random_skims(rng, n=n), k=3, demand=rng.uniform(0.0, 5.0, (n, n)))
    set_transit(store, random_skims(rng, 4, n))
    active = random_skims(rng, 2, n)
    set_active(store, active)
    return {"change": change} | {name: getattr(store, name) for name in ARRAYS}


def test_results_do_not_depend_on_the_thread_count():
    results = []
    try:
        for threads in (1, 0):
            _rng.set_num_threads(threads)
            results.append(_updates())
    finally:
        _rng.set_num_threads(0)
    one, many = results
    for name in one:
        np.testing.assert_array_equal(one[name], many[name], name)
