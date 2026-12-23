from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from aequilibrae.examples.create_example import create_example
from aequilibrae.matrix.aequilibrae_matrix import AequilibraeMatrix
from aequilibrae.routing.network import Network
from shapely.geometry import LineString, Point

from simpletour import terms
from simpletour.data.aequilibrae_io import AequilibraeSupply

pytestmark = pytest.mark.spatialite

# Sioux Falls has a centroid on every node: only a few are zones here, so that paths can run through the others
ZONES = np.array([1, 2, 7, 13, 20])
STATION = 100
N = len(ZONES) + 1
STATIONS = SimpleNamespace(station_id=np.array([1]), node_id=np.array([STATION]))
VALUE_OF_TIME = 600.0  # per hour: high enough for the tolled links of Sioux Falls to be used
ROAD = {
    "mode": "c",
    "time_field": "free_flow_time",
    "distance_field": "distance",
    "toll_field": "toll",
    "value_of_time": VALUE_OF_TIME,
    "capacity_field": "capacity",
    "algorithm": "bfw",
    "max_iter": 20,
    "rgap": 0.001,
    "vdf": "BPR",
    "vdf_parameters": {"alpha": "b", "beta": "power"},
}


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    project = create_example(tmp_path_factory.mktemp("project") / "sioux_falls")
    nodes = project.tables.nodes
    near = nodes.get(10).geometry
    station = Point(near.x + 0.002, near.y - 0.002)
    nodes.insert(node_id=STATION, is_centroid=1, geometry=station)
    for node in (10, 16):  # connectors, left untolled (NULL)
        project.tables.links.insert(
            geometry=LineString([station, nodes.get(node).geometry]),
            modes="c",
            direction=0,
            link_type="centroid_connector",
            capacity_ab=99999,
            capacity_ba=99999,
            free_flow_time=1,
            b=0.15,
            power=4,
        )
    yield project
    project.close()


def supply(project, folder=None, road=ROAD, zones=ZONES, stations=STATIONS, modes=("car_driver",), **options):
    settings = SimpleNamespace(
        modes_enabled=np.array([mode in modes for mode in terms.MODES], np.uint8),
        aequilibrae={"road": road, **options},
        periods=(SimpleNamespace(name="am", capacity_factor=1.0), SimpleNamespace(name="pm", capacity_factor=4.0)),
        transit_periods=("am", "midday"),
        folder=folder,
    )
    return AequilibraeSupply(project, settings, zones, stations)  # ty: ignore[invalid-argument-type]


def test_road_skims_and_assignment(project):
    road = supply(project)
    free = road.free_flow_road()
    assert free.shape == (3, N, N) and free.dtype == np.float64 and np.isfinite(free).all()
    off_diagonal = ~np.eye(N, dtype=bool)
    assert (free[:2][:, off_diagonal] > 0).all()  # including the station's row and column
    assert free[1].max() < 100  # km
    assert free[2].max() > 0

    demand = np.full((N, N), 2000.0)
    congested = road.assign_road(0, demand)
    assert congested.shape == (3, N, N) and np.isfinite(congested).all()
    cost, free_cost = (skims[0] + skims[2] * 60 / VALUE_OF_TIME for skims in (congested, free))  # what paths minimise
    assert (cost >= free_cost - 1e-9).all() and congested[0].sum() > 1.01 * free[0].sum()
    assert road.link_flows(0).car_tot.sum() > 0
    assert road.assign_road(1, demand)[0].sum() < congested[0].sum()  # four times the capacity


def test_omx_transit_skims(project, tmp_path):
    ids = np.array([STATION, 999, *ZONES[::-1]])  # another order, and a zone the model doesn't have
    skims = AequilibraeMatrix(index=ids)
    for k, name in enumerate(("ivt", "wait", "walk", "boardings")):
        skims[name] = k * 1e6 + ids[:, None] * 1000 + ids[None, :]
    skims.save_as_omx(tmp_path / "am.omx")

    transit = supply(project, tmp_path, transit={"skims": {"am": "am.omx"}})
    result = transit.transit_skims(0)
    centroids = np.array([*ZONES, STATION])
    np.testing.assert_array_equal(result, np.arange(4)[:, None, None] * 1e6 + centroids[:, None] * 1000 + centroids)
    assert transit.transit_skims(1) is None
    assert supply(project, transit=None).transit_skims(0) is None


def test_active_distances(project, monkeypatch):
    zones = len(ZONES)
    road = supply(project)
    fallback = road.active_distances()
    free = road.free_flow_road()
    np.testing.assert_array_equal(fallback, np.stack([free[1, :zones, :zones]] * 2))
    monkeypatch.setattr(road, "free_flow_road", lambda: pytest.fail("free-flow skims computed twice"))
    np.testing.assert_array_equal(road.active_distances(), fallback)

    walk = supply(project, walk_mode="c").active_distances()  # shortest distance on the mode's own graph
    assert walk.shape == (2, zones, zones) and np.isfinite(walk).all()
    assert (walk[0] <= walk[1] + 1e-9).all() and walk[0].sum() > 0
    np.testing.assert_array_equal(walk[1], fallback[1])


@pytest.mark.parametrize(
    ("value_of_time", "skims", "tolled_flow"), [(60, (10.0, 8.0, 5.0), 200.0), (15, (20.0, 18.0, 0.0), 0.0)]
)
def test_tolls_enter_route_choice(project, value_of_time, skims, tolled_flow):
    # Between zones 1 and 2: a tolled link of 10 minutes, or 20 free minutes through node 3
    links = pd.DataFrame(
        {
            "link_id": [1, 2, 3],
            "a_node": [1, 1, 3],
            "b_node": [2, 3, 2],
            "direction": [0, 0, 0],
            "modes": ["c"] * 3,
            "distance": [8000.0, 9000.0, 9000.0],
            "free_flow_time": [10.0] * 3,
            "capacity": [1e6] * 3,  # no congestion
            "toll": [5.0, np.nan, np.nan],
            "b": [0.15] * 3,
            "power": [4.0] * 3,
        }
    )
    network = Network(links, lonlat=pd.DataFrame({"lon": [0.0, 0.2, 0.1], "lat": [0.0, 0.0, 0.1]}, index=[1, 2, 3]))
    road = SimpleNamespace(build_network=lambda fields, modes: network)
    model = supply(
        SimpleNamespace(road=road, parameters=project.parameters),
        road=ROAD | {"value_of_time": value_of_time},
        zones=np.array([1, 2]),
        stations=SimpleNamespace(node_id=np.empty(0, np.int64)),
    )
    for result in (model.free_flow_road(), model.assign_road(0, np.array([[0.0, 100.0], [100.0, 0.0]]))):
        np.testing.assert_allclose(result[:, 0, 1], skims)  # time, km, toll
    assert model.link_flows(0).car_tot[1] == tolled_flow


def test_background_demand(project, tmp_path):
    # Zones 1 and 2 on either side of node 3, which also leads to node 4, an external station
    links = pd.DataFrame(
        {
            "link_id": [1, 2, 3],
            "a_node": [1, 3, 4],
            "b_node": [3, 2, 3],
            "direction": [0, 0, 0],
            "modes": ["c"] * 3,
            "distance": [1000.0] * 3,
            "free_flow_time": [10.0] * 3,
            "capacity": [1000.0] * 3,
            "b": [0.15] * 3,
            "power": [4.0] * 3,
        }
    )
    lonlat = pd.DataFrame({"lon": [0.0, 0.2, 0.1, 0.1], "lat": [0.0, 0.0, 0.0, 0.1]}, index=[1, 2, 3, 4])
    network = Network(links, lonlat=lonlat)
    for period in ("am", "pm"):
        external = AequilibraeMatrix(index=np.array([4, 2, 1]))  # aligned to the model by id
        external["light"] = np.array([[0.0, 300.0, 100.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])  # from the station
        external["heavy"] = np.array([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0], [0.0, 0.0, 0.0]])  # from zone 2 to it
        external.save_as_omx(tmp_path / f"external_{period}.omx")

    fake = SimpleNamespace(road=SimpleNamespace(build_network=lambda fields, modes: network))
    fake.parameters = project.parameters
    road = ROAD | {"toll_field": None}
    background = {"path": "external_{period}.omx", "cores": {"light": 1.0, "heavy": 2.5}}
    options = {"zones": np.array([1, 2]), "stations": SimpleNamespace(node_id=np.empty(0, np.int64))}
    plain = supply(fake, road=road, **options)
    loaded = supply(fake, tmp_path, road=road | {"background": background}, **options)

    free = loaded.free_flow_road()
    np.testing.assert_allclose(free, plain.free_flow_road())  # over the zones only
    demand = np.array([[0.0, 500.0], [200.0, 0.0]])
    without, with_background = plain.assign_road(0, demand), loaded.assign_road(0, demand)
    assert with_background.shape == (3, 2, 2)
    assert (with_background[0, [0, 1], [1, 0]] > without[0, [0, 1], [1, 0]]).all()

    flows = loaded.link_flows(0)
    np.testing.assert_allclose(flows.car_tot, [700.0, 700.0, 0.0])
    np.testing.assert_allclose(flows.light_tot, [100.0, 300.0, 400.0])
    np.testing.assert_allclose(flows.heavy_tot, [0.0, 50.0, 50.0])
    np.testing.assert_allclose(flows.PCE_tot, flows.car_tot + flows.light_tot + 2.5 * flows.heavy_tot)

    heavy = {"pce": 2.5, "toll_field": "toll_heavy", "value_of_time": 90.0}  # its own toll and value of time
    tolled = supply(
        fake, tmp_path, road=road | {"background": background | {"cores": {"light": 1.0, "heavy": heavy}}}, **options
    )
    light_class, heavy_class = tolled._background_classes(0)
    assert (light_class.fixed_cost_field, light_class.pce) == (None, 1.0)
    assert (heavy_class.fixed_cost_field, heavy_class.vot, heavy_class.pce) == ("toll_heavy", 1.5, 2.5)


def test_link_types(project):
    # A chain of two links from zone 1 to zone 2: the settings make the first slower, narrower and steeper
    links = pd.DataFrame(
        {
            "link_id": [1, 2],
            "a_node": [1, 3],
            "b_node": [3, 2],
            "direction": [0, 0],
            "modes": ["c"] * 2,
            "link_type": ["residential", "primary"],
            "distance": [1000.0] * 2,
            "free_flow_time": [6.0] * 2,
            "capacity": [1000.0] * 2,
            "b": [0.15] * 2,
        }
    )
    lonlat = pd.DataFrame({"lon": [0.0, 0.2, 0.1], "lat": [0.0, 0.0, 0.0]}, index=[1, 2, 3])
    fake = SimpleNamespace(parameters=project.parameters)
    fake.road = SimpleNamespace(build_network=lambda fields, modes: Network(links.copy(), lonlat=lonlat))
    options = {"zones": np.array([1, 2]), "stations": SimpleNamespace(node_id=np.empty(0, np.int64))}
    road = ROAD | {"toll_field": None, "vdf_parameters": {"alpha": "b", "beta": 4.0}}  # a field and a number
    residential = {"capacity": 0.5, "speed": 0.75, "alpha": 1.0, "beta": 2.0}

    model = supply(fake, road=road | {"link_types": {"residential": residential}}, **options)
    np.testing.assert_allclose(model.free_flow_road()[:2, 0, 1], [8.0 + 6.0, 2.0])  # minutes, and km as they were
    congested = model.assign_road(0, np.array([[0.0, 500.0], [0.0, 0.0]]))
    np.testing.assert_allclose(congested[0, 0, 1], 8 * (1 + 1.0 * 1.0**2) + 6 * (1 + 0.15 * 0.5**4))


def test_transit_modes_need_skims():
    with pytest.raises(ValueError, match="no transit skims for the modes walk_transit"):
        supply(None, modes=("car_driver", "walk_transit"))
