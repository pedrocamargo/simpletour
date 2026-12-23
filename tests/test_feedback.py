import dataclasses
from collections import Counter

import numpy as np
import pandas as pd
import pytest
import yaml
from aequilibrae.examples.create_example import create_example
from aequilibrae.matrix.aequilibrae_matrix import AequilibraeMatrix
from region import SyntheticSupply, make_region

from simpletour.data.aequilibrae_io import AequilibraeSupply
from simpletour.data.containers import Tours, Trips
from simpletour.model import entry, feedback, trips
from simpletour.steps import location

STEPS = ["logsums", "location", "cars", "frequency", "destination", "departure_mode", "detours"]


@pytest.fixture
def fake_model(monkeypatch):
    """Fake steps: one tour per person and `car_demand(iteration, period)` car trips between all pairs of centroids"""

    def install(car_demand=lambda k, period: 1.0):
        calls = []

        def step(name):
            def run(ctx):
                calls.append((ctx.iteration, name))
                if name == "frequency":
                    ctx.tours = Tours.empty(len(ctx.population.person_id))
                    ctx.cars = ctx.segment = np.zeros(len(ctx.population.household_id), np.int8)
                    ctx.work_zone = ctx.school_zone = np.full(len(ctx.population.person_id), -1)

            return run

        def build(ctx):
            ctx.trips = Trips.empty(2 * len(ctx.tours))

        def demand(ctx, period, transit=True):
            n = len(ctx.landuse.zone_ids) + len(ctx.stations.station_id)
            car = np.full((n, n), car_demand(ctx.iteration, period))
            return {"car": car, "transit": np.full((n, n), float(period))}

        for module, name in zip(feedback.STEPS, STEPS, strict=True):
            monkeypatch.setattr(module, "run", step(name))
        monkeypatch.setattr(trips, "build", build)
        monkeypatch.setattr(trips, "demand", demand)
        return calls

    return install


class FakeSupply:
    """Car time `time(k)` between centroids after the k-th assignment (0: free flow); transit in one period only"""

    def __init__(self, ctx, time):
        self.zones = len(ctx.landuse.zone_ids)
        self.n = self.zones + len(ctx.stations.station_id)
        self.time = time
        self.assigned = Counter()
        self.transit_calls = []

    def free_flow_road(self):
        return self._road(self.time(0))

    def assign_road(self, period, demand):
        self.assigned[period] += 1
        return self._road(self.time(self.assigned[period]))

    def transit_skims(self, tperiod):
        self.transit_calls.append(tperiod)
        return np.ones((4, self.n, self.n)) if tperiod == 0 else None

    def active_distances(self):
        return np.ones((2, self.zones, self.zones))

    def _road(self, time):
        road = np.stack([np.full((self.n, self.n), value) for value in (time, 5.0, 0.0)])
        road[:, np.eye(self.n, dtype=bool)] = 0
        return road


def load(region, output_folder, **settings):
    ctx = entry.load(region)
    ctx.settings = dataclasses.replace(ctx.settings, output_folder=output_folder, **settings)
    return ctx


def test_msa_and_outputs(region, fake_model, tmp_path):
    ctx = load(region, tmp_path, max_iterations=3, skim_change=0.0, demand_change=0.0)
    calls = fake_model()
    supply = FakeSupply(ctx, lambda k: 10.0 * k if k else 99.0)
    feedback.run(ctx, supply)

    assert calls == [(k, name) for k in (1, 2, 3) for name in STEPS]
    assert supply.assigned == dict.fromkeys(range(len(ctx.settings.periods)), 3)
    # iteration 1 replaces the free-flow times, so the skims are the mean of the three assignments
    off_diagonal = ~np.eye(supply.zones, dtype=bool)
    np.testing.assert_allclose(ctx.skims.road[:, 0][:, off_diagonal], 20.0, rtol=1e-6)
    np.testing.assert_allclose(ctx.skims.road_zs[:, 0], 20.0, rtol=1e-6)
    np.testing.assert_allclose(ctx.skims.road_sz[:, 0], 20.0, rtol=1e-6)
    assert supply.transit_calls == list(range(len(ctx.settings.transit_periods)))
    assert (ctx.skims.transit[0, 3][off_diagonal] == 1).all() and not ctx.skims.transit[1:].any()
    assert (ctx.skims.active[0][off_diagonal] == 1).all()

    tours = Tours.from_parquet(tmp_path / "tours.parquet")
    assert len(tours) == len(ctx.population.person_id)
    assert len(pd.read_parquet(tmp_path / "trips.parquet")) == 2 * len(tours)
    centroids = np.concatenate([ctx.landuse.zone_ids, ctx.stations.node_id])
    for period, info in enumerate(ctx.settings.periods):
        matrix = AequilibraeMatrix.from_omx(tmp_path / f"demand_{info.name}.omx")
        np.testing.assert_array_equal(matrix.index, centroids)
        assert (matrix["car"] == 1).all() and (matrix["transit"] == period).all()
    history = pd.read_csv(tmp_path / "convergence.csv")
    assert history.iteration.tolist() == [1, 2, 3]
    assert history.car_trips.tolist() == [len(ctx.settings.periods) * supply.n**2] * 3


@pytest.mark.parametrize(
    ("time", "car_demand", "iterations"),
    [
        (lambda k: 10.0, lambda k, period: 1.0, 2),  # stable: stops at the first test
        (lambda k: 10.0 * (k + 1), lambda k, period: 1.0, 4),  # the skims keep changing
        (lambda k: 10.0, lambda k, period: k, 4),  # the demand keeps changing
        (lambda k: 10.0, lambda k, period: 1.0 + (k + period) % 2, 4),  # trips change period at a constant total
    ],
)
def test_convergence(region, fake_model, tmp_path, time, car_demand, iterations):
    ctx = load(region, tmp_path, max_iterations=4)
    fake_model(car_demand)
    feedback.run(ctx, FakeSupply(ctx, time))

    assert ctx.iteration == iterations
    assert len(pd.read_csv(tmp_path / "convergence.csv")) == iterations


def test_saved_state_and_warm_start(region, fake_model, tmp_path, monkeypatch):
    fake_model()
    base = load(region, tmp_path / "base", max_iterations=1)
    base.shadow_prices["school"] = np.full((3, len(base.landuse.zone_ids)), 0.5)
    base.stations.shadow_price[:] = -1.0
    feedback.run(base, FakeSupply(base, lambda k: 30.0 if k else 20.0))

    ctx = load(region, tmp_path)
    feedback.load_state(ctx, tmp_path / "base")
    for name in ("road", "road_zs", "road_sz", "transit", "active"):
        np.testing.assert_array_equal(getattr(ctx.skims, name), getattr(base.skims, name))
    np.testing.assert_array_equal(ctx.stations.pnr_candidates, base.stations.pnr_candidates)
    np.testing.assert_array_equal(ctx.shadow_prices["school"], base.shadow_prices["school"])

    scenario = load(region, tmp_path / "scenario", max_iterations=1)
    scenario.stations.station_id[0] += 1000  # a station new to the scenario
    with pytest.raises(ValueError, match="stations"):
        feedback.load_state(scenario, tmp_path / "base")

    seen = {}
    first_step = feedback.STEPS[0].run

    def look(ctx):
        first_step(ctx)
        seen.update(road=ctx.skims.road[0, 0, 0, 1], to_stations=ctx.skims.road_zs[0, 0, 0].tolist())
        seen.update(school=ctx.shadow_prices["school"].max(), lots=ctx.stations.shadow_price.tolist())

    monkeypatch.setattr(feedback.STEPS[0], "run", look)
    feedback.run(scenario, FakeSupply(scenario, lambda k: 10.0), warm_start=tmp_path / "base")
    # the base's road skims and prices, but the scenario's free-flow skims to the new station
    assert seen == {"road": 30.0, "to_stations": [10.0, 30.0, 30.0, 30.0], "school": 0.5, "lots": [0, -1, -1, -1]}


@pytest.fixture
def sioux_falls(tmp_path):
    """Sioux Falls with the model listed in its run module, on a synthetic population of its 24 nodes"""
    project = create_example(tmp_path / "sioux_falls")
    settings = make_region(project.project_base_path / "demand_model", n_zones=24, n_persons=2_000, n_stations=0)
    cfg = yaml.safe_load(settings.read_text(encoding="utf-8"))
    del cfg["inputs"]["stations"]
    cfg["modes"] = ["car_driver", "car_passenger", "walk", "bike"]  # the project has no transit
    cfg["feedback"]["max_iterations"] = 2
    for period in cfg["periods"]:
        period["capacity_factor"] *= 0.001  # congestion from a small population
    cfg["aequilibrae"]["road"] |= {"block_centroid_flows": False, "max_iter": 20, "rgap": 0.001}
    settings.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with open(project.project_base_path / "run" / "__init__.py", "a", encoding="utf-8") as module:
        module.write("\nfrom simpletour.model.entry import demand_model\n")
    project.parameters["run"]["demand_model"] = {"settings_path": "demand_model/settings.yml"}
    project.project_parameters.write_back()
    yield project
    project.close()


@pytest.mark.spatialite
def test_end_to_end_on_aequilibrae(sioux_falls):
    ctx = sioux_falls.run["demand_model"]()  # entry.run with an AequilibraeSupply

    free_flow = AequilibraeSupply(sioux_falls, ctx.settings, ctx.landuse.zone_ids, ctx.stations).free_flow_road()[0]
    off_diagonal = ~np.eye(24, dtype=bool)
    congested = ctx.skims.road[:, 0][:, off_diagonal]
    assert np.isfinite(congested).all() and congested.sum() > 1.1 * len(congested) * free_flow[off_diagonal].sum()

    output = ctx.settings.output_folder
    assert len(pd.read_csv(output / "convergence.csv")) == 2
    assert len(pd.read_parquet(output / "tours.parquet")) == len(ctx.tours) > 0
    assert len(pd.read_parquet(output / "trips.parquet")) == len(ctx.trips) > 0
    for period in ctx.settings.periods:
        assert (output / f"demand_{period.name}.omx").exists()
        assert pd.read_parquet(output / f"link_flows_{period.name}.parquet").car_tot.sum() > 0

    # the command line, warm-started from that run
    settings = ctx.settings.folder / "settings.yml"
    entry.main([str(settings), str(sioux_falls.project_base_path), "--warm-start", str(output)])
    assert len(pd.read_csv(output / "convergence.csv")) == 2


def test_end_to_end(region, tmp_path):
    ctx = load(region, tmp_path, max_iterations=2, skim_change=0.0)
    feedback.run(ctx, SyntheticSupply(region.parent))

    history = pd.read_csv(tmp_path / "convergence.csv")
    assert len(history) == 2 and (history.car_trips > 0).all()
    assert len(ctx.tours) and (ctx.tours.destination >= 0).all() and (ctx.tours.mode >= 0).all()
    assert len(ctx.trips) >= 2 * len(ctx.tours)

    # the ids next to the indices
    tours = pd.read_parquet(tmp_path / "tours.parquet")
    households = pd.read_parquet(region.parent / "households.parquet").set_index("household_id")
    np.testing.assert_array_equal(tours.person_id, tours.tour_id // 100)
    np.testing.assert_array_equal(tours.origin_id, households.home_zone[tours.household_id])
    np.testing.assert_array_equal(tours.destination_id, ctx.landuse.zone_ids[tours.destination])
    written = pd.read_parquet(tmp_path / "trips.parquet")
    centroids = np.concatenate([ctx.landuse.zone_ids, ctx.stations.node_id])
    np.testing.assert_array_equal(written.person_id, written.trip_id // 1000)
    np.testing.assert_array_equal(written.household_id, tours.household_id[written.tour_index])
    np.testing.assert_array_equal(written.origin_id, centroids[written.origin])
    np.testing.assert_array_equal(written.destination_id, centroids[written.destination])
    assert written.origin_id.isin(ctx.stations.node_id).any()  # park-and-ride and kiss-and-ride legs
    day_start = ctx.settings.day_start
    np.testing.assert_array_equal(tours.out_clock_hour, (tours.out_hour + day_start) % 24)
    np.testing.assert_array_equal(tours.ret_clock_hour, (tours.ret_hour + day_start) % 24)
    np.testing.assert_array_equal(written.clock_hour, (written.hour + day_start) % 24)

    # the ids of the stops and stations, -1 for none, and the long-term choices
    zone_ids, station_ids = ctx.landuse.zone_ids, ctx.stations.station_id
    for name, ids, index in (
        ("stop_out_zone_id", zone_ids, tours.stop_out_zone),
        ("stop_ret_zone_id", zone_ids, tours.stop_ret_zone),
        ("pnr_lot_id", station_ids, tours.pnr_lot),
        ("knr_out_station_id", station_ids, tours.knr_out_station),
        ("knr_ret_station_id", station_ids, tours.knr_ret_station),
    ):
        np.testing.assert_array_equal(tours[name], np.where(index >= 0, ids[index], -1))
        assert (tours[name] >= 0).any() and (tours[name] == -1).any()
    cars = pd.read_parquet(tmp_path / "household_choices.parquet")
    np.testing.assert_array_equal(cars.household_id, ctx.population.household_id)
    np.testing.assert_array_equal(cars.cars, ctx.cars)
    np.testing.assert_array_equal(cars.segment, ctx.segment)
    persons = pd.read_parquet(tmp_path / "person_choices.parquet")
    for name, zone in (("work_zone_id", ctx.work_zone), ("school_zone_id", ctx.school_zone)):
        np.testing.assert_array_equal(persons[name], np.where(zone >= 0, zone_ids[zone], -1))
    np.testing.assert_array_equal(persons.works_from_home, ctx.work_zone == location.HOME)
    assert persons.works_from_home.any()
