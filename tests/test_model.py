import shutil

import numpy as np
import pandas as pd
import pytest
from region import SyntheticSupply, set_skims

from simpletour import DemandModel, read_person_types
from simpletour._steps import location


def scenario_of(region, folder, change_centroids) -> DemandModel:
    """A model of a copy of the region with a changed centroids table, on free-flow skims"""
    shutil.copytree(region.parent, folder, ignore=shutil.ignore_patterns("output"))
    path = folder / "centroids.csv"
    change_centroids(pd.read_csv(path)).to_csv(path, index=False)
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    return model


def test_run_and_outputs(demand_model, region, tmp_path):
    demand_model.run()
    demand_model.write_outputs(tmp_path)
    tours, trips, persons = demand_model.tours, demand_model.trips, demand_model.persons
    for name, table in (
        ("tours", tours),
        ("trips", trips),
        ("household_choices", demand_model.households),
        ("person_choices", persons),
    ):
        pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / f"{name}.parquet"), table)
    assert len(tours) and (tours.destination >= 0).all() and (tours["mode"] >= 0).all()
    assert len(trips) >= 2 * len(tours)

    # the ids next to the indices
    zone_ids, centroid_ids = demand_model.zone_ids, demand_model.centroid_ids
    households = pd.read_parquet(region.parent / "households.parquet").set_index("household_id")
    np.testing.assert_array_equal(tours.person_id, tours.tour_id // 100)
    np.testing.assert_array_equal(tours.origin_id, households.home_zone[tours.household_id])
    np.testing.assert_array_equal(tours.destination_id, zone_ids[tours.destination])
    np.testing.assert_array_equal(trips.person_id, trips.trip_id // 1000)
    np.testing.assert_array_equal(trips.household_id, tours.household_id[trips.tour_index])
    np.testing.assert_array_equal(trips.origin_id, centroid_ids[trips.origin])
    np.testing.assert_array_equal(trips.destination_id, centroid_ids[trips.destination])
    station_ids = centroid_ids[len(zone_ids) :]
    assert trips.origin_id.isin(station_ids).any()  # park-and-ride and kiss-and-ride legs
    day_start = demand_model.settings.day_start
    np.testing.assert_array_equal(tours.out_clock_hour, (tours.out_hour + day_start) % 24)
    np.testing.assert_array_equal(tours.ret_clock_hour, (tours.ret_hour + day_start) % 24)
    np.testing.assert_array_equal(trips.clock_hour, (trips.hour + day_start) % 24)

    # the ids of the stops and stations, -1 for none, and the long-term choices
    for name, ids, index in (
        ("stop_out_zone_id", zone_ids, tours.stop_out_zone),
        ("stop_ret_zone_id", zone_ids, tours.stop_ret_zone),
        ("pnr_lot_id", station_ids, tours.pnr_lot),
        ("knr_out_station_id", station_ids, tours.knr_out_station),
        ("knr_ret_station_id", station_ids, tours.knr_ret_station),
    ):
        np.testing.assert_array_equal(tours[name], np.where(index >= 0, ids[index], -1))
        assert (tours[name] >= 0).any() and (tours[name] == -1).any()
    np.testing.assert_array_equal(persons.works_from_home, demand_model._context.work_zone == location.HOME)
    assert persons.works_from_home.any()


def test_other_centroids_have_no_role(demand_model, region, tmp_path):
    def add_generator(table):
        generator = pd.DataFrame({"centroid_id": [500], "lon": [2.0], "lat": [3.0], "pnr": [0], "knr": [0]})
        return pd.concat([generator, table])

    other = scenario_of(region, tmp_path / "scenario", add_generator)
    zones, n = len(other.zone_ids), len(other.centroid_ids)
    assert n == len(demand_model.centroid_ids) + 1 and other.centroid_ids[zones] == 500
    assert other.skims.road_zs.shape == demand_model.skims.road_zs.shape
    np.testing.assert_array_equal(other.transit_access_ids, demand_model.centroid_ids[zones:])  # not the generator
    demand_model.run()
    other.run()

    positions = ["origin", "destination"]  # which count the generator
    pd.testing.assert_frame_equal(other.tours, demand_model.tours)
    pd.testing.assert_frame_equal(other.trips.drop(columns=positions), demand_model.trips.drop(columns=positions))
    for period in other.settings.periods:
        for matrix in other.trip_matrices(period.name).values():
            assert matrix.shape == (n, n) and not matrix[zones].any() and not matrix[:, zones].any()
        assert other.trip_matrices(period.name, transit=False).keys() == {"car"}
    with pytest.raises(ValueError, match="unknown period"):
        other.trip_matrices("noon")


def test_saved_state_and_warm_start(demand_model, region, tmp_path):
    base = demand_model
    base.run()
    for array in (base.skims.road, base.skims.road_zs, base.skims.road_sz):
        array *= 2  # congested
    ctx = base._context
    ctx.stations.shadow_price[:] = -1.0
    base.save_state(tmp_path / "base")

    model = DemandModel(region)
    model.load_state(tmp_path / "base")
    for name in ("road", "road_zs", "road_sz", "transit", "transit_zs", "transit_sz", "active"):
        np.testing.assert_array_equal(getattr(model.skims, name), getattr(base.skims, name))
    stations = model._context.stations
    np.testing.assert_array_equal(stations.pnr_candidates, ctx.stations.pnr_candidates)
    np.testing.assert_array_equal(stations.shadow_price, ctx.stations.shadow_price)
    np.testing.assert_array_equal(model._context.shadow_prices["school"], ctx.shadow_prices["school"])

    def renumber_first(table):
        table.loc[0, "centroid_id"] += 1000  # a station new to the scenario
        return table

    scenario = scenario_of(region, tmp_path / "scenario", renumber_first)
    with pytest.raises(ValueError, match="kiss-and-ride centroids"):
        scenario.load_state(tmp_path / "base")
    own = scenario.skims.road_zs.copy()

    scenario.load_state(tmp_path / "base", warm_start=True)
    # the base's road skims and prices, but the scenario's own skims to the new station, and its own candidates
    np.testing.assert_array_equal(scenario.skims.road, base.skims.road)
    np.testing.assert_array_equal(scenario.skims.road_zs[..., 1:], base.skims.road_zs[..., 1:])
    np.testing.assert_array_equal(scenario.skims.road_zs[..., 0], own[..., 0])
    np.testing.assert_array_equal(scenario._context.stations.pnr_candidates, ctx.stations.pnr_candidates)
    np.testing.assert_array_equal(scenario._context.stations.shadow_price, [0, -1, -1, -1])
    assert scenario._context.shadow_prices["school"].max() == ctx.shadow_prices["school"].max()


def test_person_types_without_a_model(demand_model, region):
    folder, zone_ids = region.parent, demand_model.zone_ids
    types = read_person_types(region, folder / "households.parquet", folder / "persons.parquet", zone_ids)
    population = demand_model._context.population
    np.testing.assert_array_equal(types.index, population.person_id)
    np.testing.assert_array_equal(types.cat.codes, population.person_type)


def test_needs_road_skims(region):
    with pytest.raises(ValueError, match="no road skims for early, am1"):
        DemandModel(region).run()


def test_station_modes_need_stations(region, tmp_path):
    with pytest.raises(ValueError, match="pnr needs a centroid with pnr = 1"):
        scenario_of(region, tmp_path / "scenario", lambda table: table.assign(pnr=0))
