import shutil

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from region import SyntheticSupply, make_region, matrix, set_skims
from test_modes import TODAY

from simpletour import DemandModel, check_model, read_person_types
from simpletour._engine import _departure_mode
from simpletour._steps import location
from simpletour._terms import ROAD_FIELDS

# Bike-and-ride to every station of the region, with a few bike spaces at each, and a code of its own
BIKE_AND_RIDE = {
    "kind": "bike_and_ride",
    "code": 21,
    "nest": "transit",
    "candidates": 2,
    "capacity": "bike_spaces",
    "assignment": "transit",
    "access_assignment": "bike",
}


def all_logsums(model) -> np.ndarray:
    """The mode logsums of every purpose, (zones, purposes, logsum segments, zones)"""
    return np.stack([model.mode_logsums(purpose) for purpose in model.settings.purposes], axis=1)


def scenario_of(region, folder, change_centroids) -> DemandModel:
    """A model of a copy of the region with a changed centroids table, on free-flow skims"""
    shutil.copytree(region.parent, folder)
    path = folder / "centroids.csv"
    change_centroids(pd.read_csv(path)).to_csv(path, index=False)
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    return model


def bike_and_ride_model(region, folder) -> DemandModel:
    """A model of a copy of the region with the region's modes and BIKE_AND_RIDE, on free-flow skims"""
    shutil.copytree(region.parent, folder, ignore=shutil.ignore_patterns("output"))
    data, layout = yaml.safe_load((folder / region.name).read_text()), yaml.safe_load(TODAY)
    data |= {"modes": layout["modes"] | {"bike_and_ride": BIKE_AND_RIDE}, "nests": layout["nests"]}
    (folder / region.name).write_text(yaml.safe_dump(data, sort_keys=False))
    centroids = pd.read_csv(folder / "centroids.csv")
    centroids.assign(bike_and_ride=1, bike_spaces=40).to_csv(folder / "centroids.csv", index=False)
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    return model


def test_run_and_outputs(demand_model, region, tmp_path):
    demand_model.run()
    demand_model.write_outputs(tmp_path, iteration=1)
    tours, trips, households, persons = (
        demand_model.tours,
        demand_model.trips,
        demand_model.households,
        demand_model.persons,
    )
    for name, table in (
        ("tours", tours),
        ("trips", trips),
        ("household_choices", households),
        ("person_choices", persons),
    ):
        pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / f"{name}_iter_01.parquet"), table)
    assert len(tours) and (tours.destination_id >= 0).all()
    assert len(trips) >= 2 * len(tours)

    # ids, names and clock hours, never positions
    positions = {"origin", "destination", "person_index", "household_index", "tour_index", "out_station"}
    positions |= {"ret_station", "stop_out_zone", "stop_ret_zone", "segment", "vot_band", "assign_class"}
    for table in (tours, trips, households, persons):
        assert not positions & set(table)

    # the modes by name, in the settings' order, also in the files
    modes = demand_model.modes
    assert list(modes.index) == ["car_driver", "car_passenger", "walk_transit", "pnr", "knr", "walk", "bike"]
    assert list(modes.code) == list(range(1, 8))
    ctx = demand_model._context
    settings = demand_model.settings
    assert list(tours["mode"].cat.categories) == list(modes.index)
    np.testing.assert_array_equal(tours["mode"].cat.codes, ctx.tours.mode)
    by_tour = pd.concat([tours, demand_model.out_of_home_tours]).set_index("tour_id")
    np.testing.assert_array_equal(trips["mode"], by_tour["mode"].loc[trips.tour_id])
    assert list(trips.dest_purpose.cat.categories) == [*settings.purposes, "home"]
    assert list(trips.period.cat.categories) == [period.name for period in settings.periods]
    for name in ("tours", "trips"):
        schema = pq.read_schema(tmp_path / f"{name}_iter_01.parquet")
        assert pa.types.is_dictionary(schema.field("mode").type) and b"modes" not in schema.metadata

    # the ids
    zone_ids, centroid_ids = demand_model.zone_ids, demand_model.centroid_ids
    homes = pd.read_parquet(region.parent / "households.parquet").set_index("household_id")
    np.testing.assert_array_equal(tours.person_id, tours.tour_id // 100)
    np.testing.assert_array_equal(tours.origin_id, homes.home_zone_id[tours.household_id])
    np.testing.assert_array_equal(tours.destination_id, zone_ids[ctx.tours.destination])
    np.testing.assert_array_equal(trips.person_id, trips.trip_id // 1000)
    np.testing.assert_array_equal(trips.household_id, by_tour.household_id.loc[trips.tour_id])
    assert trips.origin_id.isin(demand_model.station_ids).any()  # park-and-ride and kiss-and-ride legs
    assert trips.origin_id.isin(centroid_ids).all()
    day_start = settings.day_start
    np.testing.assert_array_equal(tours.out_hour, (ctx.tours.out_hour + day_start) % 24)
    np.testing.assert_array_equal(tours.ret_hour, (ctx.tours.ret_hour + day_start) % 24)

    # the ids of the stops and stations, -1 for none, and the long-term choices
    for name in ("stop_out_zone_id", "stop_ret_zone_id", "out_station_id", "ret_station_id"):
        assert (tours[name] >= 0).any() and (tours[name] == -1).any()
    np.testing.assert_array_equal(persons.works_from_home, demand_model._context.work_zone == location.HOME)
    assert persons.works_from_home.any()


def test_population_before_a_run(demand_model):
    households, persons = demand_model.households, demand_model.persons
    assert list(households) == ["household_id", "home_zone_id", "income", "income_band"]
    assert "work_zone_id" not in persons
    assert tuple(persons.person_type.cat.categories) == demand_model.settings.person_types


def test_first_run_locations_read_modelled_cars(demand_model):
    demand_model.run()
    first = demand_model.persons
    demand_model.run()
    # With the synthetic cars behind the first run's locations, several workers in a hundred would move
    assert (demand_model.persons.work_zone_id != first.work_zone_id).mean() < 0.005


def test_tables_on_new_skims_leave_the_trips(demand_model, region):
    demand_model.run()
    trips, matrices = demand_model.trips, demand_model.trip_matrices("am2")
    road = SyntheticSupply(region.parent).free_flow_road()
    demand_model.skims.set_road("am1", matrix(demand_model.centroid_ids, ROAD_FIELDS, road))  # as after an assignment
    demand_model.person_logsums()
    pd.testing.assert_frame_equal(demand_model.trips, trips)
    for name, values in demand_model.trip_matrices("am2").items():
        np.testing.assert_array_equal(values, matrices[name])


def test_fare_of_a_person_type_changes_its_own_choices(demand_model, region, tmp_path):
    folder = shutil.copytree(region.parent, tmp_path / "scenario", ignore=shutil.ignore_patterns("output"))
    data = yaml.safe_load((folder / region.name).read_text())
    data["skims"]["fare"]["person_type"] = {"retired": {"base": 0.0, "per_extra_boarding": 0.0, "per_km": 0.0}}
    (folder / region.name).write_text(yaml.safe_dump(data, sort_keys=False))
    free = DemandModel(folder / region.name)
    set_skims(free, SyntheticSupply(folder))
    logsums_ = all_logsums(free)  # on the lot prices the runs start from
    assert logsums_.shape[2] == 10
    np.testing.assert_array_equal(logsums_[:, :, :5], all_logsums(demand_model))
    demand_model.run()
    free.run()
    retired = demand_model.settings.person_types.index("retired")
    ctx = free._context  # the retired take the logsums of the second fare
    np.testing.assert_array_equal(ctx.person_segment(ctx.segment) // 5, ctx.population.person_type == retired)
    rides, others = [], []
    for model in (demand_model, free):
        tours = model.tours
        is_retired = tours.person_id.map(model.persons.set_index("person_id").person_type) == "retired"
        rides.append(tours["mode"][is_retired].isin(("walk_transit", "pnr", "knr")).sum())
        others.append(tours[~is_retired].reset_index(drop=True))
    assert rides[1] > 1.2 * rides[0] > 0
    pd.testing.assert_frame_equal(*others)  # nobody else's tours change


def fare_zone_region(region, folder, fare, fare_zones):
    """A copy of the region with `fare`, the zones in `fare_zones` and the stations in fare zone 1"""
    shutil.copytree(region.parent, folder, ignore=shutil.ignore_patterns("output"))
    landuse = pd.read_parquet(folder / "landuse.parquet")
    landuse.assign(fare_zone=fare_zones).to_parquet(folder / "landuse.parquet", index=False)
    pd.read_csv(folder / "centroids.csv").assign(fare_zone=1).to_csv(folder / "centroids.csv", index=False)
    data = yaml.safe_load((folder / region.name).read_text())
    data["skims"]["fare"] = fare
    (folder / region.name).write_text(yaml.safe_dump(data, sort_keys=False))
    return folder / region.name


def test_one_fare_zone_is_a_base_fare(demand_model, region, tmp_path):
    fare = {"base": 0.5, "per_extra_boarding": 0.5, "per_km": 0.05, "zones": {1: {1: 1.5}}}  # 2.0 in all, as before
    path = fare_zone_region(region, tmp_path / "scenario", fare, 1)
    zoned = DemandModel(path)
    set_skims(zoned, SyntheticSupply(path.parent))
    demand_model.run()
    zoned.run()
    np.testing.assert_array_equal(all_logsums(zoned), all_logsums(demand_model))
    pd.testing.assert_frame_equal(zoned.tours, demand_model.tours)


@pytest.mark.parametrize(
    ("room", "first", "later", "loaded"),
    [
        (1, [1] * 7, [1] * 7, [1] * 6),  # shopping twice in a simulated run: escort can't be held with it
        (3, [1, 2, 3, 1], [2, 3, 1], [3, 3]),  # in the first run, shopping by itself before work and education
    ],
    ids=["one_purpose", "three_purposes"],
)
def test_logsums_held_in_groups(demand_model, region, tmp_path, monkeypatch, room, first, later, loaded):
    folder = shutil.copytree(region.parent, tmp_path / "streamed", ignore=shutil.ignore_patterns("output"))
    zones, purposes = len(demand_model.zone_ids), demand_model.settings.purposes
    data = yaml.safe_load((folder / region.name).read_text())
    memory = (room + 0.5) * zones * 5 * zones * 4 / 2**30  # GiB: the logsums of `room` purposes fit
    (folder / region.name).write_text(yaml.safe_dump(data | {"logsum_memory": memory}, sort_keys=False))
    streamed = DemandModel(folder / region.name)
    set_skims(streamed, SyntheticSupply(folder))

    calls = []  # the purposes of each kernel call
    kernel = _departure_mode.destination_logsums

    def counted(skims, coefficients, *args, **kwargs):
        calls.append(len(coefficients.time_scale))
        kernel(skims, coefficients, *args, **kwargs)

    monkeypatch.setattr(_departure_mode, "destination_logsums", counted)
    for expected in (first, later):  # the first run of a model without cars, then a later one
        for model, want in ((demand_model, [len(purposes)]), (streamed, expected)):
            calls.clear()
            model.run()
            assert calls == want
        for table in ("tours", "trips", "households", "persons"):
            pd.testing.assert_frame_equal(getattr(streamed, table), getattr(demand_model, table))
    demand_model.write_outputs(tmp_path / "base")
    for model, want in ((demand_model, [len(purposes)]), (streamed, loaded)):  # with the long-term decisions loaded
        model.load_long_term_decisions(
            tmp_path / "base/household_choices.parquet", tmp_path / "base/person_choices.parquet"
        )
        calls.clear()
        model.run()
        assert calls == want
    pd.testing.assert_frame_equal(streamed.tours, demand_model.tours)
    np.testing.assert_array_equal(all_logsums(streamed), all_logsums(demand_model))
    assert streamed._context.logsum_buffer.size == room * zones * 5 * zones  # the memory of `room` purposes


def test_usual_locations_of_purposes_of_other_names(demand_model, region, tmp_path):
    folder = shutil.copytree(region.parent, tmp_path / "renamed", ignore=shutil.ignore_patterns("output"))
    names = {"work": "job", "education": "study"}

    def renamed(node):
        if isinstance(node, list):  # such as the anchors of out_of_home.yml
            return [names.get(value, value) if isinstance(value, str) else renamed(value) for value in node]
        return {names.get(key, key): renamed(value) for key, value in node.items()} if isinstance(node, dict) else node

    data = yaml.safe_load((folder / region.name).read_text())
    usual = {"work": {"code": 1, "usual_location": "work"}, "education": {"code": 2, "usual_location": "school"}}
    data["purposes"] = {names.get(name, name): entry | usual.get(name, {}) for name, entry in data["purposes"].items()}
    (folder / region.name).write_text(yaml.safe_dump(data, sort_keys=False))
    for path in (folder / "coefficients").glob("*.yml"):
        path.write_text(yaml.safe_dump(renamed(yaml.safe_load(path.read_text())), sort_keys=False))
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    demand_model.run()
    model.run()
    back = {new: old for old, new in names.items()}
    for table in ("tours", "trips", "households", "persons"):  # the same choices, under the purposes' new names
        renamed_back = getattr(model, table).apply(
            lambda column: (
                column.cat.rename_categories(lambda name: back.get(name, name))
                if isinstance(column.dtype, pd.CategoricalDtype)
                else column
            )
        )
        pd.testing.assert_frame_equal(renamed_back, getattr(demand_model, table))


def test_bad_zone_fares(region, tmp_path):
    fare = {"base": 0.0, "per_extra_boarding": 0.5, "per_km": 0.0, "zones": "fares.csv"}
    path = fare_zone_region(region, tmp_path / "scenario", fare, np.repeat([1, 2], 30))
    folder, table = path.parent, "from,to,fare\n1,1,2\n1,2,3\n2,2,2\n"
    for rows, error in (
        ("", "fares.csv: no fare from fare zone 2 to fare zone 1"),
        ("2,1,-3\n", "fares.csv: from 2 to 1: negative fare"),
    ):
        (folder / "fares.csv").write_text(table + rows)
        with pytest.raises(ValueError, match=error):
            DemandModel(path)
    (folder / "fares.csv").write_text(table + "2,1,3\n")
    pd.read_csv(folder / "centroids.csv").drop(columns="fare_zone").to_csv(folder / "centroids.csv", index=False)
    with pytest.raises(ValueError, match="centroids.csv: zone fares need a whole number fare_zone for centroid_id 61"):
        check_model(path)
    landuse = pd.read_parquet(folder / "landuse.parquet")
    landuse.assign(fare_zone=landuse.fare_zone + 0.5).to_parquet(folder / "landuse.parquet", index=False)
    with pytest.raises(ValueError, match="landuse.parquet: zone fares need a whole number fare_zone for zone_id 1"):
        DemandModel(path)


def test_other_centroids_have_no_role(demand_model, region, tmp_path):
    def add_generator(table):
        generator = pd.DataFrame({"centroid_id": [500], "lon": [2.0], "lat": [3.0], "pnr": [0], "knr": [0]})
        return pd.concat([generator, table])

    other = scenario_of(region, tmp_path / "scenario", add_generator)
    zones, n = len(other.zone_ids), len(other.centroid_ids)
    assert n == len(demand_model.centroid_ids) + 1 and other.centroid_ids[zones] == 500
    assert other.skims._road_zs.shape == demand_model.skims._road_zs.shape
    np.testing.assert_array_equal(other.station_ids, demand_model.centroid_ids[zones:])  # not the generator
    demand_model.run()
    other.run()

    pd.testing.assert_frame_equal(other.tours, demand_model.tours)
    pd.testing.assert_frame_equal(other.trips, demand_model.trips)
    for period in other.settings.periods:
        matrices = other.trip_matrices(period.name)
        assert list(matrices) == ["car", "transit"]
        np.testing.assert_array_equal(matrices.index, other.centroid_ids)
        for values in matrices.values():
            assert values.shape == (n, n) and not values[zones].any() and not values[:, zones].any()
        only = other.trip_matrices(period.name, classes=["transit"])
        assert list(only) == ["transit"]
        np.testing.assert_array_equal(only["transit"], matrices["transit"])
    with pytest.raises(ValueError, match="unknown period"):
        other.trip_matrices("noon")
    with pytest.raises(ValueError, match="unknown assignment class 'bike'; expected one of car, transit"):
        other.trip_matrices("am1", classes=["bike"])


def test_load_coefficients(demand_model, region, tmp_path):
    demand_model.run()
    before = demand_model.mode_logsums("work")
    folder = shutil.copytree(region.parent / "coefficients", tmp_path / "coefficients")
    data = yaml.safe_load((folder / "departure_mode.yml").read_text())
    data["utility"]["all"]["walk_time"] = -0.2
    (folder / "departure_mode.yml").write_text(yaml.safe_dump(data, sort_keys=False))

    demand_model.load_coefficients(folder)
    assert demand_model.settings.coefficients_folder == folder
    assert demand_model.coefficients["departure_mode"]["utility"]["all"]["walk_time"] == -0.2
    assert not np.array_equal(demand_model.mode_logsums("work"), before)


def test_saved_state_and_warm_start(demand_model, region, tmp_path):
    base = demand_model
    base.run()
    for array in (base.skims._road, base.skims._road_zs, base.skims._road_sz):
        array *= 2  # congested
    ctx = base._context
    ctx.stations.shadow_price[:] = -1.0
    base.save_state(tmp_path / "base" / "state.npz")
    base.skims.save(tmp_path / "base" / "skims")
    with np.load(tmp_path / "base" / "state.npz") as state:  # the lots and candidates by mode, and no skims
        names = {"seed", "zone_id", "station_id", "lot_price_pnr", "candidates_pnr", "candidates_knr"}
        assert set(state.files) == names | {"work", "school"}

    model = DemandModel(region)
    model.skims.load(tmp_path / "base" / "skims")
    model.load_state(tmp_path / "base" / "state.npz")
    for name in ("road", "road_zs", "road_sz", "transit", "transit_zs", "transit_sz", "active"):
        np.testing.assert_array_equal(getattr(model.skims, f"_{name}"), getattr(base.skims, f"_{name}"))
    stations = model._context.stations
    assert stations.candidates.keys() == {"pnr", "knr"}
    for name, candidates in stations.candidates.items():
        np.testing.assert_array_equal(candidates, ctx.stations.candidates[name])
    np.testing.assert_array_equal(stations.shadow_price, ctx.stations.shadow_price)
    np.testing.assert_array_equal(model._context.shadow_prices["school"], ctx.shadow_prices["school"])
    prices = model.shadow_prices
    assert list(prices) == ["usual_location", "category", "zone_id", "shadow_price"]
    school = prices[prices.usual_location == "school"]
    np.testing.assert_array_equal(school.shadow_price, ctx.shadow_prices["school"].reshape(-1))

    def renumber_first(table):
        table.loc[0, "centroid_id"] += 1000  # a station new to the scenario
        return table

    scenario = scenario_of(region, tmp_path / "scenario", renumber_first)
    with pytest.raises(ValueError, match="its stations are not those of this model"):
        scenario.load_state(tmp_path / "base" / "state.npz")

    scenario.load_state(tmp_path / "base" / "state.npz", warm_start=True)
    # the base's prices, and the scenario's own candidates from its free-flow skims
    np.testing.assert_array_equal(scenario._context.stations.candidates["pnr"], ctx.stations.candidates["pnr"])
    np.testing.assert_array_equal(scenario._context.stations.shadow_price, [0, -1, -1, -1])
    assert scenario._context.shadow_prices["school"].max() == ctx.shadow_prices["school"].max()


def test_fixed_long_term_decisions_reproduce_a_run(demand_model, region, tmp_path):
    base = demand_model
    base.run()  # so that the next run starts from shadow prices, as the runs of a feedback loop do
    base.save_state(tmp_path / "state.npz")  # before that run, which reprices the park-and-ride lots as it chooses
    base.run()
    base.write_outputs(tmp_path)

    model = DemandModel(region)
    set_skims(model, SyntheticSupply(region.parent))
    model.load_state(tmp_path / "state.npz")
    model.load_long_term_decisions(tmp_path / "household_choices.parquet", tmp_path / "person_choices.parquet")
    model.run()
    for table in ("tours", "trips", "households", "persons"):
        pd.testing.assert_frame_equal(getattr(model, table), getattr(base, table))


def test_another_seed_takes_no_state_or_long_term_decisions(demand_model, region, tmp_path):
    demand_model.run()
    demand_model.save_state(tmp_path / "base" / "state.npz")
    demand_model.write_outputs(tmp_path / "base")
    folder = shutil.copytree(region.parent, tmp_path / "scenario")
    data = yaml.safe_load((folder / region.name).read_text())
    seed = data["seed"]
    data["seed"] += 1
    (folder / region.name).write_text(yaml.safe_dump(data, sort_keys=False))
    scenario = DemandModel(folder / region.name)
    with pytest.raises(ValueError, match=f"saved with seed {seed}, but the seed of the settings is {seed + 1}"):
        scenario.load_state(tmp_path / "base" / "state.npz", warm_start=True)
    with pytest.raises(ValueError, match=f"household_choices.parquet: written with seed {seed}, but .* is {seed + 1}"):
        scenario.load_long_term_decisions(
            tmp_path / "base" / "household_choices.parquet", tmp_path / "base" / "person_choices.parquet"
        )


def test_settings_fix_the_long_term_decisions(demand_model, region, tmp_path):
    demand_model.run()
    demand_model.write_outputs(tmp_path / "base")

    def fix(table):
        with (tmp_path / "scenario" / region.name).open("a", encoding="utf-8") as settings:
            settings.write("\nlong_term_decisions:\n  households: ../base/household_choices.parquet\n")
            settings.write("  persons: ../base/person_choices.parquet\n")
        return table

    model = scenario_of(region, tmp_path / "scenario", fix)
    pd.testing.assert_frame_equal(model.households, demand_model.households)
    pd.testing.assert_frame_equal(model.persons, demand_model.persons)


@pytest.mark.parametrize(
    ("file", "change", "message"),
    [
        ("household_choices", {"household_id": 999_999}, "household_choices.parquet: this model has no household_id"),
        ("person_choices", None, "person_choices.parquet: no row for person_id"),
        ("person_choices", {"school_zone_id": 999}, "person_choices.parquet: unknown school_zone_id 999"),
        ("household_choices", {"cars": -1}, "household_choices.parquet: cars must be 0 to 3, got -1"),
    ],
    ids=["another_household", "a_person_short", "unknown_zone", "negative_cars"],
)
def test_long_term_decisions_of_another_model(demand_model, tmp_path, file, change, message):
    demand_model.run()
    demand_model.write_outputs(tmp_path)
    table = pd.read_parquet(tmp_path / f"{file}.parquet")
    if change is None:
        table = table.iloc[1:]
    else:
        table.loc[0, list(change)] = list(change.values())
    table.to_parquet(tmp_path / f"{file}.parquet")
    with pytest.raises(ValueError, match=message):
        demand_model.load_long_term_decisions(
            tmp_path / "household_choices.parquet", tmp_path / "person_choices.parquet"
        )


def test_long_term_decisions_of_other_persons(demand_model, tmp_path):
    demand_model.run()
    demand_model.write_outputs(tmp_path)
    persons = pd.read_parquet(tmp_path / "person_choices.parquet")  # in the model's order
    persons.loc[np.argmax(demand_model._context.population.worker == 0), "works_from_home"] = True
    persons.to_parquet(tmp_path / "person_choices.parquet")
    with pytest.raises(ValueError, match="works from home but isn't a worker"):
        demand_model.load_long_term_decisions(
            tmp_path / "household_choices.parquet", tmp_path / "person_choices.parquet"
        )


def test_person_types_without_a_model(demand_model, region):
    types = read_person_types(region)
    persons = demand_model.persons
    np.testing.assert_array_equal(types.index, persons.person_id)
    pd.testing.assert_series_equal(types, persons.set_index("person_id").person_type, check_names=False)


def test_needs_road_skims(region):
    with pytest.raises(ValueError, match="no road skims for early, am1"):
        DemandModel(region).run()


def test_station_modes_need_stations(region, tmp_path):
    with pytest.raises(ValueError, match="centroids.csv: no centroid with pnr = 1, a station of pnr"):
        scenario_of(region, tmp_path / "scenario", lambda table: table.assign(pnr=0))


def test_bike_and_ride(region, tmp_path):
    model = bike_and_ride_model(region, tmp_path / "bike")
    np.testing.assert_array_equal(model.station_ids, model.centroid_ids[len(model.zone_ids) :])
    model.run()
    tours, trips = model.tours, model.trips
    assert model.modes.code["bike_and_ride"] == 21 and len(model.modes) == 8
    ridden = tours["mode"] == "bike_and_ride"
    assert ridden.sum() > 50
    np.testing.assert_array_equal(tours.out_station_id[ridden], tours.ret_station_id[ridden])  # its bike park
    # By bike to the station and back, in the class bike, which no other trip has; by transit from it
    of_ridden = trips[trips["mode"] == "bike_and_ride"]
    assert (of_ridden.groupby("tour_id").size() == 4).all()
    classes = of_ridden.assignment_class.astype(str).to_numpy().reshape(-1, 4)
    np.testing.assert_array_equal(classes, [["bike", "transit", "transit", "bike"]] * ridden.sum())
    assert (trips.assignment_class[trips["mode"] != "bike_and_ride"] != "bike").all()
    for period in model.settings.periods:
        matrices = model.trip_matrices(period.name)
        assert list(matrices) == ["car", "transit", "bike"]
        now = of_ridden[(of_ridden.period == period.name) & (of_ridden.assignment_class == "bike")]
        assert matrices["bike"].sum() == len(now)

    # The state: the lots of both parked modes and the candidates of the three station-access modes, by mode, and the
    # bike distances to the stations
    stations = model._context.stations
    stations.shadow_price[:] = -np.arange(1.0, 1.0 + stations.shadow_price.size).reshape(2, -1)
    model.save_state(tmp_path / "state.npz")
    model.skims.save(tmp_path / "skims")
    with np.load(tmp_path / "state.npz") as state:
        lots = {"lot_price_pnr", "lot_price_bike_and_ride", *(f"candidates_{name}" for name in stations.candidates)}
        assert set(state.files) == lots | {"seed", "zone_id", "station_id", "work", "school"}
        assert stations.candidates.keys() == {"pnr", "knr", "bike_and_ride"}
        np.testing.assert_array_equal(state["lot_price_bike_and_ride"], stations.shadow_price[1])
    again = DemandModel(tmp_path / "bike" / region.name)
    again.skims.load(tmp_path / "skims")
    again.load_state(tmp_path / "state.npz")
    for name in ("bike_zs", "bike_sz", "road", "transit"):
        np.testing.assert_array_equal(getattr(again.skims, f"_{name}"), getattr(model.skims, f"_{name}"))
    np.testing.assert_array_equal(again._context.stations.shadow_price, stations.shadow_price)
    for name, candidates in stations.candidates.items():
        np.testing.assert_array_equal(again._context.stations.candidates[name], candidates)


def test_a_scenario_with_bike_and_ride_warm_starts_from_a_base_without(demand_model, region, tmp_path):
    base = demand_model
    base.run()
    base._context.stations.shadow_price[:] = -1.0
    base.save_state(tmp_path / "base.npz")  # without bike parks
    scenario = bike_and_ride_model(region, tmp_path / "scenario")
    scenario.load_state(tmp_path / "base.npz", warm_start=True)
    stations = scenario._context.stations
    np.testing.assert_array_equal(stations.shadow_price[0], base._context.stations.shadow_price)  # park-and-ride
    assert not stations.shadow_price[1].any()  # bike parks: new
    with pytest.raises(KeyError, match="candidates_bike_and_ride"):  # a full load takes every candidate
        scenario.load_state(tmp_path / "base.npz")


def test_medium_city(tmp_path):
    # The region as the medium city of the benchmarks: three transit groups, three station-access modes and an e-bike
    model = DemandModel(make_region(tmp_path, 100, 20_000, 12, medium_city=True))
    set_skims(model, SyntheticSupply(tmp_path))
    model.run()
    assert len(model.modes) == 11
    tours = model.tours
    assert {"bus", "light_rail", "rail", "kiss_and_ride", "bike_and_ride", "ebike"} <= set(tours["mode"])
    parked = tours[tours["mode"] == "bike_and_ride"]
    np.testing.assert_array_equal(parked.out_station_id, parked.ret_station_id)
    assert list(model.trip_matrices("am2")) == ["car", "transit", "bike"]
