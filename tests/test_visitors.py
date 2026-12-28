import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from region import FILES, SyntheticSupply, set_skims

from simpletour import DemandModel, VisitorModel, check_model, compare, consumer_surplus, estimation

SEATS = {"car_driver": 5, "taxi": 4, "car_passenger": 4}


@pytest.fixture
def visitor_files(region, tmp_path) -> Path:
    """The settings path of the visitors of the test region, three times over for shares to settle"""
    shutil.copytree(FILES / "visitors", tmp_path / "visitors")
    path = tmp_path / "visitors" / "settings.yml"
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    settings["inputs"] = {name: str(region.parent / Path(file).name) for name, file in settings["inputs"].items()}
    path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    file = tmp_path / "visitors" / "coefficients" / "visitors.yml"
    raw = yaml.safe_load(file.read_text(encoding="utf-8"))
    raw["nights"] = {segment: 3 * nights for segment, nights in raw["nights"].items()}
    file.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


def run_visitors(region: Path, path: Path) -> VisitorModel:
    model = VisitorModel(path)
    set_skims(model, SyntheticSupply(region.parent))
    model.run()
    return model


def edit(path: Path, change) -> None:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(raw)
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")


@pytest.fixture
def visitors(region, visitor_files) -> VisitorModel:
    return run_visitors(region, visitor_files)


def test_parties_match_totals_and_composition(visitors, visitor_files):
    parties = visitors.parties
    persons = parties.groupby("segment").party_size.sum()
    assert persons["leisure"] == pytest.approx(2_700_000 / 365, rel=0.02)
    assert persons["business"] == pytest.approx(900_000 / 365, rel=0.03)
    assert persons["cruise"] == pytest.approx(300, abs=2)
    leisure = parties[parties.segment == "leisure"]
    share = leisure.groupby("party_type").party_size.sum() / persons["leisure"]
    assert share.to_dict() == pytest.approx({"alone": 0.2, "couple": 0.4, "family": 0.4}, abs=0.02)

    landuse = visitors._context.landuse
    columns = {"hotel": "emp_service", "rental": "emp_retail", "private": "households"}
    for lodging, column in columns.items():
        zones = parties.zone_id[parties.lodging == lodging]
        assert len(zones) and (landuse.column(column)[landuse.index(zones.to_numpy())] > 0).all()
    assert persons["air_day"] == pytest.approx(600, abs=1)
    assert parties.party_id.is_unique
    pd.testing.assert_frame_equal(VisitorModel(visitor_files).parties, parties.drop(columns="cars"))


def test_cars_count_vehicles_and_other_modes_persons(visitors):
    trips = visitors.trips
    seats = trips["mode"].map(SEATS).astype(float)
    assigned = trips.assignment_class.notna()
    expected = np.ceil(trips.party_size / seats).where(assigned & seats.notna(), 0)
    np.testing.assert_array_equal(trips.vehicles, expected)
    midday = trips[trips.period == "midday"]
    matrices = dict(visitors.trip_matrices("midday", ["car", "transit", "truck"]).items())
    assert matrices["car"].sum() == midday.vehicles[midday.assignment_class == "car"].sum()
    assert matrices["transit"].sum() == midday.party_size[midday.assignment_class == "transit"].sum()
    assert not matrices["truck"].any()
    summary = visitors.summary()
    assert summary.trips.sum() == trips.party_size.sum()
    assert summary.vehicle_km.sum() > 0


def test_gateway_trips_follow_the_shares(visitors):
    parties, trips = visitors.parties, visitors.trips
    for leg in ("arrival", "departure"):
        for segment, stay in (("leisure", 4), ("business", 2)):
            found = parties[f"{leg}_gateway"][parties.segment == segment]
            assert (found == "airport").mean() == pytest.approx(0.9 / stay, abs=0.02)
            assert (found == "station").mean() == pytest.approx(0.1 / stay, abs=0.01)
        own = trips[trips.purpose == leg]
        assert len(own) == parties[f"{leg}_gateway"].notna().sum()
        gateway_zone = own.gateway.map({"airport": 1, "station": 30}).astype(int)
        lodging_zone = own.party_id.map(parties.set_index("party_id").zone_id)
        origin, destination = (gateway_zone, lodging_zone) if leg == "arrival" else (lodging_zone, gateway_zone)
        np.testing.assert_array_equal(own.origin_id, origin)
        np.testing.assert_array_equal(own.destination_id, destination)
    airport = trips[(trips.purpose == "arrival") & (trips.gateway == "airport")]
    assert set(airport.hour) == {9, 14, 20}
    assert set(airport["mode"]) <= {"car_driver", "taxi", "walk_transit"}


def test_hired_cars_are_driven_at_the_gateway(visitors):
    trips = visitors.trips.join(visitors.parties.set_index("party_id").cars, on="party_id")
    own = trips[trips.gateway == "airport"]
    driver = own["mode"] == "car_driver"
    hired = (own.segment == "leisure") & (own.cars == 1)
    assert hired.any() and ((own.segment == "leisure") & (own.cars == 0)).any()
    assert ((own.segment == "business") & (own.cars == 1)).any()
    np.testing.assert_array_equal(driver, hired)
    air = trips[trips.segment == "air_day"]
    assert set(air.cars) == {0, 1}
    np.testing.assert_array_equal(air["mode"] == "car_driver", air.cars == 1)


def test_car_driver_targets_of_a_gateway_move_the_hire_cars(visitors, tmp_path):
    path = tmp_path / "targets.yml"
    targets = {"gateway_trips": {"airport": {"departure": {"persons": {"car_driver": 1000.0}}}}}
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    found = visitors.calibrate(path, max_iterations=0).initial[0]
    targets["gateway_trips"]["airport"]["departure"]["persons"]["car_driver"] = float(0.75 * found)
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    constants = dict(visitors._visitors.gateways["airport"]["modes"])
    report = visitors.calibrate(path, max_iterations=20)
    assert report.final[0] == pytest.approx(report.target[0], rel=0.01)
    assert visitors._visitors.gateways["airport"]["modes"] == constants
    shares = report[report.measure == "car_share"].set_index("purpose")
    assert shares.final["leisure"] < 0.8 * shares.initial["leisure"]
    assert shares.final[["business", "air_day"]].tolist() == pytest.approx(
        shares.initial[["business", "air_day"]].tolist(), abs=0.01
    )
    # Of every party, of those of gateway_car segments and of a group that holds some of them
    for cars in (
        {1: 0.4},
        {"by": "gateway_car", "values": {1: {1: 0.4}}},
        {"by": "party_type", "values": {0: {1: 0.4}}},
    ):
        path.write_text(yaml.safe_dump(targets | {"car_ownership": cars}), encoding="utf-8")
        with pytest.raises(ValueError, match="fight each other"):
            visitors.calibrate(path)
    trips = visitors.trips
    made = trips[(trips.purpose == "departure") & (trips.gateway == "airport") & (trips["mode"] == "car_driver")]
    day = trips[(trips.segment == "air_day") & (trips["mode"] == "car_driver")].groupby("tour_id").last()
    assert made.party_size.sum() + day.party_size.sum() == pytest.approx(report.target[0], rel=0.06)


def test_car_targets_count_the_cars_of_those_who_travel(region, visitor_files, tmp_path):
    file = visitor_files.parent / "coefficients" / "car_ownership.yml"
    edit(file, lambda raw: raw["household_columns"].update(arriving=[0.0, 1.5, 0.0, 0.0]))
    model = run_visitors(region, visitor_files)
    path = tmp_path / "targets.yml"
    targets = {"gateway_trips": {"airport": {"arrival": {"persons": {"car_driver": 1000.0}}}}}
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    found = model.calibrate(path, max_iterations=0).initial[0]
    targets["gateway_trips"]["airport"]["arrival"]["persons"]["car_driver"] = float(0.75 * found)
    # Who else has a car moves the trips of day visitors at the gateway, so the cars of the others, and so the shares
    targets["car_ownership"] = {"by": "gateway_car", "values": {0: {1: 0.9}}}
    targets["mode_shares"] = {"leisure": {"car_driver": 0.25}}
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    report = model.calibrate(path, max_iterations=20)
    trips = model.trips
    made = trips[(trips.purpose == "arrival") & (trips.gateway == "airport") & (trips["mode"] == "car_driver")]
    day = trips[(trips.segment == "air_day") & (trips["mode"] == "car_driver")].groupby("tour_id").first()
    goal = targets["gateway_trips"]["airport"]["arrival"]["persons"]["car_driver"]
    assert made.party_size.sum() + day.party_size.sum() == pytest.approx(goal, rel=0.06)
    # Neither the choices nor the gateways are left to move
    again = model.calibrate(path, max_iterations=0)
    again = again[again.measure != "car_share"]
    np.testing.assert_allclose(again.initial, again.target, rtol=0.01)
    history = report.attrs["history"]  # of every calibration of the choices
    np.testing.assert_allclose(history.iloc[:, -1], report.final[history.index], rtol=0.01)


def test_car_only_gateway_takes_every_party_with_a_car(region, visitor_files):
    file = visitor_files.parent / "coefficients" / "visitors.yml"
    road = {"zone": 30, "arrivals": 0.3, "modes": {"car_driver": 0.0}}
    edit(file, lambda raw: raw["gateways"].update(road=road))
    model = run_visitors(region, visitor_files)
    parties, trips = model.parties, model.trips
    at = parties[parties.arrival_gateway == "road"]
    assert set(at.cars[at.segment == "business"]) == {0, 1}  # of gateway_car false
    made = trips[(trips.purpose == "arrival") & (trips.gateway == "road")]
    assert set(made.party_id) == set(at.party_id[at.cars == 1]) and (made["mode"] == "car_driver").all()


def test_car_driver_modes_of_a_gateway_split_by_their_constants(region, visitor_files, tmp_path):
    folder = visitor_files.parent / "coefficients"
    rental = {"kind": "car_driver", "code": 11, "nest": "car", "assignment": "car"}
    edit(visitor_files, lambda raw: raw["modes"].update(rental=rental))
    edit(folder / "departure_mode.yml", lambda raw: raw["constants"]["all"].update(rental=[-40.0, -1.0, -1.0]))
    edit(folder / "visitors.yml", lambda raw: raw["gateways"]["airport"]["modes"].update(rental=0.0))
    model = run_visitors(region, visitor_files)
    arrivals = model.trips[(model.trips.purpose == "arrival") & (model.trips.gateway == "airport")]
    persons = arrivals.groupby("mode", observed=False).party_size.sum()
    wanted = {"car_driver": float(0.6 * persons["car_driver"]), "rental": float(1.4 * persons["rental"])}
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump({"gateway_trips": {"airport": {"arrival": {"persons": wanted}}}}), encoding="utf-8")
    report = model.calibrate(path, max_iterations=20)
    np.testing.assert_allclose(report.final[:2], report.target[:2], rtol=0.02)


def test_car_targets_need_categories_of_gateway_car(region, visitor_files, tmp_path):
    file = visitor_files.parent / "coefficients" / "car_ownership.yml"
    edit(file, lambda raw: raw["household_columns"].update(gateway_car=[0.0, 0.0, 0.0, 0.0]))
    model = run_visitors(region, visitor_files)
    path = tmp_path / "targets.yml"
    targets = {
        "gateway_trips": {"airport": {"departure": {"persons": 500}}},
        "car_ownership": {"by": "gateway_car", "values": {0: {1: 0.4}}},
    }
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    shares = model._visitors.gateways["airport"]["departures"]
    with pytest.raises(ValueError, match="need categories"):
        model.calibrate(path)
    assert model._visitors.gateways["airport"]["departures"] == shares  # nothing has moved


def test_empty_running_adds_the_reverse_trips(region, visitor_files, visitors):
    file = visitor_files.parent / "coefficients" / "visitors.yml"
    file.write_text(file.read_text(encoding="utf-8") + "empty_running: {taxi: 0.4}\n", encoding="utf-8")
    other = VisitorModel(visitor_files)
    set_skims(other, SyntheticSupply(region.parent))
    other.run()
    pd.testing.assert_frame_equal(other.trips, visitors.trips)
    taxi = other.trips[(other.trips["mode"] == "taxi") & (other.trips.period == "midday")]
    back = np.zeros((len(other.centroid_ids),) * 2)
    index = pd.Index(other.centroid_ids)
    np.add.at(back, (index.get_indexer(taxi.destination_id), index.get_indexer(taxi.origin_id)), 0.4 * taxi.vehicles)
    assert back.sum() > 0
    matrices = [dict(model.trip_matrices("midday").items())["car"] for model in (other, visitors)]
    np.testing.assert_allclose(matrices[0] - matrices[1], back)
    summary, loaded = other.summary(), visitors.summary()
    np.testing.assert_allclose(summary.vehicle_km, loaded.vehicle_km)
    assert loaded.empty_vehicle_km.sum() == 0
    assert (summary.empty_vehicle_km[summary["mode"] != "taxi"] == 0).all()
    by_taxi = summary[summary["mode"] == "taxi"]
    assert by_taxi.empty_vehicle_km.sum() == pytest.approx(0.4 * by_taxi.vehicle_km.sum(), rel=0.05)
    change = compare(visitors, other, by=()).empty_vehicle_km_change[0]
    assert change == pytest.approx(summary.empty_vehicle_km.sum())
    assert "empty_vehicle_km" in set(other.elasticities(["car_cost"]).measure)


def test_day_visitors_come_and_go_at_their_gateway(visitors):
    parties, tours, trips = visitors.parties, visitors.tours, visitors.trips
    for name, zone in (("cruise", 2), ("air_day", 1)):
        day = parties[parties.segment == name]
        assert len(day) and (day.zone_id == zone).all()
        assert day.arrival_gateway.isna().all() and day.departure_gateway.isna().all()
        own = trips[trips.segment == name]
        assert len(own) and (own.tour_id > 0).all()
        legs = own.groupby("tour_id")[["origin_id", "destination_id"]]
        assert (legs.first().origin_id == zone).all() and (legs.last().destination_id == zone).all()

    air = tours[tours.segment == "air_day"]
    assert air.party_id.is_unique and set(air.party_id) == set(parties.party_id[parties.segment == "air_day"])
    assert (air.purpose == "business").mean() == pytest.approx(0.8, abs=0.05)
    assert set(air.purpose) == {"business", "leisure"}
    # Cruise passengers go through tour frequency: some stay aboard
    assert tours.party_id[tours.segment == "cruise"].nunique() < (parties.segment == "cruise").sum()

    assert (parties.cars[parties.segment == "cruise"] == 0).all()
    assert "car_driver" not in set(trips["mode"][trips.segment == "cruise"])
    assert "car_driver" in set(trips["mode"][trips.segment == "air_day"])


def test_shares_the_skims_of_the_residents(region, visitor_files, visitors):
    residents = DemandModel(region)
    set_skims(residents, SyntheticSupply(region.parent))
    shared = VisitorModel(visitor_files, skims=residents.skims)
    shared.run()
    pd.testing.assert_frame_equal(shared.trips, visitors.trips)


def test_calibration_meets_the_targets(region, visitor_files, visitors, tmp_path):
    zones = [int(z) for z in visitors.zone_ids[[0, 10]]]  # the airport's zone and another
    targets = {
        "visitor_totals": {"leisure": 9000, "business": {"person_nights": 750_000}, "cruise": 400},
        "visitor_counts": {"persons": {zones[0]: 900, zones[1]: 120}},
        "tour_rates": {"leisure": 0.35},
        "mode_shares": {"leisure": {"car_driver": 0.25, "walk": 0.2}},
        "car_ownership": {"by": "gateway_car", "values": {0: {1: 0.4}}},
        "gateway_trips": {
            "airport": {
                "arrival": {"persons": 2400},
                "departure": {"persons": {"car_driver": 900, "taxi": 1000, "walk_transit": 300}},
            }
        },
    }
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    report = visitors.calibrate(path, max_iterations=20)
    assert report.attrs["history"].index.isin(report.index).all()
    report = report[report.measure != "car_share"]
    np.testing.assert_allclose(report.final, report.target, rtol=0.02)

    parties, tours, trips = visitors.parties, visitors.tours, visitors.trips
    persons = parties.groupby("segment").party_size.sum()
    assert persons["leisure"] == pytest.approx(9000, rel=0.02)
    assert persons["cruise"] == pytest.approx(400, abs=2)
    counted = parties[parties.segment.isin(["leisure", "business"])].groupby("zone_id").party_size.sum()
    assert counted[zones[0]] == pytest.approx(900, abs=5) and counted[zones[1]] == pytest.approx(120, abs=5)
    # Person-weighted, as simulated; of those who don't pick up a car at a gateway
    others = parties[parties.segment != "leisure"]
    assert others.party_size[others.cars == 1].sum() / others.party_size.sum() == pytest.approx(0.4, abs=0.005)
    leisure = tours[tours.purpose == "leisure"].party_size.sum()
    assert leisure / parties.party_size.sum() == pytest.approx(0.35, rel=0.02)
    arrivals = trips[(trips.purpose == "arrival") & (trips.gateway == "airport")]
    day = trips[trips.segment == "air_day"].groupby("tour_id").first()
    assert arrivals.party_size.sum() + day.party_size.sum() == pytest.approx(2400, rel=0.05)

    visitors.write_coefficients(tmp_path / "calibrated")
    other = VisitorModel(visitor_files)
    set_skims(other, SyntheticSupply(region.parent))
    other.load_coefficients(tmp_path / "calibrated")
    other.run()
    pd.testing.assert_frame_equal(other.trips, trips)


def test_calibration_of_hours_is_of_the_model_that_runs(visitors, tmp_path):
    targets = {"departure_hours": {"leisure": {10: 0.2, 17: 0.1}}, "return_hours": {"leisure": {16: 0.25}}}
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    report = visitors.calibrate(path, max_iterations=20)
    np.testing.assert_allclose(report.final, report.target, rtol=0.01)
    # The expected values of the calibrated parties, weighted by their persons, are those of the report
    again = visitors.calibrate(path, max_iterations=0)
    np.testing.assert_allclose(again.initial, report.final, rtol=1e-6)
    tours = visitors.tours[visitors.tours.purpose == "leisure"]
    for hour, share in ((10, 0.2), (17, 0.1)):
        assert tours.party_size[tours.out_hour == hour].sum() / tours.party_size.sum() == pytest.approx(share, abs=0.02)


def test_persons_and_vehicles_of_a_gateway_together(visitors, tmp_path):
    path = tmp_path / "targets.yml"
    airport = {"arrival": {"persons": 3000, "vehicles": 1900}}
    path.write_text(yaml.safe_dump({"gateway_trips": {"airport": airport}}), encoding="utf-8")
    found = visitors.calibrate(path, max_iterations=0).initial
    airport["arrival"] = {"persons": float(1.2 * found[0]), "vehicles": float(1.2 * found[1])}  # consistent with each
    path.write_text(yaml.safe_dump({"gateway_trips": {"airport": airport}}), encoding="utf-8")
    report = visitors.calibrate(path)
    report = report[report.measure != "car_share"]
    np.testing.assert_allclose(report.final, report.target, rtol=0.01)


def test_unassigned_modes_have_no_vehicles_to_calibrate(visitors, tmp_path):
    path = tmp_path / "targets.yml"
    targets = {"gateway_trips": {"station": {"arrival": {"vehicles": {"car_passenger": 50}}}}}
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    with pytest.raises(ValueError, match="no such trips"):
        visitors.calibrate(path)


def test_gateway_shares_are_cumulative_over_stays(visitors, tmp_path):
    for gateway in visitors._visitors.gateways.values():
        gateway["arrivals"] *= 3  # past the 2 nights of business, whose parties all arrive
    visitors._new_parties()
    path = tmp_path / "targets.yml"
    path.write_text("gateway_trips: {station: {arrival: {persons: 1}}}\n", encoding="utf-8")
    expected = visitors.calibrate(path, max_iterations=0).initial[0]
    trips = visitors.trips[(visitors.trips.purpose == "arrival") & (visitors.trips.gateway == "station")]
    assert expected == pytest.approx(trips.party_size.sum(), rel=0.1)


def test_out_of_home_is_refused(visitor_files):
    (visitor_files.parent / "coefficients" / "out_of_home.yml").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="out_of_home.yml"):
        VisitorModel(visitor_files)


def test_resident_tools_count_visitors_persons(region, visitor_files, visitors):
    assert check_model(visitor_files).empty
    logsums, parties = visitors.person_logsums(), visitors.parties
    of_day = parties.segment == "air_day"
    np.testing.assert_allclose(logsums[["business_tours", "leisure_tours"]][of_day].sum(axis=1), 1)  # one tour each
    assert not logsums[["shopping_tours", "dining_tours"]][of_day].any(axis=None)
    surplus = consumer_surplus(visitors, visitors, by=())
    columns = [f"{purpose}_tours" for purpose in visitors.settings.purposes]
    assert surplus.tours_base[0] == pytest.approx(logsums[columns].sum().sum())
    assert surplus.tours_base[0] == pytest.approx((visitors.tours.party_size).sum(), rel=0.05)

    residents = DemandModel(region)
    set_skims(residents, SyntheticSupply(region.parent))
    residents.skims._ratio = 0.3
    with pytest.raises(ValueError, match="intrazonal ratio"):
        VisitorModel(visitor_files, skims=residents.skims)
    with pytest.raises(ValueError, match="car_vot1"):
        visitors.trip_matrices("midday", ["car_vot1"])


def test_tours_that_end_at_a_gateway_are_from_the_lodging(visitors):
    trips = pd.DataFrame(
        {
            "party_id": 1,
            "purpose": ["gateway", "dining", "lodging", "leisure", "gateway"],
            "destination_id": [5, 6, 5, 7, 1],
            "mode": "taxi",
            "hour": [8, 12, 14, 16, 19],
        }
    )
    tours = estimation.visitor_tours(visitors, trips)
    assert tours.purpose.tolist() == ["dining", "leisure"]
    assert tours[["destination_id", "out_hour", "ret_hour"]].to_numpy().tolist() == [[6, 12, 14], [7, 16, 19]]


def test_value_of_time_sets_the_cost_coefficient(visitor_files):
    file = visitor_files.parent / "coefficients" / "visitors.yml"
    file.write_text(file.read_text(encoding="utf-8") + "value_of_time: 30\n", encoding="utf-8")
    departure = VisitorModel(visitor_files)._context.coefficients.departure_mode
    np.testing.assert_allclose(departure.cost_by_band, -0.03 * 60 / 30)


def survey_tables(model: VisitorModel) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The parties and trips of a run as the tables of a visitor survey"""
    parties = model.parties.rename(columns={"zone_id": "home_zone_id", "cars": "car"})
    trips = model.trips
    purpose = trips.dest_purpose.astype(str).where(trips.tour_id > 0, "gateway")
    order = np.select([trips.purpose == "arrival", trips.purpose == "departure"], [0, 2], 1)
    trips = trips.assign(purpose=purpose, order=order).sort_values(["party_id", "order"], kind="stable")
    return parties, trips[["party_id", "purpose", "destination_id", "mode", "hour"]]


def test_survey_trips_chain_into_tours(visitors):
    tours = estimation.visitor_tours(visitors, survey_tables(visitors)[1])
    made = visitors.tours
    assert len(tours) == len(made)
    columns = ["party_id", "purpose", "destination_id", "mode", "out_hour", "ret_hour"]
    # Parties of one tour of two trips: without stops, which the priority of the purposes could count as primary
    trips = visitors.trips[visitors.trips.tour_id > 0].groupby("party_id").tour_id.agg(["nunique", "size"])
    plain = trips.index[(trips["nunique"] == 1) & (trips["size"] == 2)]
    found, expected = (t[t.party_id.isin(plain)][columns].reset_index(drop=True) for t in (tours, made))
    assert len(found) > 100
    pd.testing.assert_frame_equal(found, expected, check_dtype=False, check_categorical=False)


def test_estimation_recovers_the_generating_coefficients(visitors):
    pytest.importorskip("biogeme")
    parties = survey_tables(visitors)[0]
    survey = estimation.visitor_survey(visitors, parties, visitors.tours)
    assert estimation.check_likelihood(estimation.tour_frequency(survey, "leisure")) < 1e-4
    assert estimation.check_likelihood(estimation.mode_choice(survey)) < 1e-4

    # Day visitors with a car are its drivers in the model: a tour by another mode tells the hours, not the mode
    tours = visitors.tours
    air = tours.party_id.isin(parties.party_id[(parties.segment == "air_day") & (parties.car == 1)])
    other = tours.assign(mode=tours["mode"].where(~air, "taxi"))
    other = estimation.visitor_survey(visitors, parties, other)
    assert estimation.mode_choice(other).dropped["a day visitor with a car not as its driver"] == air.sum()
    assert estimation.departure_time(other, "business").dropped["a mode that the model doesn't offer"] == 0

    coefficients = visitors._context.coefficients.car_ownership
    constant = coefficients["terms"]["constant"]
    size = coefficients["household_columns"]["party_size"]["value"]
    generating = [constant[1], size[1]]
    constant[1], size[1] = constant[1] + 0.5, size[1] - 0.2  # perturb what is to be recovered
    data = estimation.car_ownership(survey)
    assert estimation.check_likelihood(data) < 1e-4
    spec = estimation.Spec(data)
    betas = spec.beta("constant_1", constant[1]), spec.beta("size_1", size[1])
    spec.set("terms.constant", [0.0, betas[0], -40.0, -40.0])
    spec.set("household_columns.party_size", [0.0, betas[1], 0.0, 0.0])
    result = estimation.estimate(data, spec)
    assert result.converged
    estimates = result.estimates.loc[["constant_1", "size_1"]]
    errors = (estimates["value"] - generating) / estimates["robust_std_err"]
    assert (errors.abs() < 3).all(), errors
