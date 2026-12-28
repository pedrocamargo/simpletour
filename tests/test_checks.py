import shutil

import pandas as pd
import pytest
import yaml
from region import price_parking
from test_settings import TWO_TYPES, edit, medium_city, rename_work

from simpletour import check_model

# escort tours of preschool children at -5, and 5 candidate lots of 3
REGION = {
    ("tour_frequency.yml", "escort.person_type.preschool"),
    ("settings.yml", "modes.pnr.candidates"),
}


def warned(settings):
    warnings = check_model(settings)
    return set(zip(warnings["file"], warnings["key"], strict=True))


def city(folder):
    """The settings of the folder's region as the medium city of test_modes, every station serving its three
    station-access modes: 3 park-and-ride lots, and 4 kiss-and-ride stations and bike-and-ride lots"""
    medium_city(folder)
    path = folder / "centroids.csv"
    stations = pd.read_csv(path).rename(columns={"pnr": "park_and_ride", "knr": "kiss_and_ride"})
    stations.assign(bike_and_ride=1, bike_spaces=10).to_csv(path, index=False)
    return folder / "settings.yml"


@pytest.fixture
def folder(region, tmp_path):
    return shutil.copytree(region.parent, tmp_path / "region")


def test_warnings_of_the_test_region(region):
    assert warned(region) == REGION


def test_implausible_values_are_warned_of(folder):
    changes = {
        ("departure_mode.yml", "utility.work.car_time"): 0.01,
        ("departure_mode.yml", "utility.work.transit_wait"): -0.2,  # 8 times the time in vehicle
        ("departure_mode.yml", "constants.escort.walk_transit"): [-12.0, -2.5, -3.5],
        ("school_location.yml", "levels.primary.logsum"): 1.2,
        ("school_location.yml", "levels.primary.size_scale"): 1.5,
        ("tour_destination.yml", "social.size.households"): -0.1,
        ("tour_destination.yml", "shopping.distance"): {"linear": 0.05, "log": -0.35},
        ("tour_frequency.yml", "social.tours_so_far"): 0.2,
        ("work_location.yml", "work_from_home.commute_logsum"): 0.1,
        ("stops.yml", "location.impedance.walk"): 0.0,
    }
    edit(folder / "coefficients" / "tour_destination.yml", ["social", "size_form"], "separate")
    for (file, key), value in changes.items():
        edit(folder / "coefficients" / file, key.split("."), value)
    edit(folder / "coefficients" / "departure_mode.yml", ["nesting", "work"], {"lot_scale": 0.05})
    small_scale = {("departure_mode.yml", "nesting.work.lot_scale")}
    assert warned(folder / "settings.yml") == REGION | set(changes) | small_scale


def test_money_terms_are_warned_of(folder):
    edit(folder / "settings.yml", ["population", "income_bands"], [52_000, 104_000])
    path = folder / "coefficients" / "departure_mode.yml"
    elasticities = {"cost_income_elasticity": 1.2, "income_reference": 50_000}
    elasticities |= {"cost_distance_elasticity": 1.0, "cost_distance_reference": 10.0}
    for key, value in elasticities.items():
        edit(path, ["utility", "work", key], value)
    edit(path, ["utility", "shopping"], {"cost": [-0.3, -0.2, 0.01], "log_cost": -0.5})
    edit(path, ["utility", "social"], {"cost": [-0.3, -0.2, -0.1], "log_cost": 0.15})
    warnings = check_model(folder / "settings.yml")
    found = warnings[warnings.file == "departure_mode.yml"].set_index("key").message.to_dict()
    assert set(found) == {
        "utility.work.cost_income_elasticity",
        "utility.work.cost_distance_elasticity",
        "utility.shopping.cost",
        "utility.social.log_cost",
        "utility.social.cost",
    }
    assert found["utility.shopping.cost"] == "a higher cost makes a mode more attractive in income band 3"
    assert found["utility.social.cost"].endswith("in income band 3")  # -0.1 + 0.15 is above 0


def test_distance_and_time_terms_that_make_farther_zones_more_attractive_are_warned_of(folder):
    path = folder / "coefficients" / "tour_destination.yml"
    spline = {"form": "spline", "knots": [2.0, 10.0]}
    edit(path, ["escort", "distance"], spline | {"values": [-0.5, -0.1, 0.0]})  # flat beyond 10 km: a cap
    edit(path, ["shopping", "distance"], spline | {"values": [-0.5, -0.1, 0.02]})
    edit(path, ["social", "distance"], {"linear": 0.05, "log": -0.35})
    edit(path, ["social", "time"], 0.01)
    segments = {
        0: {"time": {"form": "log", "value": -0.2}},
        1: {"distance": {"form": "bands", "edges": [5.0], "values": [0.0, 0.5]}},
        2: {"distance": 0.0},  # and no time term
    }
    edit(path, ["personal_business", "segments"], {"by": "car_sufficiency", "values": segments})
    warnings = check_model(folder / "settings.yml")
    found = warnings[warnings.file == "tour_destination.yml"].set_index("key").message.to_dict()
    assert found == {
        "shopping.distance": "farther zones are more attractive beyond 10 km",
        "social.distance": "farther zones are more attractive beyond 6 km",
        "social.time": "farther zones are more attractive at every road time up to 90 min",
        "personal_business.segments.values.1.distance": "farther zones are more attractive from 4.9 to 5 km",
        "personal_business.segments.values.2.distance": "no distance term: distance acts only through the logsum",
    }


def test_terms_of_any_form_are_checked_as_linear_ones(folder):
    def spline(*values):
        return {"form": "spline", "knots": [1.0], "values": list(values)}

    def bands(*values):
        return {"form": "bands", "edges": [1.0], "values": list(values)}

    changes = {
        ("tour_frequency.yml", "social.tours_so_far"): spline(-0.5, 0.5),
        ("tour_frequency.yml", "social.accessibility"): bands(0.5, 0.0),
        ("work_location.yml", "work_from_home.commute_logsum"): bands(0.0, 0.5),
        ("stops.yml", "location.impedance.car"): spline(-0.1, 0.05),
        ("stops.yml", "location.impedance.walk"): {"linear": 0.05, "log": 0.0},
    }
    for (file, key), value in changes.items():
        edit(folder / "coefficients" / file, key.split("."), value)
    warnings = check_model(folder / "settings.yml")
    found = warnings.set_index(["file", "key"]).message.to_dict()
    assert set(found) == REGION | set(changes)
    message = found["stops.yml", "location.impedance.car"]
    assert message == "longer detours of car tours are more attractive beyond 1 min"
    plausible = {"social.tours_so_far": spline(-0.5, -0.1), "social.accessibility": bands(0.0, 0.5)}
    for key, value in plausible.items():
        edit(folder / "coefficients" / "tour_frequency.yml", key.split("."), value)
    assert not {("tour_frequency.yml", key) for key in plausible} & warned(folder / "settings.yml")


def test_checks_follow_the_purposes_and_person_types_of_the_settings(folder):
    rename_work(folder)  # its tours still go to the usual work zone, whose choice is checked
    edit(folder / "settings.yml", ["population", "person_types"], TWO_TYPES)
    edit(folder / "coefficients" / "work_location.yml", ["work_from_home", "commute_logsum"], 0.1)
    edit(folder / "coefficients" / "tour_frequency.yml", ["escort", "person_type", "child"], -5.0)
    expected = {  # not escort.person_type.preschool: preschool is not a type of the model
        ("settings.yml", "modes.pnr.candidates"),
        ("work_location.yml", "work_from_home.commute_logsum"),
        ("tour_frequency.yml", "escort.person_type.child"),
    }
    assert warned(folder / "settings.yml") == expected


def test_checks_follow_the_kinds_of_the_modes(folder):
    settings = city(folder)
    path = folder / "coefficients" / "departure_mode.yml"
    edit(path, ["utility", "all", "bike_time"], 0.0)  # of the bike, the e-bike and the bike leg of bike-and-ride
    # Without a car: bike-and-ride needs none, park-and-ride can't be chosen
    edit(path, ["constants", "escort"], {"bike_and_ride": [-12.0, 0.0, 0.0], "park_and_ride": [-12.0, 0.0, 0.0]})
    edit(folder / "coefficients" / "stops.yml", ["location", "impedance", "transit"], 0.0)  # bus and rail tours stop
    edit(settings, ["transit_groups", "ferry"], {})  # no mode takes its skims
    warnings = check_model(settings)
    purposes = ("work", "education", "escort", "shopping", "personal_business", "social")
    assert set(zip(warnings["file"], warnings["key"], strict=True)) == {
        ("tour_frequency.yml", "escort.person_type.preschool"),
        ("settings.yml", "modes.park_and_ride.candidates"),  # 5 of the 3 lots
        *(("departure_mode.yml", f"utility.{purpose}.bike_time") for purpose in purposes),
        ("departure_mode.yml", "constants.escort.bike_and_ride"),
        ("stops.yml", "location.impedance.transit"),
        ("settings.yml", "transit_groups"),
    }
    rows = dict(zip(warnings["key"], warnings["value"].astype(str) + ": " + warnings["message"], strict=True))
    assert rows["utility.work.bike_time"] == "0.0: time doesn't affect the choice of bike_and_ride, bike, ebike"
    assert rows["modes.park_and_ride.candidates"].startswith("5: more than the 3 park-and-ride lots")
    assert rows["transit_groups"].startswith("ferry: no mode takes its skims")


def test_parking_warnings(folder):
    price_parking(folder)
    assert warned(folder / "settings.yml") == REGION
    path = folder / "landuse.parquet"
    land = pd.read_parquet(path)
    land.loc[land.parking_rate.idxmax(), "parking_cap"] = 0.01  # below an hour's rate
    land.to_parquet(path, index=False)
    edit(folder / "coefficients" / "departure_mode.yml", ["utility", "work", "parking_share"], 0.5)
    cap, free = ("settings.yml", "skims.parking_cap_column"), ("settings.yml", "skims.free_parking_column")
    assert warned(folder / "settings.yml") == REGION | {cap, free}
    rename_work(folder)
    edit(folder / "settings.yml", ["purposes", "job", "usual_location"], None)
    path = folder / "coefficients" / "tour_destination.yml"
    edit(path, ["job"], yaml.safe_load(path.read_text())["shopping"])
    warnings = check_model(folder / "settings.yml")
    assert "nobody parks free" in warnings.set_index("key").message["skims.free_parking_column"]


def test_a_station_access_mode_without_stations_is_an_error(folder):
    settings = city(folder)
    path = folder / "centroids.csv"
    pd.read_csv(path).assign(bike_and_ride=0).to_csv(path, index=False)
    with pytest.raises(ValueError, match="no centroid with bike_and_ride = 1, a station of bike_and_ride"):
        check_model(settings)


def test_a_misspelt_key_is_an_error(folder):
    edit(folder / "coefficients" / "departure_mode.yml", ["utility", "all", "cots"], -0.25)
    with pytest.raises(ValueError, match="departure_mode.yml: utility.all: unknown key 'cots'"):
        check_model(folder / "settings.yml")
