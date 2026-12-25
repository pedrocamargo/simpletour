import shutil

import pytest
from test_settings import TWO_TYPES, edit, rename_work

from simpletour import check_model

# escort tours of preschool children at -5, and 5 candidate lots of 3
REGION = {
    ("tour_frequency.yml", "escort.person_type.preschool"),
    ("settings.yml", "transit_access.pnr_candidates"),
}


def warned(settings):
    warnings = check_model(settings)
    return set(zip(warnings["file"], warnings["key"], strict=True))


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
        ("tour_destination.yml", "shopping.distance"): {"linear": 0.05, "log": -0.35},
        ("tour_frequency.yml", "social.tours_so_far"): 0.2,
        ("work_location.yml", "work_from_home.commute_logsum"): 0.1,
        ("detours.yml", "location.impedance.walk"): 0.0,
    }
    for (file, key), value in changes.items():
        edit(folder / "coefficients" / file, key.split("."), value)
    edit(folder / "coefficients" / "departure_mode.yml", ["nesting", "work"], {"lot_scale": 0.05})
    small_scale = {("departure_mode.yml", "nesting.work.lot_scale")}
    assert warned(folder / "settings.yml") == REGION | set(changes) | small_scale


def test_checks_follow_the_purposes_and_person_types_of_the_settings(folder):
    rename_work(folder)  # its tours still go to the usual work zone, whose choice is checked
    edit(folder / "settings.yml", ["population", "person_types"], TWO_TYPES)
    edit(folder / "coefficients" / "work_location.yml", ["work_from_home", "commute_logsum"], 0.1)
    edit(folder / "coefficients" / "tour_frequency.yml", ["escort", "person_type", "child"], -5.0)
    expected = {  # not escort.person_type.preschool: preschool is not a type of the model
        ("settings.yml", "transit_access.pnr_candidates"),
        ("work_location.yml", "work_from_home.commute_logsum"),
        ("tour_frequency.yml", "escort.person_type.child"),
    }
    assert warned(folder / "settings.yml") == expected


def test_a_misspelt_key_is_an_error(folder):
    edit(folder / "coefficients" / "departure_mode.yml", ["utility", "all", "cots"], -0.25)
    with pytest.raises(ValueError, match="departure_mode.yml: utility.all: unknown key 'cots'"):
        check_model(folder / "settings.yml")
