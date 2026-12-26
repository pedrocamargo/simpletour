import dataclasses
import re

import numpy as np
import pytest
import yaml
from region import FILES, MODES

from simpletour import _terms as terms
from simpletour._data.modes import ModeTable, load_modes
from simpletour._data.settings import load_settings

# The seven modes of simpletour 0.3 in the layout of the mappings, with the region's candidates
TODAY = """
modes:
  car_driver: {kind: car_driver, nest: car, assignment: car}
  car_passenger: {kind: car_passenger, nest: car}
  walk_transit: {kind: transit, code: 3, nest: transit, assignment: transit}
  pnr: {kind: park_and_ride, code: 4, nest: transit, candidates: 5, assignment: transit, access_assignment: car}
  knr: {kind: kiss_and_ride, code: 5, nest: transit, candidates: 3, assignment: transit, access_assignment: car}
  walk: {kind: walk, nest: active}
  bike: {kind: bike, nest: active}
nests:
  car: {}
  transit: {}
  active: {}
"""

# The two examples of the design
MOUNT_ISA = """
skims:
  reference_period: midday
  operating_cost_per_km: 0.145
  walk_speed_kmh: 4.8
  bike_speed_kmh: 15.0
  max_walk_km: 5.0
  max_bike_km: 20.0
  parking_cost_column: parking_cost
modes:
  car_driver:    {kind: car_driver, nest: car, assignment: car}
  car_passenger: {kind: car_passenger, nest: car}
  walk:          {kind: walk, nest: active}
  bike:          {kind: bike, nest: active}
nests:
  car: {}
  active: {}
"""
MEDIUM_CITY = """
skims:
  reference_period: midday
  operating_cost_per_km: 0.18
  walk_speed_kmh: 4.8
  bike_speed_kmh: 15.0
  max_walk_km: 5.0
  max_bike_km: 20.0
  parking_cost_column: parking_cost
  fare: {base: 2.80, per_extra_boarding: 0.0, per_km: 0.0}        # of the groups without their own
transit_groups:
  bus: {}
  light_rail: {}
  rail:
    fare:
      base: 3.40
      per_extra_boarding: 0.0
      per_km: 0.11
      person_type: {retired: {base: 1.70, per_km: 0.055}}

modes:
  car_driver:    {kind: car_driver, nest: car, assignment: car}
  car_passenger: {kind: car_passenger, nest: car}
  bus:           {kind: transit, code: 11, transit_group: bus, nest: transit, assignment: transit}
  light_rail:    {kind: transit, code: 12, transit_group: light_rail, nest: rail_based, assignment: transit}
  rail:          {kind: transit, code: 13, transit_group: rail, nest: rail_based, assignment: transit}
  park_and_ride: {kind: park_and_ride, transit_group: rail, nest: rail_access, candidates: 5,
                  assignment: transit, access_assignment: car}
  kiss_and_ride: {kind: kiss_and_ride, transit_group: rail, nest: rail_access, candidates: 3,
                  assignment: transit, access_assignment: car}
  bike_and_ride: {kind: bike_and_ride, transit_group: rail, nest: rail_access, candidates: 3,
                  capacity: bike_spaces, assignment: transit, access_assignment: bike}
  walk:          {kind: walk, nest: active}
  bike:          {kind: bike, nest: active, assignment: bike}
  ebike:         {kind: bike, code: 14, nest: active, speed_kmh: 22.0, max_km: 30.0, assignment: bike}
nests:
  car: {}
  transit: {}
  rail_based:  {parent: transit, code: 3}
  rail_access: {parent: rail_based, code: 4}
  active: {}
"""
DROP = object()


def los_of(cfg: dict) -> np.ndarray:
    return np.array([cfg["skims"][name] for name in terms.LOS_PARAMS])


def table_of(cfg: dict) -> ModeTable:
    """The table of a settings file's modes and nests, with its transit groups and walk and bike defaults"""
    groups = tuple(cfg.get("transit_groups", ["transit"]))
    return load_modes(cfg["modes"], cfg.get("nests"), "settings.yml", groups, los_of(cfg))


def assert_same(table: ModeTable, expected: ModeTable) -> None:
    """Every field of the tables holds the same values, of the same type"""
    for field in dataclasses.fields(ModeTable):
        value, other = getattr(table, field.name), getattr(expected, field.name)
        if isinstance(value, np.ndarray):
            assert value.dtype == other.dtype, field.name
            np.testing.assert_array_equal(value, other, err_msg=field.name)  # nan where the other has nan
        else:
            assert value == other, field.name


# The draw keys and class ids of today's models: their results are those of today
def test_todays_seven_modes_keep_their_codes_nests_and_classes():
    settings = load_settings(FILES / "settings.yml")  # the tests' region, which declares them as TODAY does
    cfg = yaml.safe_load(TODAY)
    table = load_modes(cfg["modes"], cfg["nests"], "settings.yml", ("transit",), settings._los_params)
    assert_same(table, settings._mode_table)
    assert table.names == MODES and table.kind.tolist() == list(range(7))  # the first seven kinds
    assert table.code.tolist() == [1, 2, 3, 4, 5, 6, 7] and table.nest.tolist() == [0, 0, 1, 1, 1, 2, 2]
    assert table.nests == ("car", "transit", "active") and table.nest_code.tolist() == [0, 1, 2]
    assert table.classes == ("car", "transit") and table.assignment.tolist() == [1, 0, 2, 2, 2, 0, 0]
    assert table.access_assignment.tolist() == [0, 0, 0, 1, 1, 0, 0]


def test_mount_isa_keeps_todays_codes():
    table = table_of(yaml.safe_load(MOUNT_ISA))
    assert table.names == ("car_driver", "car_passenger", "walk", "bike")
    assert table.code.tolist() == [1, 2, 6, 7] and table.nest.tolist() == [0, 0, 1, 1]
    assert table.nests == ("car", "active") and table.nest_code.tolist() == [0, 2]
    assert table.classes == ("car",)


def test_medium_city():
    table = table_of(yaml.safe_load(MEDIUM_CITY))
    assert table.names == (
        "car_driver",
        "car_passenger",
        "bus",
        "light_rail",
        "rail",
        "park_and_ride",
        "kiss_and_ride",
        "bike_and_ride",
        "walk",
        "bike",
        "ebike",
    )
    kinds = ["car_driver", "car_passenger", "transit", "transit", "transit", "park_and_ride", "kiss_and_ride"]
    assert [terms.KINDS[k] for k in table.kind] == [*kinds, "bike_and_ride", "walk", "bike", "bike"]
    assert table.code.tolist() == [1, 2, 11, 12, 13, 4, 5, 8, 6, 7, 14]
    assert table.nests == ("car", "transit", "rail_based", "rail_access", "active")
    assert table.nest_parent.tolist() == [-1, -1, 1, 2, -1]
    assert table.nest_code.tolist() == [0, 1, 3, 4, 2]
    assert table.nest.tolist() == [0, 0, 1, 2, 2, 3, 3, 3, 4, 4, 4]
    assert table.transit_groups == ("bus", "light_rail", "rail")
    assert table.transit.tolist() == [-1, -1, 0, 1, 2, 2, 2, 2, -1, -1, -1]
    np.testing.assert_array_equal(table.speed_kmh, [np.nan] * 7 + [15.0, 4.8, 15.0, 22.0])
    np.testing.assert_array_equal(table.max_km, [np.nan] * 7 + [20.0, 5.0, 20.0, 30.0])
    assert table.candidates.tolist() == [0, 0, 0, 0, 0, 5, 3, 3, 0, 0, 0]
    assert table.classes == ("car", "transit", "bike")
    assert table.assignment.tolist() == [1, 0, 2, 2, 2, 2, 2, 2, 0, 3, 3]
    assert table.access_assignment.tolist() == [0, 0, 0, 0, 0, 1, 1, 3, 0, 0, 0]
    assert table.stations == ("", "", "", "", "", "park_and_ride", "kiss_and_ride", "bike_and_ride", "", "", "")
    assert table.capacity == ("", "", "", "", "", "capacity", "", "bike_spaces", "", "", "")
    assert table.daily_cost == ("", "", "", "", "", "daily_cost", "", "", "", "", "")
    assert np.flatnonzero(table.parked).tolist() == [5, 7]


def test_modes_and_nests_are_numbered_as_the_modeller_wants():
    cfg = yaml.safe_load(MEDIUM_CITY)
    cfg["modes"]["walk"]["code"] = 2  # a kind's code is only the default of a mode named after it
    cfg["modes"]["car_passenger"]["code"] = 99
    cfg["modes"]["bus"]["code"] = 6
    cfg["nests"]["car"]["code"] = 7  # and those of car, transit and active the defaults of the nests so named
    cfg["nests"]["rail_based"]["code"] = 0
    table = table_of(cfg)
    assert table.code.tolist() == [1, 99, 6, 12, 13, 4, 5, 8, 2, 7, 14]
    assert table.nest_code.tolist() == [7, 1, 0, 4, 2]


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("modes.bus.code", DROP, "modes.bus: needs a code, not being named after its kind"),
        ("modes.ebike.code", 6, "modes.ebike.code: 6 is the code of walk"),
        ("modes.walk.code", 0, "modes.walk.code: must be between 1 and 99"),
        ("modes.ebike.code", 11, "modes.ebike.code: 11 is the code of bus"),
        ("modes.ebike.code", 100, "modes.ebike.code: must be between 1 and 99"),
        ("modes.walk.kind", "skate", "modes.walk.kind: expected one of car_driver, car_passenger, transit,"),
        ("modes.walk.candidates", 3, "modes.walk: unknown key 'candidates'"),
        ("modes.park_and_ride.candidates", DROP, "modes.park_and_ride: missing key 'candidates'"),
        ("modes.bus.transit_group", DROP, "modes.bus: missing key 'transit_group'"),
        ("modes.rail.nest", "rail", "modes.rail.nest: expected root or one of the nests, got 'rail'"),
        ("modes.ebike.speed_kmh", 0, "modes.ebike.speed_kmh: must be positive"),
        ("nests.rail_based.parent", "rail_access", "nests.rail_based.parent: expected root or a nest declared before"),
        ("nests.rail_based.code", DROP, "nests.rail_based: needs a code, not being one of car, transit, active"),
        ("nests.rail_based.code", 1, "nests.rail_based.code: 1 is the code of transit"),
        ("nests.car.code", 100, "nests.car.code: must be between 0 and 99"),
        ("nests.spare", {"code": 5}, "nests.spare: holds no mode"),
    ],
)
def test_errors_name_the_file_and_key(path, value, message):
    cfg = yaml.safe_load(MEDIUM_CITY)
    *parents, key = path.split(".")
    node = cfg
    for name in parents:
        node = node[name]
    if value is DROP:
        del node[key]
    else:
        node[key] = value
    with pytest.raises(ValueError, match=re.escape(f"settings.yml: {message}")):
        table_of(cfg)
