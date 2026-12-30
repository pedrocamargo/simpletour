"""`assignment.yml`, read and checked: everything the run needs beyond the demand model's own settings.

Every key below `road`, `vehicles` and `feedback` that a model can leave out is a feature of the run code that another
model sharing it may use; nothing is chosen by the model's name.
"""

from pathlib import Path

import yaml
from aequilibrae.traffic.vdf import builtin_vdfs

from . import transit

ROAD_REQUIRED = (
    "mode", "time_field", "distance_field", "capacity_field", "capacity_factors", "algorithm", "max_iter", "rgap", "vdf",
    "vdf_parameters",
)  # fmt: skip
ROAD_OPTIONAL = (
    "toll_field", "value_of_time", "value_of_time_by_band", "block_centroid_flows", "link_types", "turn_restrictions",
    "turn_penalties",
)  # fmt: skip
TURN_PENALTIES = ("degrees", "reach_m", "left", "right", "uturn", "min_streets", "exclude_link_types")
FEEDBACK = ("max_iterations", "skim_change", "demand_change")
TOP = ("road", "feedback")
TOP_OPTIONAL = ("vehicles", "walk_mode", "bike_mode", "bike_routes", "transit", "barrier")


def read_assignment(path: Path) -> dict:
    """`assignment.yml`, with its keys and values checked"""
    assignment = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    name = Path(path).name
    check_keys(assignment, name, TOP, TOP_OPTIONAL)
    road, where = assignment["road"], f"{name}: road"
    check_keys(road, where, ROAD_REQUIRED, ROAD_OPTIONAL)
    # YAML reads a number written with no point, such as 1e-05, as a string, which AequilibraE does not take
    for key, kind in (("rgap", float), ("max_iter", int)):
        try:
            road[key] = kind(road[key])
        except (TypeError, ValueError):
            raise ValueError(f"{where}.{key}: expected a number, got {road[key]!r}") from None
        check_positive(road[key], f"{where}.{key}")
    if not isinstance(road["capacity_factors"], dict):
        raise ValueError(f"{where}.capacity_factors: expected a mapping, got {road['capacity_factors']!r}")
    for period, factor in road["capacity_factors"].items():
        check_positive(factor, f"{where}.capacity_factors.{period}")
    functions = builtin_vdfs()
    if str(road["vdf"]).lower() not in functions:
        raise ValueError(f"{where}.vdf: unknown function {road['vdf']!r}; expected one of {', '.join(functions)}")
    if not isinstance(road["vdf_parameters"], dict):
        raise ValueError(f"{where}.vdf_parameters: expected a mapping, got {road['vdf_parameters']!r}")
    if road.get("toll_field"):
        check_positive(road.get("value_of_time"), f"{where}.value_of_time")
    for value in road.get("value_of_time_by_band") or []:
        check_positive(value, f"{where}.value_of_time_by_band")
    for link_type, entry in (road.get("link_types") or {}).items():
        at = f"{where}.link_types.{link_type}"
        check_keys(entry or {}, at, (), ("of", "min_speed", "capacity", "speed", *road["vdf_parameters"]))
        for key, factor in (entry or {}).items():
            if key in ("capacity", "speed"):
                check_positive(factor, f"{at}.{key}")
    if penalties := road.get("turn_penalties"):
        check_keys(penalties, f"{where}.turn_penalties", (), TURN_PENALTIES)

    if assignment.get("vehicles"):
        check_vehicles(assignment["vehicles"], f"{name}: vehicles", bool(road.get("toll_field")))
    if assignment.get("bike_routes") and not assignment.get("bike_mode"):
        raise ValueError(f"{name}: bike_routes: needs a bike_mode")
    if public_transport := assignment.get("transit"):
        required = ("skims",) if "skims" in public_transport else transit.KEYS
        check_keys(public_transport, f"{name}: transit", required)
    if barrier := assignment.get("barrier"):
        check_keys(barrier, f"{name}: barrier", ("column", "sides", "minutes"))

    feedback, where = assignment["feedback"], f"{name}: feedback"
    check_keys(feedback, where, FEEDBACK, ("last_iteration_only",))
    if not isinstance(last_only := feedback.get("last_iteration_only", False), bool):
        raise ValueError(f"{where}.last_iteration_only: expected true or false, got {last_only!r}")
    iterations = feedback["max_iterations"]
    if not (isinstance(iterations, int) and iterations >= 1):
        raise ValueError(f"{where}.max_iterations: expected an integer of at least 1, got {iterations!r}")
    for key in ("skim_change", "demand_change"):
        check_positive(feedback[key], f"{where}.{key}")
    return assignment


def check_vehicles(vehicles: dict, where: str, road_toll: bool) -> None:
    sources = ("external", "commercial", "matrices")
    check_keys(vehicles, where, ("classes",), sources)
    if not any(vehicles.get(source) for source in sources):
        raise ValueError(f"{where}: expected one of {', '.join(sources)}")
    if vehicles.get("matrices") and "{period}" not in str(vehicles["matrices"]):
        raise ValueError(f"{where}.matrices: expected a file name with {{period}}, got {vehicles['matrices']!r}")
    classes = vehicles["classes"]
    if not classes or any(name == "car" or name.startswith("car_vot") for name in classes):  # the residents' own
        raise ValueError(f"{where}.classes: expected one or more classes, none of them named car")
    for name, value in classes.items():
        at = f"{where}.classes.{name}"
        values = value if isinstance(value, dict) else {"pce": value}
        check_keys(values, at, ("pce",), ("toll_field", "value_of_time"))
        check_positive(values["pce"], f"{at}.pce")
        if "value_of_time" in values:
            check_positive(values["value_of_time"], f"{at}.value_of_time")
        elif values.get("toll_field") and not road_toll:
            raise ValueError(f"{at}.toll_field: needs a value_of_time, as the road has no toll_field")


def check_capacity_factors(road: dict, periods: list[str]) -> None:
    """That `capacity_factors` has the periods of the settings, each and only those"""
    if set(road["capacity_factors"]) != set(periods):
        raise ValueError(f"assignment.yml: road.capacity_factors: expected {periods}, got {list(road['capacity_factors'])}")


def check_positive(value: object, where: str) -> None:
    if not (isinstance(value, int | float) and value > 0):
        raise ValueError(f"{where}: expected a positive number, got {value!r}")


def check_keys(section: dict, where: str, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> None:
    if unknown := [key for key in section if key not in required + optional]:
        raise ValueError(f"{where}: unknown keys {unknown}")
    if missing := [key for key in required if key not in section]:
        raise ValueError(f"{where}: missing keys {missing}")
