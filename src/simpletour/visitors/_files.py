"""visitors.yml: the visitors of a region, their parties and lodging, day visitors and gateways."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from simpletour import _terms as terms
from simpletour._data.settings import _read_yaml, check_mapping, check_number, load_settings

if TYPE_CHECKING:
    from pathlib import Path

    from simpletour._data.landuse import LandUse
    from simpletour._data.settings import Settings

FILE = "visitors.yml"
LEGS = ("arrival", "departure")
CAR_SEATS = {"car_driver": 5, "car_passenger": 4}  # seats of a vehicle by the kind of its mode
INCOME = 10_000.0  # of a party without one: log_income is then 0


@dataclass
class Visitors:
    """visitors.yml, checked

    `segments` by name hold `stay_nights`, `income`, `gateway_car`, the shares of `lodging` types and the `parties` by
    party type, each with its `share` of the segment's persons, `adults` and `children`. `day_visitors` by name hold
    `gateway` and its `zone`, `persons` on the modelled day, `car`, `income`, `parties` and the shares of `purposes` or
    None. A gateway holds `zone`, the shares `arrivals` and `departures` of the parties, the constant of each of its
    `modes` and the weights of `arrival_hours` and `departure_hours`, float64[24] from day_start or None.
    """

    raw: dict  # the file as read, into which calibration writes
    day_factor: float
    nights: dict[str, float]
    lodging: dict[str, str]  # the land-use column of the beds of each lodging type
    segments: dict[str, dict]
    day_visitors: dict[str, dict]
    value_of_time: float | None
    gateway_purpose: str
    gateways: dict[str, dict]
    seats: np.ndarray  # by mode of the mode table; 0 for those without vehicles
    empty_running: np.ndarray  # by mode: the share of its vehicle trips that the vehicle runs back empty
    zone_factors: dict[int, float]

    @property
    def names(self) -> list[str]:
        """The person types: the segments, then the day visitors"""
        return segment_names(self.raw)

    @property
    def party_types(self) -> list[str]:
        entries = [*self.segments.values(), *self.day_visitors.values()]
        return list(dict.fromkeys(name for entry in entries for name in entry["parties"]))

    def vehicles(self, mode: np.ndarray, size: np.ndarray, assignment_class: np.ndarray) -> np.ndarray:
        """The vehicles of trips of parties of `size` persons: 0 for a mode without seats or an assignment class"""
        seats = self.seats[mode]
        return np.where((seats > 0) & (assignment_class > 0), -(-size // np.maximum(seats, 1)), 0)


def is_visitor_settings(path: Path) -> bool:
    """Whether a settings file is of visitors: its coefficients folder holds visitors.yml"""
    folder = check_mapping(_read_yaml(path), path.name).get("coefficients")
    return folder is not None and (path.parent / str(folder).replace("\\", "/") / FILE).is_file()


def load_visitor_settings(path: Path) -> Settings:
    """A visitor settings file, as that of a model without a population of its own"""
    raw = check_mapping(_read_yaml(path), path.name, required=("coefficients",))
    folder = path.parent / str(raw["coefficients"]).replace("\\", "/")
    names = segment_names(check_mapping(_read_yaml(folder / FILE), FILE))
    inputs = check_mapping(raw.get("inputs"), f"{path.name}: inputs")
    person_types = {"names": names, "column": "segment"}
    population = {"driving_age": 17, "sectors": [], "school_levels": [], "person_types": person_types}
    return load_settings(path, {"inputs": inputs | {"households": ".", "persons": "."}, "population": population})


def segment_names(raw: dict) -> list[str]:
    keys = ("segments", "day_visitors")
    return [name for key in keys for name in check_mapping(raw.get(key), f"{FILE}: {key}")]


def parse(raw: dict, settings: Settings, landuse: LandUse) -> Visitors:
    top = ("day_factor", "nights", "lodging", "segments", "day_visitors", "value_of_time", "seats", "gateway_purpose")
    top = (*top, "gateways", "zone_factors", "empty_running")
    check_mapping(raw, FILE, top, ("nights", "lodging", "segments"))

    def number(value: Any, where: str, positive: bool = False, kind: type = float) -> Any:
        found = check_number(value, f"{FILE}: {where}", kind)
        if found < 0 or (positive and not found):
            raise ValueError(f"{FILE}: {where}: must be {'positive' if positive else '0 or more'}, got {value!r}")
        return found

    def shares(value: Any, where: str, allowed: Any = None) -> dict:
        entries = check_mapping(value, f"{FILE}: {where}", allowed)
        entries = {name: number(share, f"{where}.{name}") for name, share in entries.items()}
        if not sum(entries.values()):
            raise ValueError(f"{FILE}: {where}: needs a positive share")
        return {name: share / sum(entries.values()) for name, share in entries.items()}

    def parties(value: Any, where: str) -> dict:
        keys = ("share", "adults", "children")
        entries = {
            name: check_mapping(entry, f"{FILE}: {where}.{name}", keys, ("share", "adults"))
            for name, entry in check_mapping(value, f"{FILE}: {where}").items()
        }
        share = shares({name: entry["share"] for name, entry in entries.items()}, where)
        return {
            name: {
                "share": share[name],
                "adults": number(entry["adults"], f"{where}.{name}.adults", True, int),
                "children": number(entry.get("children", 0), f"{where}.{name}.children", kind=int),
            }
            for name, entry in entries.items()
        }

    def flag(value: Any, where: str) -> bool:
        if not isinstance(value, bool):
            raise ValueError(f"{FILE}: {where}: expected true or false, got {value!r}")
        return value

    def zone(value: Any, where: str) -> int:
        if value not in landuse.zone_ids.tolist():
            raise ValueError(f"{FILE}: {where}: unknown zone id {value!r}")
        return int(value)

    lodging = check_mapping(raw["lodging"], f"{FILE}: lodging")
    for name, column in lodging.items():
        if column not in landuse.columns or (landuse.column(column) < 0).any():
            raise ValueError(f"{FILE}: lodging.{name}: land use has no column {column!r} of numbers 0 or more")

    segments: dict[str, dict[str, Any]] = {}
    for name, entry in check_mapping(raw["segments"], f"{FILE}: segments").items():
        at = f"segments.{name}"
        required = ("stay_nights", "lodging", "parties")
        entry = check_mapping(entry, f"{FILE}: {at}", (*required, "income", "gateway_car"), required)
        segments[name] = {
            "stay_nights": number(entry["stay_nights"], f"{at}.stay_nights", True),
            "income": number(entry.get("income", INCOME), f"{at}.income"),
            "gateway_car": flag(entry.get("gateway_car", True), f"{at}.gateway_car"),
            "lodging": shares(entry["lodging"], f"{at}.lodging", tuple(lodging)),
            "parties": parties(entry["parties"], f"{at}.parties"),
        }
        for kind, share in segments[name]["lodging"].items():
            if share and not landuse.column(lodging[kind]).sum():
                raise ValueError(f"{FILE}: {at}.lodging.{kind}: land use column {lodging[kind]!r} is 0 in every zone")
    nights = check_mapping(raw["nights"], f"{FILE}: nights", tuple(segments), tuple(segments))
    nights = {name: number(value, f"nights.{name}") for name, value in nights.items()}

    table, modes = settings._mode_table, settings._mode_table.names
    kinds = [terms.KINDS[kind] for kind in table.kind]
    cars = [mode for mode, kind in zip(modes, kinds, strict=True) if kind in CAR_SEATS]
    seats = np.array([CAR_SEATS.get(kind, 0) for kind in kinds])
    for mode, value in check_mapping(raw.get("seats"), f"{FILE}: seats", cars, what="car mode").items():
        seats[modes.index(mode)] = number(value, f"seats.{mode}", True, int)
    assigned = [mode for mode in cars if table.assignment[modes.index(mode)]]
    empty = np.zeros(len(modes))
    given = check_mapping(raw.get("empty_running"), f"{FILE}: empty_running", assigned, what="assigned car mode")
    for mode, value in given.items():
        empty[modes.index(mode)] = share = number(value, f"empty_running.{mode}")
        if share > 1:
            raise ValueError(f"{FILE}: empty_running.{mode}: a share, so at most 1, got {value!r}")

    purpose = raw.get("gateway_purpose", settings.purposes[0])
    if purpose not in settings.purposes:
        raise ValueError(f"{FILE}: gateway_purpose: unknown purpose {purpose!r}")

    def hours(value: Any, where: str) -> np.ndarray | None:
        if value is None:
            return None
        weights = np.zeros(terms.HOURS)
        for hour, weight in check_mapping(value, f"{FILE}: {where}").items():
            if hour not in range(terms.HOURS):
                raise ValueError(f"{FILE}: {where}: unknown clock hour {hour!r}; expected 0..{terms.HOURS - 1}")
            weights[(hour - settings.day_start) % terms.HOURS] = number(weight, f"{where}.{hour}")
        if not weights.sum():
            raise ValueError(f"{FILE}: {where}: needs a positive weight")
        return weights

    keys = ("zone", "arrivals", "departures", "modes", "arrival_hours", "departure_hours")
    gateways = {
        name: check_mapping(entry, f"{FILE}: gateways.{name}", keys, ("zone",))
        for name, entry in check_mapping(raw.get("gateways"), f"{FILE}: gateways").items()
    }
    shared = sum(bool(entry.get("modes")) for entry in gateways.values())  # those of staying visitors
    found: dict[str, dict[str, Any]] = {}
    for name, entry in gateways.items():
        at = f"gateways.{name}"
        constants = check_mapping(entry.get("modes"), f"{FILE}: {at}.modes", modes, what="mode")
        found[name] = {
            "zone": zone(entry["zone"], f"{at}.zone"),
            "modes": {mode: check_number(c, f"{FILE}: {at}.modes.{mode}") for mode, c in constants.items()},
        }
        for leg in LEGS:
            share = number(entry.get(f"{leg}s", 1 / shared if constants else 0), f"{at}.{leg}s")
            if share and not constants:
                raise ValueError(f"{FILE}: {at}.modes: needed for its {leg}s")
            found[name][f"{leg}s"] = share
            found[name][f"{leg}_hours"] = hours(entry.get(f"{leg}_hours"), f"{at}.{leg}_hours")

    day_visitors = {}
    for name, entry in check_mapping(raw.get("day_visitors"), f"{FILE}: day_visitors").items():
        at = f"day_visitors.{name}"
        required = ("gateway", "persons", "car", "parties")
        entry = check_mapping(entry, f"{FILE}: {at}", (*required, "income", "purposes"), required)
        if entry["gateway"] not in found:
            raise ValueError(f"{FILE}: {at}.gateway: unknown gateway {entry['gateway']!r}")
        purposes = entry.get("purposes")
        day_visitors[name] = {
            "gateway": entry["gateway"],
            "zone": found[entry["gateway"]]["zone"],
            "persons": number(entry["persons"], f"{at}.persons"),
            "car": flag(entry["car"], f"{at}.car"),
            "income": number(entry.get("income", INCOME), f"{at}.income"),
            "parties": parties(entry["parties"], f"{at}.parties"),
            "purposes": None if purposes is None else shares(purposes, f"{at}.purposes", settings.purposes),
        }

    value_of_time = raw.get("value_of_time")
    factors = check_mapping(raw.get("zone_factors"), f"{FILE}: zone_factors")
    return Visitors(
        raw=raw,
        day_factor=number(raw.get("day_factor", 1.0), "day_factor", True),
        nights=nights,
        lodging=lodging,
        segments=segments,
        day_visitors=day_visitors,
        value_of_time=None if value_of_time is None else number(value_of_time, "value_of_time", True),
        gateway_purpose=purpose,
        gateways=found,
        seats=seats,
        empty_running=empty,
        zone_factors={zone(z, "zone_factors"): number(f, f"zone_factors.{z}") for z, f in factors.items()},
    )
