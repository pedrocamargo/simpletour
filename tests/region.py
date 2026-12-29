"""A generated region for the tests and benchmarks: input tables, the files of `region_files`, and a closed-form supply
of skims in place of assignment and skimming. Also the share check of the simulation tests.

The region has the seven modes of simpletour 0.3, those of `region_files/settings.yml`; as the medium city of the page
Modes and nests it has bus, light rail and rail, three ways to reach rail stations (park-and-ride, kiss-and-ride and
bike-and-ride) and an e-bike, with the files of `region_files/medium_city`.
"""

import copy
import shutil
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from aequilibrae.matrix import AequilibraeMatrix

from simpletour import DemandModel, estimation
from simpletour._terms import ACTIVE_FIELDS, ROAD_FIELDS, TRANSIT_FIELDS

FILES = Path(__file__).with_name("region_files")  # settings, coefficients and calibration targets
MEDIUM_CITY = FILES / "medium_city"  # the medium city's settings, departure_mode.yml and calibration targets
# The modes of the region's settings, and their rows in its mode table: a tour's mode in the steps
MODES = ("car_driver", "car_passenger", "walk_transit", "pnr", "knr", "walk", "bike")
CAR_DRIVER, CAR_PASSENGER, WALK_TRANSIT, PNR, KNR, WALK, BIKE = range(len(MODES))
HOUSEHOLD_SIZES = (0.28, 0.34, 0.16, 0.14, 0.06, 0.02)  # shares of households with 1..6 persons
# In the order of the settings' sectors: share of workers, decay of employment from the centres (of the region's radius)
SECTORS = {
    "retail": (0.12, 0.5),
    "service": (0.34, 0.6),
    "office": (0.27, 0.25),
    "industrial": (0.17, 1.5),
    "other": (0.10, 0.8),
}
LEVELS = ("primary", "secondary", "tertiary")
# Land-use columns that the coefficient files of `region_files` read
LANDUSE_COLUMNS = ("households", *(f"emp_{name}" for name in SECTORS), *(f"enrol_{name}" for name in LEVELS))
LANDUSE_COLUMNS += ("parking_cost", "density")

FIRST_RADIAL = 0.6  # angle of the radial line through the secondary centre
MAX_ACCESS_KM = 1.5
# Speed in vehicle, km/h, and headway over the period's of each transit group: the region's, and the medium city's
TRANSIT_GROUPS = {"transit": (30.0, 1.0), "bus": (20.0, 1.0), "light_rail": (30.0, 1.0), "rail": (45.0, 2.0)}
HEADWAYS = {"am": 8.0, "pm": 8.0, "midday": 15.0, "offpeak": 30.0}

ROAD_DETOUR, ACTIVE_DETOUR = 1.25, 1.2
# Free-flow time: the first 3 km at 30 km/h, up to 10 km at 45 km/h, the rest at 70 km/h
ROAD_KM = (0.0, 3.0, 10.0, 1000.0)
ROAD_MINUTES = tuple(np.cumsum((0.0, 3 / 30 * 60, 7 / 45 * 60, 990 / 70 * 60)))
CORDON_TOLL = 3.0
TRIPS_PER_HOUSEHOLD_HOUR = 0.9  # regional road capacity, vehicle trips per hour; the busiest hour is at about 1.2 of it
# A period's capacity in hours of the busiest hour's, by period name
CAPACITY_FACTORS = {
    "early": 2.0,
    "am1": 1.0,
    "am2": 1.0,
    "am3": 1.0,
    "midday": 5.0,
    "pm1": 2.0,
    "pm2": 2.0,
    "night": 4.0,
}


# Main centre, radius of the region and angles of the radial lines; the ring runs at half the radius
def _transit_network(zone_xy: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    low, high = zone_xy.min(axis=0), zone_xy.max(axis=0)
    radius = (high - low).max() / 2
    n_radials = int(np.clip(radius // 2, 4, 16))
    return (low + high) / 2, radius, FIRST_RADIAL + 2 * np.pi * np.arange(n_radials) / n_radials


def assert_shares(counts: np.ndarray, probabilities: np.ndarray) -> None:
    """Every share within 5 standard errors and 2 draws of its probability, and nothing drawn where that is 0"""
    n = counts.sum()
    error = np.sqrt(probabilities * (1 - probabilities) / n)
    assert np.all(np.abs(counts / n - probabilities) <= 5 * error + 2 / n * (probabilities > 0))


def _direction(angle: np.ndarray | float) -> np.ndarray:
    return np.stack([np.cos(angle), np.sin(angle)], axis=-1)


def _distances(xy: np.ndarray) -> np.ndarray:
    return np.hypot(xy[:, 0, None] - xy[:, 0], xy[:, 1, None] - xy[:, 1])


def _population(n_persons: int, home_share: np.ndarray, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    sizes = rng.choice(np.arange(1, 7), size=n_persons, p=HOUSEHOLD_SIZES)
    total = sizes.cumsum()
    n_households = int(np.searchsorted(total, n_persons)) + 1
    sizes = sizes[:n_households]
    sizes[-1] -= total[n_households - 1] - n_persons

    hh = np.repeat(np.arange(n_households), sizes)
    position = np.arange(n_persons) - (sizes.cumsum() - sizes)[hh]
    # The first member is an adult; households with children have an adult of working age first
    family = (sizes >= 3) | ((sizes == 2) & (rng.random(n_households) < 0.12))
    head_age = np.where(family, rng.integers(25, 56, n_households), rng.integers(18, 90, n_households))
    age = np.clip(head_age[hh] + rng.integers(-5, 6, n_persons), 18, 95)  # partners
    age = np.where(position >= 2, rng.integers(18, 30, n_persons), age)  # adult children
    child = ((position == 1) & (family & (sizes == 2))[hh]) | ((position >= 2) & (rng.random(n_persons) < 0.88))
    age = np.where(child, rng.integers(0, 18, n_persons), age)
    age = np.where(position == 0, head_age[hh], age).astype(np.int16)

    u = rng.random(n_persons)
    tertiary = ((age >= 18) & (age < 25) & (u < 0.45)) | ((age >= 25) & (age < 35) & (u < 0.05))
    student = np.select([(age >= 6) & (age < 12), (age >= 12) & (age < 18), tertiary], [1, 2, 3], 0).astype(np.int8)

    groups = [age < 16, age < 18, tertiary, age < 65, age < 75]
    full_time = np.select(groups, [0.0, 0.0, 0.05, 0.66, 0.08], 0.0)
    part_time = np.select(groups, [0.0, 0.2, 0.35, 0.15, 0.10], 0.0)
    u = rng.random(n_persons)
    worker = np.select([u < full_time, u < full_time + part_time], [1, 2], 0).astype(np.int8)
    shares = [share for share, _ in SECTORS.values()]
    industry = np.where(worker > 0, rng.choice(len(SECTORS), n_persons, p=shares), -1).astype(np.int8)

    n_adults = np.bincount(hh[age >= 18], minlength=n_households)
    n_workers = np.bincount(hh[worker > 0], minlength=n_households)
    income = np.round(rng.lognormal(np.log(30_000), 0.5, n_households) * (1 + 0.6 * n_workers))
    car_per_adult = 1 / (1 + np.exp(-(0.5 + 1.2 * np.log(income / 50_000))))
    households = pd.DataFrame(
        {
            "household_id": np.arange(1, n_households + 1),
            "home_zone_id": rng.choice(len(home_share), n_households, p=home_share) + 1,
            "income": income,
            "cars": np.minimum(rng.binomial(n_adults, car_per_adult), 3).astype(np.int8),
        }
    )
    persons = pd.DataFrame(
        {
            "person_id": np.arange(1, n_persons + 1),
            "household_id": hh + 1,
            "age": age,
            "sex": rng.integers(0, 2, n_persons, dtype=np.int8),
            "worker": worker,
            "student": student,
            "industry": industry,
        }
    )
    return households, persons


def make_region(
    folder: str | Path, n_zones: int, n_persons: int, n_stations: int, seed: int = 1, medium_city: bool = False
) -> Path:
    """Write the input tables, settings, coefficient files and calibration targets of a region, and return the settings
    file.

    Zones are about 1 km2 on a jittered grid, their columns ``x`` and ``y`` in km, as are the centroids' ``lon`` and
    ``lat``. The centroids beyond the zones are park-and-ride and kiss-and-ride stations along the radial transit lines;
    in the `medium_city`, every other one has bike parking for bike-and-ride too. The medium city's population and
    zones are those of the region of the same arguments.
    """
    rng = np.random.default_rng(seed)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    columns = int(np.ceil(np.sqrt(n_zones)))
    cell = np.arange(n_zones)
    xy = np.column_stack([cell % columns, cell // columns]) + rng.uniform(0.15, 0.85, (n_zones, 2))
    centre, radius, angles = _transit_network(xy)
    to_main = np.hypot(*(xy - centre).T)
    to_second = np.hypot(*(xy - centre - 0.5 * radius * _direction(FIRST_RADIAL)).T)

    # Positive zone weights falling with the distance from the main and secondary centres
    def attraction(decay: float) -> np.ndarray:
        main, second = np.exp(-to_main / (decay * radius)), np.exp(-to_second / (0.5 * decay * radius))
        return (main + 0.4 * second + 0.05) * rng.lognormal(0.0, 0.3, n_zones)

    # The weight of n zones drawn in proportion to it, zero elsewhere
    def pick(weight: np.ndarray, n: int) -> np.ndarray:
        chosen = rng.choice(n_zones, n, replace=False, p=weight / weight.sum())
        return np.where(np.isin(cell, chosen), weight, 0.0)

    home = attraction(0.7)
    households, persons = _population(n_persons, home / home.sum(), rng)

    n_households = np.bincount(households.home_zone_id - 1, minlength=n_zones).astype(float)
    land = {"zone_id": cell + 1, "x": xy[:, 0], "y": xy[:, 1], "households": n_households}
    for i, (sector, (_, decay)) in enumerate(SECTORS.items()):
        weight = attraction(decay)
        land[f"emp_{sector}"] = (persons.industry == i).sum() * weight / weight.sum()
    schools = (home, pick(home, max(1, n_zones // 5)), pick(attraction(0.2), max(1, n_zones // 50)))
    for i, (level, weight) in enumerate(zip(LEVELS, schools, strict=True), start=1):
        land[f"enrol_{level}"] = (persons.student == i).sum() * weight / weight.sum()
    spread = max(1.0, 0.2 * radius)
    land["parking_cost"] = np.round(
        10 * np.exp(-((to_main / spread) ** 2)) + 4 * np.exp(-((to_second / spread) ** 2)), 2
    )
    land["density"] = n_households  # zones are 1 km2

    on_line = np.arange(n_stations) % len(angles)
    per_line = -(-n_stations // len(angles))
    out = (np.arange(n_stations) // len(angles) + 1) / (per_line + 1)  # relative position along the line
    station_xy = centre + (radius * (0.3 + 0.7 * out))[:, None] * _direction(angles[on_line])
    pnr = np.arange(n_stations) % 4 != 3
    capacity = np.ceil(rng.uniform(0.5, 1.5, n_stations) * 0.03 * len(households) / max(1, n_stations))
    stations = pd.DataFrame(
        {
            "centroid_id": n_zones + 1 + np.arange(n_stations),
            "lon": station_xy[:, 0],
            "lat": station_xy[:, 1],
            "capacity": np.where(pnr, capacity, 0).astype(int),
            "daily_cost": np.where(pnr, np.round(2 + 6 * (1 - out), 1), 0.0),
            "pnr": pnr.astype(int),
            "knr": 1,
        }
    )
    if medium_city:  # the stations of its three station-access modes, by their names
        bike = np.arange(n_stations) % 2 == 0
        stations = stations.rename(columns={"pnr": "park_and_ride", "knr": "kiss_and_ride"})
        spaces = np.where(bike, np.ceil(capacity / 4), 0).astype(int)  # a quarter of a car park's
        stations = stations.assign(bike_and_ride=bike.astype(int), bike_spaces=spaces)

    pd.DataFrame(land).to_parquet(folder / "landuse.parquet", index=False)
    households.to_parquet(folder / "households.parquet", index=False)
    persons.to_parquet(folder / "persons.parquet", index=False)
    stations.to_csv(folder / "centroids.csv", index=False)

    shutil.copytree(FILES / "coefficients", folder / "coefficients", dirs_exist_ok=True)
    files = MEDIUM_CITY if medium_city else FILES
    if medium_city:  # its own departure_mode.yml
        shutil.copytree(MEDIUM_CITY / "coefficients", folder / "coefficients", dirs_exist_ok=True)
    shutil.copy(files / "calibration_targets.yml", folder)
    return Path(shutil.copy(files / "settings.yml", folder))


def write_survey(model: DemandModel, folder: str | Path, n_households: int = 1_500, seed: int = 1) -> list[Path]:
    """Write a random sample of the households of a model's run as the survey tables of `estimation.Survey`, with the
    choices of the run as the observed ones, and return the households, persons and tours files"""
    settings, folder = model.settings, Path(folder)
    households = pd.read_parquet(settings.households_path).drop(columns="cars")
    households = households.sample(min(n_households, len(households)), random_state=seed)
    households = households.merge(model.households[["household_id", "cars"]], on="household_id")
    persons = pd.read_parquet(settings.persons_path)
    choices = model.persons.drop(columns=["household_id", "age", "worker", "student", "industry", "person_type"])
    persons = persons[persons.household_id.isin(households.household_id)].merge(choices, on="person_id")
    columns = ["person_id", "purpose", "instance", "destination_id", "mode", "out_hour", "ret_hour"]
    tours = model.tours.loc[lambda t: t.person_id.isin(persons.person_id), columns]
    paths = [folder / f"survey_{name}.parquet" for name in ("households", "persons", "tours")]
    for path, table in zip(paths, (households, persons, tours), strict=True):
        table.to_parquet(path, index=False)
    return paths


def set_skims(model: DemandModel, supply: "SyntheticSupply") -> None:
    """Set the free-flow road skims in every period, the transit skims of every group and the walk and bike distances of
    a supply"""
    ids, road = model.centroid_ids, supply.free_flow_road()
    for period in model.settings.periods:
        model.skims.set_road(period.name, matrix(ids, ROAD_FIELDS, road))
    for group in model.skims.transit_groups:
        for tperiod, name in enumerate(model.settings.transit_periods):
            model.skims.set_transit(
                name, matrix(ids, TRANSIT_FIELDS, supply.transit_skims(tperiod, group)), group=group
            )
    model.skims.set_active(matrix(ids, ACTIVE_FIELDS, supply.active_distances()))


def matrix(ids: np.ndarray, cores: tuple[str, ...], values: Iterable[np.ndarray]) -> AequilibraeMatrix:
    """An AequilibraeMatrix over `ids` with the arrays of `values`, (len(cores), N, N), as its cores"""
    result = AequilibraeMatrix(index=ids)
    result.update(dict(zip(cores, values, strict=True)))
    return result


def estimate_both_ways(
    data: estimation.EstimationData, spec: estimation.Spec, rows_at_a_time: int
) -> estimation.Result:
    """Biogeme's estimate, once that with `rows_at_a_time`, from the same start, agrees with it"""
    by_rows = estimation.estimate(data, copy.deepcopy(spec), rows_at_a_time=rows_at_a_time)
    result = estimation.estimate(data, spec)
    assert by_rows.converged and result.converged
    np.testing.assert_allclose(by_rows.initial_loglike, result.initial_loglike, rtol=1e-10)
    np.testing.assert_allclose(by_rows.loglike, result.loglike, rtol=1e-8)
    ours, theirs = by_rows.estimates, result.estimates
    assert list(ours.index) == list(theirs.index)
    assert (np.abs(ours.value - theirs.value) <= 0.01 * theirs.robust_std_err).all()
    identified = np.diag(by_rows.raw.hessian) != 0  # of the others both report rounding noise
    np.testing.assert_allclose(ours.robust_std_err[identified], theirs.robust_std_err[identified], rtol=0.01)
    return result


class SyntheticSupply:
    """Closed-form road, transit and active level of service of a region written by :func:`make_region`.

    Matrices cover the centroids: the zones (in ``zone_id`` order) followed by the centroids table (in file order).
    Transit runs on radial lines and a ring, and road congestion follows the period's total demand, more strongly near
    the centre.
    """

    def __init__(self, folder: str | Path):
        folder = Path(folder)
        settings = yaml.safe_load((folder / "settings.yml").read_text(encoding="utf-8"))
        inputs = settings["inputs"]
        land = pd.read_parquet(folder / inputs["landuse"]).sort_values("zone_id")
        zone_xy = land[["x", "y"]].to_numpy()
        centroids = pd.read_csv(folder / inputs["centroids"])
        self.xy = np.vstack([zone_xy, centroids[["lon", "lat"]].to_numpy(float)])
        self.capacity_factor = [CAPACITY_FACTORS[period["name"]] for period in settings["periods"]]
        self.headway = [HEADWAYS[name] for name in settings["transit_periods"]]
        self.walk_speed = settings["skims"]["walk_speed_kmh"]
        self.capacity = TRIPS_PER_HOUSEHOLD_HOUR * land["households"].sum()

        centre, radius, angles = _transit_network(zone_xy)
        relative = self.xy - centre
        distance = np.hypot(*relative.T)
        self.central = distance <= max(1.0, 0.2 * radius)
        self.centrality = 0.5 + 1.5 * np.exp(-distance / (0.4 * radius))

        # Nearest line of every centroid: the radials, then the ring
        self.ring_radius = 0.5 * radius
        unit = _direction(angles)
        along = np.clip(relative @ unit.T, 0.0, radius)
        off_radials = np.linalg.norm(relative[:, None, :] - along[:, :, None] * unit, axis=2)
        off_lines = np.column_stack([off_radials, np.abs(distance - self.ring_radius)])
        line = off_lines.argmin(axis=1)
        row = np.arange(len(line))
        own_angle = np.arctan2(relative[:, 1], relative[:, 0])
        self.line = line
        self.ring = line == len(angles)
        self.access = off_lines[row, line]
        # Where the centroid joins its line: distance from the centre and angle
        self.line_radius = np.column_stack([along, np.full(len(line), self.ring_radius)])[row, line]
        self.line_angle = np.column_stack([np.tile(angles, (len(line), 1)), own_angle])[row, line] % (2 * np.pi)

    def free_flow_road(self) -> np.ndarray:
        """Uncongested time, distance and toll, float64 (3, N, N)"""
        n = len(self.xy)
        road = np.empty((3, n, n))
        road[1] = ROAD_DETOUR * _distances(self.xy)
        road[0] = np.interp(road[1], ROAD_KM, ROAD_MINUTES)
        road[2] = CORDON_TOLL * (~self.central[:, None] & self.central)
        return road

    def assign_road(self, period: int, demand: np.ndarray) -> np.ndarray:
        """Congested road skims of a period from its (N, N) vehicle trips"""
        road = self.free_flow_road()
        saturation = demand.sum() / (self.capacity_factor[period] * self.capacity)
        road[0] *= 1 + 0.15 * saturation**4 * (self.centrality[:, None] + self.centrality) / 2
        return road

    def transit_skims(self, tperiod: int, group: str = "transit") -> np.ndarray:
        """In-vehicle, waiting and walking time and boardings of a transit period on the lines of a group of
        `TRANSIT_GROUPS`, float64 (4, N, N); inf: none"""
        speed, headway = TRANSIT_GROUPS[group]
        n = len(self.xy)
        s, ring, radial = self.line_radius, self.ring, ~self.ring
        same_line = self.line[:, None] == self.line
        skims = np.empty((4, n, n))
        ivt, wait, walk, boardings = skims

        # Distance ridden: along the ring, using the radials to reach it
        ivt[:] = np.abs(self.line_angle[:, None] - self.line_angle)
        np.minimum(ivt, 2 * np.pi - ivt, out=ivt)
        ivt *= self.ring_radius
        ivt += np.abs(s - self.ring_radius)
        ivt += np.abs(s - self.ring_radius)[:, None]
        boardings[:] = np.where(ring[:, None] | ring, 2, 3)
        # Between two radials, through the centre if shorter
        through = radial[:, None] & radial & ~same_line & (s[:, None] + s < ivt)
        np.copyto(ivt, s[:, None] + s, where=through)
        boardings[through] = 2
        np.copyto(ivt, np.abs(s[:, None] - s), where=same_line & radial[:, None])
        boardings[same_line] = 1

        ivt *= 60 / speed
        wait[:] = boardings * (self.headway[tperiod] * headway) / 2
        walk[:] = (self.access[:, None] + self.access) * 60 / self.walk_speed
        near = self.access <= MAX_ACCESS_KM
        available = near[:, None] & near
        np.fill_diagonal(available, False)
        np.copyto(skims, np.inf, where=~available)
        return skims

    def active_distances(self) -> np.ndarray:
        """Walk and bike distance between centroids, float64 (2, N, N)"""
        distance = ACTIVE_DETOUR * _distances(self.xy)
        return np.stack([distance, distance])


def price_parking(folder: str | Path) -> None:
    """Price the parking of a region written by :func:`make_region` by the hour in place of by the tour: an hour costs a
    quarter of what a tour did, a tour at most twice that, and 0.4 of the workers of a priced zone park free"""
    folder = Path(folder)
    land = pd.read_parquet(folder / "landuse.parquet")
    cost = land["parking_cost"]
    share = np.where(cost > 0, 0.4, 0.0)
    land = land.assign(parking_rate=cost / 4, parking_cap=2 * cost, free_parking=share, parking_cost=0.0)
    land.to_parquet(folder / "landuse.parquet", index=False)
    path = folder / "settings.yml"
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    names = ("parking_rate", "parking_cap", "free_parking")
    settings["skims"] |= {f"{name}_column": name for name in names}
    path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
