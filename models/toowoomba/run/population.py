"""The synthetic population: the households and persons whose travel a run simulates, made from the tables of `inputs/`.

`demand_model` makes it at the start of a run if `population.yml` is next to the settings file, and
`aeq -p PROJECT run synthesise_population` makes it alone. PopulationSim copies households of the travel survey, with
their persons, into the zones until they match the zone's controls; the ages in single years, the industries and the
incomes, which the controls don't give, are then drawn in the zone's proportions.

`population.yml` has the parameters:

- `seed`: of the random numbers of those draws;
- `tables`: the folder of the tables;
- `populationsim`: the folder of PopulationSim's configuration, whose `controls.csv` says which survey households or
  persons each control counts, and its importance;
- `age_flags` (optional): columns of the persons that the model's coefficients use, `{name: age}`, 1 below that age,
  such as `under_17` for mode choice's `person_columns`.

The tables, whose zones are the `zone_id` of the land use:

- `zone_controls.csv`: the controls of each zone, a column for each one of `controls.csv`, and its `sa1_code` in the
  Census;
- `seed_households.csv`, `seed_persons.csv`: the households of the survey (`hh_id`) with their `weight`, `cars` and
  `hh_size`, and their persons, with `age_lo`, the start of a 5-year age group, `sex` (1 female), `worker` (1 full
  time, 2 part time), `student` (1 primary, 2 secondary, 3 tertiary), `industry` (the position of the sector, -1 none)
  and `licence`;
- `zone_ages.csv`: the persons of each zone by single year of age;
- `zone_industries.csv`: the workers of each zone and sex by sector;
- `zone_incomes.csv`: the households of each zone by weekly income band, each column with the lower bound of its band;
- `region_incomes.csv`: for each band (`weekly_income`, its lower bound), the `households` of the whole area and how
  many there would be by type and number of workers: `lone_0` to `lone_2` are persons alone and `multi_0` to `multi_2`
  larger households, with none, one, and two or more workers.

It writes, in `demand_results/` of the project or of its active scenario, `households.parquet` and `persons.parquet`,
which the settings give to simpletour, and `population_controls.csv`, the controls that they reach. The files of
PopulationSim, with its log, stay in `development/populationsim/`.
"""

import importlib.util
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from aequilibrae.project.project import Project

TABLES = (
    "zone_controls",
    "seed_households",
    "seed_persons",
    "zone_ages",
    "zone_industries",
    "zone_incomes",
    "region_incomes",
)
WEEKS = 52  # of income in a year
MINIMUM_LICENCE_AGE = 16  # Queensland's learner licence
MINIMUM_TERTIARY_AGE = 18

logger = logging.getLogger("aequilibrae")


def synthesise_population(project: Project, parameters_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Make the synthetic population of the project or of its active scenario

    Parameters
    ----------
    project
        The open project; AequilibraE passes it.
    parameters_path
        The file of the parameters, `population.yml`.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        The households and the persons, as written.
    """
    folder = project.project_base_path
    parameters_path = folder / parameters_path
    parameters = yaml.safe_load(parameters_path.read_text(encoding="utf-8"))
    tables = read_tables(parameters_path.parent / parameters["tables"])
    configuration = parameters_path.parent / parameters["populationsim"]
    households, persons, reached = copy_households(tables, configuration, folder / "development/populationsim")
    rng = np.random.default_rng(parameters["seed"])
    draw_ages(persons, tables["zone_ages"], rng)
    draw_industries(persons, tables["zone_industries"], rng)
    draw_incomes(households, persons, tables["zone_incomes"], tables["region_incomes"], rng)
    results = folder / "demand_results"
    results.mkdir(exist_ok=True)
    reached.to_csv(results / "population_controls.csv")
    return write_population(households, persons, results, parameters.get("age_flags"))


def read_tables(folder: Path) -> dict[str, pd.DataFrame]:
    """The tables of the synthesis; those of the zones in the order of their `zone_id`, which is their index"""
    tables = {name: pd.read_csv(folder / f"{name}.csv") for name in TABLES}
    zones = tables["zone_controls"].zone_id.sort_values()
    for name in ("zone_controls", "zone_ages", "zone_incomes"):
        table = tables[name] = tables[name].set_index("zone_id").sort_index()
        if not table.index.is_unique or not table.index.equals(pd.Index(zones)):
            raise ValueError(f"{folder / name}.csv: its zones are not those of zone_controls.csv, once each")
    industries = tables["zone_industries"] = tables["zone_industries"].set_index(["sex", "zone_id"]).sort_index()
    if not industries.index.equals(pd.MultiIndex.from_product([[0, 1], zones], names=["sex", "zone_id"])):
        raise ValueError(f"{folder}/zone_industries.csv: each zone needs a row for each sex, 0 and 1")
    if [int(band) for band in tables["zone_incomes"]] != tables["region_incomes"].weekly_income.to_list():
        raise ValueError(f"{folder}: zone_incomes.csv and region_incomes.csv have other income bands")
    return tables


# -- PopulationSim ----------------------------------------------------------------------------------------------------


def copy_households(
    tables: dict[str, pd.DataFrame], configuration: Path, folder: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run PopulationSim in `folder`: the households of each zone, copies of those of the survey, their persons, and
    the controls that they reach by zone"""
    if importlib.util.find_spec("populationsim") is None:
        raise ModuleNotFoundError("PopulationSim makes the synthetic population: install it as the requirements say")
    controls, seed_households = tables["zone_controls"], tables["seed_households"]
    data, output = folder / "data", folder / "output"
    data.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=True)
    names = controls.columns.drop("sa1_code")
    controls[names].rename_axis("ZONE").to_csv(data / "control_totals_zone.csv")
    geography = pd.DataFrame({"ZONE": controls.index, "STUDY_AREA": 1, "REGION": 1})
    geography.to_csv(data / "geo_cross_walk.csv", index=False)
    seed_households.assign(STUDY_AREA=1).to_csv(data / "seed_households.csv", index=False)
    tables["seed_persons"].to_csv(data / "seed_persons.csv", index=False)
    command = [sys.executable, "-m", "populationsim", "-c", configuration, "-d", data, "-o", output]
    done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    if done.returncode:
        raise RuntimeError(f"PopulationSim failed; its log is in {output}:\n{done.stdout[-3000:]}")
    (output / "pipeline.h5").unlink(missing_ok=True)  # its checkpoints, larger than all the rest

    # a row for each household, in zone order, with the survey household that it copies
    placed = pd.read_csv(output / "final_expanded_household_ids.csv")
    households = placed[["ZONE", "hh_id"]].rename(columns={"ZONE": "home_zone"})
    households = households.merge(seed_households, on="hh_id", how="left")
    households["sa1_code"] = households.home_zone.map(controls.sa1_code)
    households["household_id"] = np.arange(1, len(households) + 1)
    persons = households[["household_id", "home_zone", "hh_id"]].merge(tables["seed_persons"], on="hh_id")
    persons = persons.sort_values("household_id", kind="stable", ignore_index=True)
    persons["person_id"] = np.arange(1, len(persons) + 1)

    summary = pd.read_csv(output / "final_summary_ZONE.csv", index_col="id")
    reached = summary[[f"{name}_result" for name in names]].reindex(controls.index, fill_value=0)
    return households, persons, reached.set_axis(names, axis=1)


# -- What the controls don't give -------------------------------------------------------------------------------------


def draw_ages(persons: pd.DataFrame, zone_ages: pd.DataFrame, rng: np.random.Generator) -> None:
    """Add the `age` in single years, drawn within each survey age group in the proportions of the zone

    In each zone and group, primary students get the youngest ages, then secondary students, others, and last workers
    and tertiary students, with licence holders older within each. No one is left with a licence below its minimum age.
    """
    by_age = zone_ages.to_numpy(float)
    by_age += by_age.sum(axis=0) / by_age.sum()  # one person of the whole area's ages, for the zones without any
    order = np.select(
        [
            persons.student == 1,
            persons.student == 2,
            (persons.student == 3) | (persons.worker > 0),
            persons.age_lo < 10,
        ],
        [1, 2, 4, 0],
        3,
    )
    key = order + 0.5 * persons.licence + 0.5 * rng.random(len(persons))
    age = np.zeros(len(persons), int)
    zone_row = zone_ages.index.get_indexer(persons.home_zone)
    groups = persons.groupby([zone_row, persons.age_lo.to_numpy()]).indices
    for (row, start), index in groups.items():  # ty: ignore[not-iterable]
        index = index[np.argsort(key[index])]
        if start < by_age.shape[1]:
            share = np.cumsum(by_age[row, start : start + 5])
            quantiles = (np.arange(len(index)) + rng.random()) / len(index)
            age[index] = start + np.searchsorted(share / share[-1], quantiles)
        else:
            age[index] = rng.integers(start, start + 5, len(index))
    persons["age"] = np.where(persons.student == 3, np.maximum(age, MINIMUM_TERTIARY_AGE), age)
    persons["licence"] = persons.licence.where(persons.age >= MINIMUM_LICENCE_AGE, 0)


def largest_remainder(n: int, shares: np.ndarray) -> np.ndarray:
    """Integers in the proportions of `shares` that add up to n"""
    exact = n * shares / shares.sum()
    result = np.floor(exact).astype(int)
    result[np.argsort(result - exact, kind="stable")[: n - result.sum()]] += 1
    return result


def draw_industries(persons: pd.DataFrame, zone_industries: pd.DataFrame, rng: np.random.Generator) -> None:
    """Give the workers an `industry` in the proportions of their zone and sex; those of the survey keep theirs while
    the zone has places left in it"""
    industry = np.full(len(persons), -1)
    reported = persons.industry.to_numpy()
    employed = persons[persons.worker > 0]
    for (zone_id, sex), group in employed.groupby(["home_zone", "sex"]):
        row = zone_industries.loc[(sex, zone_id)].to_numpy()
        if not row.sum():
            row = zone_industries.loc[sex].sum().to_numpy()
        places = largest_remainder(len(group), row)
        for i in rng.permutation(group.index.to_numpy()):
            if reported[i] >= 0 and places[reported[i]] > 0:
                industry[i] = reported[i]
                places[reported[i]] -= 1
        rest = group.index.to_numpy()[industry[group.index] < 0]
        industry[rest] = rng.permutation(np.repeat(np.arange(len(places)), places))
    persons["industry"] = industry


def ipf(seed: np.ndarray, rows: np.ndarray, columns: np.ndarray, iterations: int = 50) -> np.ndarray:
    """Iterative proportional fitting of a two-way table to its margins"""
    table = seed.copy()
    for _ in range(iterations):
        table *= (rows / table.sum(axis=1).clip(1e-12))[:, None]
        table *= columns / table.sum(axis=0).clip(1e-12)
    return table


def top_income(region_incomes: pd.DataFrame) -> tuple[float, float]:
    """Shape and mean of the Pareto tail of the open band of incomes, from the last two bands of the whole area"""
    start, count = (region_incomes[column].to_numpy(float)[-2:] for column in ("weekly_income", "households"))
    shape = np.log(count.sum() / count[1]) / np.log(start[1] / start[0])
    return shape, start[1] * shape / (shape - 1)


def draw_incomes(
    households: pd.DataFrame,
    persons: pd.DataFrame,
    zone_incomes: pd.DataFrame,
    region_incomes: pd.DataFrame,
    rng: np.random.Generator,
) -> None:
    """Add the annual `income` of the households, by their type and number of workers

    In each zone, the joint distribution of the whole area is fitted to the zone's households by type and workers and
    to its incomes. An income is uniform in its band, and that of the open band is the mean of a Pareto tail.
    """
    joint = region_incomes[[f"{kind}_{n}" for kind in ("lone", "multi") for n in range(3)]].to_numpy(float).T
    start = region_incomes.weekly_income.to_numpy()
    by_band = zone_incomes.to_numpy(float)
    by_band[by_band.sum(axis=1) == 0] = region_incomes.households

    by_household = persons.groupby("household_id")
    several = by_household.size().to_numpy() > 1
    workers = persons.worker.gt(0).groupby(persons.household_id).sum().clip(upper=2).to_numpy()
    row_of = 3 * several + workers
    zone_of = zone_incomes.index.get_indexer(households.home_zone)
    band = np.zeros(len(households), int)
    for zone in np.unique(zone_of):
        index = np.flatnonzero(zone_of == zone)
        by_row = np.bincount(row_of[index], minlength=6)
        fitted = ipf(joint, by_row, len(index) * by_band[zone] / by_band[zone].sum())
        for row in np.flatnonzero(by_row):
            members = rng.permutation(index[row_of[index] == row])
            cumulative = np.cumsum(fitted[row])
            quantiles = (np.arange(len(members)) + rng.random()) / len(members)
            band[members] = np.searchsorted(cumulative / cumulative[-1], quantiles)

    weekly = rng.integers(start[band], np.append(start[1:], start[-1] + 1)[band]).astype(float)
    weekly[band == 0] = 0
    weekly[band == len(start) - 1] = top_income(region_incomes)[1]
    households["income"] = np.round(weekly * WEEKS)


# -- Results ----------------------------------------------------------------------------------------------------------


def write_population(
    households: pd.DataFrame, persons: pd.DataFrame, folder: Path, age_flags: dict[str, int] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write `households.parquet` and `persons.parquet` with the columns and types that simpletour reads

    `sa1_code` and `hts_household_id` say where a household is and which one of the survey it copies. `no_licence`
    lets mode choice penalise the minority without a licence, so that terms left out of the destination logsums describe
    licence holders.
    """
    households = households.assign(cars=households.cars.clip(upper=3))
    households = households.rename(columns={"hh_id": "hts_household_id", "home_zone": "home_zone_id"})
    households = households.astype(
        {"household_id": "int64", "home_zone_id": "int32", "income": "float64", "cars": "int8"}
    )
    households = households[["household_id", "home_zone_id", "income", "cars", "sa1_code", "hts_household_id"]]
    persons = persons.assign(no_licence=1 - persons.licence, PNUM=persons.groupby("household_id").cumcount() + 1)
    small = dict.fromkeys(["sex", "worker", "student", "industry", "licence", "no_licence"], "int8")
    persons = persons.astype({"person_id": "int64", "household_id": "int64", "PNUM": "int8", "age": "int16"} | small)
    persons = persons[["person_id", "household_id", "PNUM", "age", *small]]
    persons = persons.assign(**{name: (persons.age < age).astype("int8") for name, age in (age_flags or {}).items()})
    households.to_parquet(folder / "households.parquet", index=False)
    persons.to_parquet(folder / "persons.parquet", index=False)
    logger.info("synthetic population: %d households, %d persons", len(households), len(persons))
    return households, persons
