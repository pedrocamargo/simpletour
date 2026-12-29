"""The synthetic population as columns."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from simpletour._data.landuse import LandUse, check_numeric, read_table

if TYPE_CHECKING:
    from simpletour._data.settings import PersonTypeRule, Settings

# Household columns counted from the persons; they replace table columns of the same name
DERIVED_COLUMNS = ("hh_size", "adults", "children", "workers")
# The keys and the home zone, by ActivitySim's names, which no coefficient file may name; PopulationSim writes the zone
# in both files
ID_COLUMNS = {
    "household": ("household_id", "home_zone_id"),
    "person": ("person_id", "household_id", "PNUM", "home_zone_id"),
}
# The columns of the layout that population.columns may give other names in the files: the households', then the
# persons' but household_id
LAYOUT_COLUMNS = ("household_id", "home_zone_id", "income", "cars")
LAYOUT_COLUMNS += ("person_id", "PNUM", "age", "worker", "student", "industry")
# Without person_id, a person's is household_id * 100 + PNUM, and its tours' and trips' ids, person_id * 1000 + up to
# 999, stay in int64 for household ids up to this
MAX_HOUSEHOLD_ID = ((2**63 - 1) // 1000 - 99) // 100


def _require(ok: pd.Series, values: pd.Series, message: str) -> None:
    if not ok.all():
        raise ValueError(f"{message}: {values[~ok].iloc[0]}")


def _person_ids(pp: pd.DataFrame, where: str, names: dict[str, str]) -> pd.Series:
    """`person_id`, or else household_id * 100 + PNUM, which no order of the rows changes"""
    if "person_id" in pp or "person_id" in names:  # never formed where the settings name the file's
        check_numeric(pp, ("person_id",), where, names)
        return pp.person_id
    number, hh_id = names.get("PNUM", "PNUM"), names.get("household_id", "household_id")
    if "PNUM" not in pp:
        raise ValueError(
            f"{where}: missing column 'person_id', or {number!r}, the person's number in the household, to form it: "
            "PopulationSim writes its seed's number where output_synthetic_population.persons.columns lists it"
        )
    check_numeric(pp, ("PNUM",), where, names)
    _require(pp.PNUM.isin(range(1, 100)), pp.PNUM, f"{where}: {number} must be from 1 to 99, got")
    _require(pp.household_id <= MAX_HOUSEHOLD_ID, pp.household_id, f"{where}: {hh_id} too large to form person_id")
    return pp.household_id.astype(np.int64) * 100 + pp.PNUM.astype(np.int64)


def _applies(rule: PersonTypeRule, age: np.ndarray, worker: np.ndarray, student: np.ndarray) -> np.ndarray:
    """Where every condition of a rule of the person types holds"""
    holds = np.ones(len(age), bool)
    if rule.min_age is not None:
        holds &= age >= rule.min_age
    if rule.max_age is not None:
        holds &= age <= rule.max_age
    if rule.worker is not None:
        holds &= worker == rule.worker
    if rule.student is not None:
        holds &= student == rule.student
    return holds


def _numeric_columns(table: pd.DataFrame, ids: tuple[str, ...]) -> dict[str, np.ndarray]:
    numeric = table.drop(columns=list(ids), errors="ignore").select_dtypes(["number", "bool", "boolean"])
    return {str(name): values.to_numpy(np.float64, na_value=np.nan) for name, values in numeric.items()}


def check_columns(
    households: Path | pd.DataFrame,
    persons: Path | pd.DataFrame,
    named: Iterable[tuple[str, tuple[str, ...], str]],
    names: dict[str, str],
    integers: Iterable[tuple[str, tuple[str, ...], str]] = (),
) -> None:
    """Check that the household and person columns named by coefficient files are complete numbers

    Parameters
    ----------
    households, persons : Path or pandas.DataFrame
        The population tables, each read only if a column has to be looked up in it.
    named : iterable of (str, tuple of str, str)
        The coefficient file, the tables that may hold the column ("person", "household"; the first that does wins)
        and the column name.
    names : dict of str to str
        `population.columns`: the files' name of a column by simpletour's name of it.
    integers : iterable of (str, tuple of str, str), optional
        As `named`, the columns that must hold integers too.
    """
    paths = {"household": households, "person": persons}
    columns: dict[str, dict[str, np.ndarray]] = {}
    for (file, tables, name), integer in [*((n, False) for n in named), *((n, True) for n in integers)]:
        for table in tables:
            if table == "household" and name in DERIVED_COLUMNS:
                break
            if table not in columns:
                rows = read_table(paths[table], (), f"inputs.{table}s", names)
                columns[table] = _numeric_columns(rows, ID_COLUMNS[table])
            if name in columns[table]:
                values, where = columns[table][name], getattr(paths[table], "name", f"{table}s")
                if not np.isfinite(values).all():
                    raise ValueError(f"{where}: column {name!r}, named in {file}, has missing or infinite values")
                if integer and (values % 1).any():
                    raise ValueError(f"{where}: column {name!r}, named in {file}, must hold integers")
                break
        else:
            raise ValueError(f"{file}: unknown numeric {' or '.join(tables)} column {name!r}")


@dataclass
class Population:
    """Households sorted by id and their persons sorted by household then person id"""

    household_id: np.ndarray
    home_zone: np.ndarray
    hh_size: np.ndarray
    adults: np.ndarray
    children: np.ndarray
    workers: np.ndarray
    income: np.ndarray
    income_band: np.ndarray  # int8: the number of `population.income_bands` that the income reaches
    cars_synthetic: np.ndarray
    hh_columns: dict[str, np.ndarray]
    person_id: np.ndarray
    household_index: np.ndarray
    age: np.ndarray
    worker: np.ndarray
    student: np.ndarray
    industry: np.ndarray
    person_type: np.ndarray
    person_columns: dict[str, np.ndarray]

    @classmethod
    def read(
        cls, households: Path | pd.DataFrame, persons: Path | pd.DataFrame, landuse: LandUse, settings: Settings
    ) -> Population:
        """Read and validate the household and person tables

        Parameters
        ----------
        households, persons : Path or pd.DataFrame
            Parquet or CSV files, or tables; `settings._population_columns` gives the names of their columns that
            differ.

        Returns
        -------
        Population
            `hh_columns` holds every numeric household column plus `hh_size`, `adults`, `children` and `workers`
            derived from the persons; `person_columns` every numeric person column. Neither has the keys or the home
            zone.
        """
        names = settings._population_columns
        hh = read_table(households, ("household_id", "home_zone_id", "income", "cars"), "inputs.households", names)
        pp = read_table(persons, ("household_id", "age", "worker", "student", "industry"), "inputs.persons", names)
        hh_name, pp_name = (
            getattr(path, "name", key) for path, key in ((households, "households"), (persons, "persons"))
        )
        pp["person_id"] = _person_ids(pp, pp_name, names)
        hh = hh.sort_values("household_id", ignore_index=True)
        pp = pp.sort_values(["household_id", "person_id"], ignore_index=True)

        named = {column: names.get(column, column) for column in LAYOUT_COLUMNS}  # as the files name them
        where = hh_name
        _require(~hh.household_id.duplicated(), hh.household_id, f"{where}: duplicated {named['household_id']}")
        _require(hh.home_zone_id.isin(landuse.zone_ids), hh.home_zone_id, f"{where}: unknown {named['home_zone_id']}")
        _require(hh.cars >= 0, hh.cars, f"{where}: negative {named['cars']}")
        where = pp_name
        _require(~pp.person_id.duplicated(), pp.person_id, f"{where}: duplicated {named['person_id']}")
        _require(pp.household_id.isin(hh.household_id), pp.person_id, f"{where}: person without a household")
        _require(pp.age >= 0, pp.age, f"{where}: negative {named['age']}")
        _require(pp.worker.isin(range(3)), pp.worker, f"{where}: {named['worker']} must be 0, 1 or 2, got")
        levels, sectors = range(len(settings.school_levels) + 1), range(-1, len(settings.sectors))
        _require(pp.student.isin(levels), pp.student, f"{where}: unknown {named['student']} level")
        _require(pp.industry.isin(sectors), pp.industry, f"{where}: unknown {named['industry']}")
        _require((pp.worker == 0) | (pp.industry >= 0), pp.person_id, f"{where}: worker without an industry")

        household_index = pd.Index(hh.household_id).get_indexer(pp.household_id).astype(np.int32)
        age = pp.age.to_numpy(np.int16)
        worker = pp.worker.to_numpy(np.int8)
        student = pp.student.to_numpy(np.int8)

        def count(mask: np.ndarray) -> np.ndarray:
            return np.bincount(household_index[mask], minlength=len(hh)).astype(np.int16)

        hh_size, adults, children, workers = count(age >= 0), count(age >= 18), count(age < 18), count(worker > 0)

        if column := settings._person_type_column:
            if column not in pp:
                raise ValueError(f"{where}: missing column {column!r}")
            given, names = pp[column], settings.person_types
            if pd.api.types.is_numeric_dtype(given):  # the type's number in the names from 1, as ActivitySim's ptype
                known, person_type = given.isin(range(1, len(names) + 1)), given.to_numpy() - 1
            else:
                known, person_type = given.isin(names), pd.Index(names).get_indexer(given)
            _require(known, given, f"{where}: column {column!r}: not a person type's name or number")
            person_type = person_type.astype(np.int8)
        else:  # the first rule that applies
            *rules, last = settings._person_type_rules
            masks = [_applies(rule, age, worker, student) for rule in rules]
            person_type = np.select(masks, [rule.person_type for rule in rules], last.person_type).astype(np.int8)

        derived = dict(zip(DERIVED_COLUMNS, (hh_size, adults, children, workers), strict=True))
        income = hh.income.to_numpy(np.float64)
        return cls(
            household_id=hh.household_id.to_numpy(np.int64),
            home_zone=landuse.index(hh.home_zone_id.to_numpy()),
            hh_size=hh_size,
            adults=adults,
            children=children,
            workers=workers,
            income=income,
            income_band=np.searchsorted(settings.income_bands, income, side="right").astype(np.int8),
            cars_synthetic=np.minimum(hh.cars.to_numpy(), 3).astype(np.int8),
            hh_columns=_numeric_columns(hh, ID_COLUMNS["household"])
            | {name: values.astype(np.float64) for name, values in derived.items()},
            person_id=pp.person_id.to_numpy(np.int64),
            household_index=household_index,
            age=age,
            worker=worker,
            student=student,
            industry=pp.industry.to_numpy(np.int8),
            person_type=person_type,
            person_columns=_numeric_columns(pp, ID_COLUMNS["person"]),
        )

    def column(self, name: str, persons: np.ndarray) -> np.ndarray:
        """A person column, or else a household one, for each of `persons` (indices)"""
        if name in self.person_columns:
            return self.person_columns[name][persons]
        return self.hh_columns[name][self.household_index[persons]]

    def fixed_purposes(self, persons: np.ndarray) -> np.ndarray:
        """int8: the purpose of the one tour that each of `persons` makes regardless of tour frequency, -1 where it
        chooses"""
        return np.full(len(persons), -1, np.int8)

    def must_drive(self, persons: np.ndarray) -> np.ndarray:
        """bool: those of `persons` whose tours are all by car driver where their household has a car"""
        return np.zeros(len(persons), bool)

    def car_sufficiency(self, cars: np.ndarray) -> np.ndarray:
        """Logsum segment per household (int8): 0 no car, 1 fewer cars than adults, 2 at least one per adult"""
        return np.where(cars == 0, 0, np.where(cars < self.adults, 1, 2)).astype(np.int8)
