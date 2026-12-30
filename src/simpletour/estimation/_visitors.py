"""A visitor survey as a `Survey`, so that the data functions of the resident model estimate the visitors' files."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from simpletour._data.landuse import read_table
from simpletour.estimation._survey import Survey
from simpletour.visitors import _parties

if TYPE_CHECKING:
    from simpletour.visitors import VisitorModel


def visitor_tours(model: VisitorModel, trips: pd.DataFrame | str | Path) -> pd.DataFrame:
    """The tours from the lodging of a visitor survey's trips, for `visitor_survey`

    Parameters
    ----------
    model : VisitorModel
        Gives the purposes, whose order in the settings is their priority as a tour's primary purpose.
    trips : pandas.DataFrame, str or Path
        A table, or Parquet or CSV, of one row per trip, each party's in the order made: `party_id`; `purpose`, that of
        the place it goes to, a purpose of the model, `lodging` (for day visitors, the gateway they return to), or
        `gateway` for the trip of an arrival or departure;
        `destination_id`, a zone id; `mode`, a mode of the model; and `hour`, the clock hour it left. Optionally
        `weight`.

    Returns
    -------
    pandas.DataFrame
        One row per tour, the trips from the lodging back to it: `party_id`; `purpose`, `destination_id` and `mode` of
        the trip to the primary destination; `out_hour`, when the tour left the lodging; `ret_hour`, when it left the
        primary destination; and `weight` where the trips have it, that of the trip to the primary destination. A tour
        that ends at a gateway is one from the lodging; other trips to or from a gateway, and tours that end elsewhere,
        are left out.
    """
    numbers = ("party_id", "destination_id", "hour")
    trips = read_table(trips if isinstance(trips, pd.DataFrame) else Path(trips), numbers, "trips")
    if missing := [column for column in ("purpose", "mode") if column not in trips]:
        raise ValueError(f"trips: missing column {missing[0]!r}")
    purposes = model.settings.purposes
    known = [*purposes, "lodging", "gateway"]
    if (bad := ~trips.purpose.isin(known)).any():
        raise ValueError(f"trips: unknown purpose {trips.purpose[bad].iloc[0]!r}")
    trips = trips.sort_values("party_id", kind="stable").reset_index(drop=True)
    ends = trips.purpose.isin(["lodging", "gateway"])
    trips["tour"] = ((trips.party_id != trips.party_id.shift()) | ends.shift(fill_value=False)).cumsum()
    ended = trips.groupby("tour").purpose.transform("last").isin(["lodging", "gateway"])
    trips = trips[ended].copy()
    trips["next_hour"] = trips.groupby("tour").hour.shift(-1)
    trips["left"] = trips.groupby("tour").hour.transform("first")
    stays = trips[~trips.purpose.isin(["lodging", "gateway"])]
    priority = pd.Index(purposes).get_indexer(stays.purpose)
    primary = stays.iloc[np.lexsort((priority, stays.tour))].drop_duplicates("tour")
    primary = primary.drop(columns="hour").rename(columns={"left": "out_hour", "next_hour": "ret_hour"})
    columns = ["party_id", "purpose", "destination_id", "mode", "out_hour", "ret_hour"]
    if "weight" in trips:
        columns.append("weight")
    return primary[columns].reset_index(drop=True)


def visitor_survey(model: VisitorModel, parties: pd.DataFrame | str | Path, tours: pd.DataFrame | str | Path) -> Survey:
    """A visitor survey as the `Survey` that the data functions take, with each party as one household and person

    Then `car_ownership`, `tour_frequency`, `tour_destination`, `mode_choice` and `departure_time` estimate the
    visitors' coefficient files, on the zones and skims of the model, which are those of the surveyed region.

    Parameters
    ----------
    model : VisitorModel
        Of the surveyed region, with skims.
    parties : pandas.DataFrame, str or Path
        A table, or Parquet or CSV, of one row per party surveyed: `party_id`; `home_zone_id`, its lodging zone, or the
        gateway's for day visitors; `segment`, a segment or day visitors entry of visitors.yml; `adults` and
        `children`, or `party_size`, all then taken as
        adults; `car`, 1 with a hire car or a car of its own, else 0; and, where known, `party_type`, `lodging`,
        `nights`, `income`, `arrival_gateway` and `departure_gateway` (the gateway's name, empty for a party that didn't
        arrive or leave on the surveyed day) and `weight`. Other columns are not read: what parties differ by beyond
        these, such as the market they come from, is a segment.
    tours : pandas.DataFrame, str or Path
        `party_id`, `purpose` and `mode` (names), `destination_id`, `out_hour` and `ret_hour` (clock hours), and
        optionally `instance` and `weight`, as `Survey` takes tours; `visitor_tours` makes them from trips.

    Returns
    -------
    Survey
        Whose households and persons are both the parties. Day visitors without `car` have no weight in
        `car_ownership`, and those with `purposes` are not in the data of `tour_frequency`. The tours of day visitors
        with a car are by car driver in the model, so `mode_choice` drops those by another mode; `departure_time` takes
        the mode as observed.
    """
    table = read_table(
        parties if isinstance(parties, pd.DataFrame) else Path(parties), ("party_id", "home_zone_id"), "parties"
    )
    table = table.sort_values("party_id").reset_index(drop=True)
    if "adults" not in table:
        table["adults"] = table.party_size
    if "children" not in table:
        table["children"] = 0
    if "party_type" not in table:
        table["party_type"] = None
    if not table.party_id.is_unique:
        raise ValueError("parties: party_id repeats")
    population = _parties.population(table, model._visitors, model.settings, model._context.landuse)
    households = pd.DataFrame(
        {
            "household_id": population.household_id,
            "home_zone_id": table.home_zone_id,
            "income": population.income,
            "cars": population.cars_synthetic,
            "weight": population.hh_columns["weight"],
        }
    )
    persons = households[["household_id", "weight"]].assign(
        person_id=population.person_id, age=40, worker=0, student=0, industry=-1, segment=table.segment
    )
    if not isinstance(tours, pd.DataFrame):
        tours = read_table(Path(tours), ("party_id",), "tours")
    survey = Survey(model, households, persons, tours.rename(columns={"party_id": "person_id"}))
    survey._population = population  # the same parties in the same order, with their composition
    survey.weights["households"] *= population.hh_columns["no_car"] == 0  # who make no choice of a car
    return survey
