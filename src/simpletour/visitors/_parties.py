"""Visitor parties: the parties on the modelled day, drawn by zone, and the population that the steps run on.

A party is a household of one person record, its members travelling together. Draws are keyed by the seed and the zone
or the party, so a zone's parties, ids included, change little with other zones' lodging.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from simpletour._data.population import Population
from simpletour._engine import _rng
from simpletour.synthesis import MAX_ZONE_ID, ZONE_IDS
from simpletour.visitors._files import INCOME, LEGS

if TYPE_CHECKING:
    from simpletour._data.landuse import LandUse
    from simpletour._data.settings import Settings
    from simpletour.visitors._files import Visitors

# Step ids of the keyed draws, kept clear of those of _keys. Never renumber
_PARTIES = 40
_GATEWAY = {"arrival": 41, "departure": 42}
_HOUR = {"arrival": 43, "departure": 44}
_PURPOSE = 45
FIRST_ID = ZONE_IDS // 2  # a zone's parties count from here, apart from the ids of simpletour.synthesis


@dataclass
class Parties(Population):
    """A population of visitor parties: a party with a car has one for its members, and day visitors without `car`
    none"""

    tour_purpose: np.ndarray  # int8: that of the one tour of day visitors with `purposes`, -1 where tour frequency is

    def car_sufficiency(self, cars: np.ndarray) -> np.ndarray:
        cars[self.hh_columns["no_car"] != 0] = 0  # in place: whatever the choice
        return np.where(cars > 0, 2, 0).astype(np.int8)

    def fixed_purposes(self, persons: np.ndarray) -> np.ndarray:
        return self.tour_purpose[persons]

    def must_drive(self, persons: np.ndarray) -> np.ndarray:
        return self.hh_columns["day_visitor"][self.household_index[persons]] != 0


def _uniform(seed: int, step: int, ids: np.ndarray) -> np.ndarray:
    return _rng.uniforms(_rng.chooser_keys(seed, step, ids), _rng.alt_keys(np.zeros(1)))[:, 0]


def cells(visitors: Visitors) -> pd.DataFrame:
    """The kinds of party of the region, by segment, party type and lodging type, and the `parties` expected of each"""
    rows = []
    for segment, entry in visitors.segments.items():
        persons = visitors.nights[segment] * visitors.day_factor / 365
        for party_type, party in entry["parties"].items():
            adults, children = party["adults"], party["children"]
            parties = persons * party["share"] / (adults + children)
            kind = (segment, party_type, adults, children, entry["stay_nights"], entry["income"])
            rows += [(*kind, lodging, parties * share) for lodging, share in entry["lodging"].items()]
    for name, entry in visitors.day_visitors.items():
        for party_type, party in entry["parties"].items():
            adults, children = party["adults"], party["children"]
            parties = entry["persons"] * party["share"] / (adults + children)
            rows.append((name, party_type, adults, children, 0.0, entry["income"], None, parties))
    columns = ["segment", "party_type", "adults", "children", "nights", "income", "lodging", "parties"]
    return pd.DataFrame(rows, columns=columns)


def beds(visitors: Visitors, landuse: LandUse) -> np.ndarray:
    """float64 (zones, lodging types): the share of each lodging type's parties that lodge in each zone, its beds times
    `zone_factors` over their total"""
    factors = np.ones(len(landuse.zone_ids))
    for zone, factor in visitors.zone_factors.items():
        factors[landuse.index(np.array([zone]))[0]] = factor
    weights = np.column_stack([landuse.column(column) * factors for column in visitors.lodging.values()])
    total = weights.sum(axis=0)
    return weights / np.where(total > 0, total, 1)


def synthesise(visitors: Visitors, settings: Settings, landuse: LandUse) -> pd.DataFrame:
    """The parties of the day, one row each, in the order of their ids

    The expected parties of each zone, kind by kind, are rounded by systematic sampling with one draw of the zone.
    """
    kinds, zone_ids = cells(visitors), landuse.zone_ids
    if (zone_ids > MAX_ZONE_ID).any():
        raise ValueError(f"visitors: zone ids up to {MAX_ZONE_ID:,}, as their ids are built on them")
    share = beds(visitors, landuse)
    expected = np.zeros((len(zone_ids), len(kinds)))
    for i, lodging in enumerate(visitors.lodging):
        at = (kinds.lodging == lodging).to_numpy()
        expected[:, at] = np.outer(share[:, i], kinds.parties[at])
    for name, entry in visitors.day_visitors.items():
        at = (kinds.segment == name).to_numpy()
        expected[landuse.index(np.array([entry["zone"]]))[0], at] = kinds.parties[at]

    draw = _uniform(settings.seed, _PARTIES, zone_ids)
    number = np.diff(np.floor(np.cumsum(expected, axis=1) + draw[:, None]), axis=1, prepend=0.0).astype(np.int64)
    in_zone = number.sum(axis=1)
    zone = np.repeat(np.arange(len(zone_ids)), in_zone)
    kind = np.repeat(np.tile(np.arange(len(kinds)), len(zone_ids)), number.ravel())
    count = np.arange(len(zone)) - (np.cumsum(in_zone) - in_zone)[zone]
    parties = kinds.drop(columns="parties").iloc[kind].reset_index(drop=True)
    parties.insert(0, "party_id", zone_ids[zone] * ZONE_IDS + FIRST_ID + count + 1)
    parties.insert(1, "home_zone_id", zone_ids[zone])
    travel(parties, visitors, settings)
    return parties


def travel(parties: pd.DataFrame, visitors: Visitors, settings: Settings) -> None:
    """Draw which parties arrive and leave on the day, through which gateway and, where it has hours, when

    Of the parties of a segment, a gateway has its share of `arrivals` or `departures` over `stay_nights`. The hours are
    indices from day_start, -1 for those that the gateway mode choice draws.
    """
    ids, names = parties.party_id.to_numpy(), list(visitors.gateways)
    segment = pd.Index(list(visitors.segments)).get_indexer(parties.segment)  # -1: day visitors
    stay = np.array([entry["stay_nights"] for entry in visitors.segments.values()])
    for leg in LEGS:
        share = np.array([gateway[f"{leg}s"] for gateway in visitors.gateways.values()])
        upto = np.cumsum(share) / stay[:, None]  # (segments, gateways)
        gateway = (_uniform(settings.seed, _GATEWAY[leg], ids)[:, None] >= upto[segment]).sum(axis=1)
        gateway[(gateway == len(names)) | (segment < 0)] = -1
        hour = np.full(len(ids), -1, np.int8)
        draw = _uniform(settings.seed, _HOUR[leg], ids)
        for g, name in enumerate(names):
            if (weights := visitors.gateways[name][f"{leg}_hours"]) is not None:
                at = gateway == g
                hour[at] = np.searchsorted(np.cumsum(weights) / weights.sum(), draw[at], side="right")
        parties[f"{leg}_gateway"] = pd.Categorical.from_codes(gateway, names)
        parties[f"{leg}_hour"] = hour


def population(parties: pd.DataFrame, visitors: Visitors, settings: Settings, landuse: LandUse) -> Parties:
    """The population of a table of parties in the order of their `party_id`, of synthesis or of a survey

    Its household columns, which coefficient files may name, are those of `hh_columns` below.
    """
    n = len(parties)

    def codes(column: str, known: list[str]) -> np.ndarray:
        found = pd.Index(known).get_indexer(parties[column])
        if (bad := (found < 0) & parties[column].notna().to_numpy()).any():
            raise ValueError(f"parties: unknown {column} {parties[column][bad].iloc[0]!r}")
        return found

    def values(column: str, default: float) -> np.ndarray:
        if column not in parties:
            return np.full(n, default, float)
        return parties[column].fillna(default).to_numpy(float)

    segment = codes("segment", visitors.names)
    adults, children = (parties[column].to_numpy(np.int16) for column in ("adults", "children"))
    size = adults + children
    income = values("income", INCOME)
    columns = {
        "hh_size": size,
        "adults": adults,
        "children": children,
        "workers": np.zeros(n),
        "party_size": size,
        "has_children": children > 0,
        "nights": values("nights", 0),
        "income": income,
        "day_visitor": parties.segment.isin(visitors.day_visitors).to_numpy(),
        "no_car": parties.segment.isin([n for n, e in visitors.day_visitors.items() if not e["car"]]).to_numpy(),
        "gateway_car": parties.segment.isin([n for n, e in visitors.segments.items() if e["gateway_car"]]).to_numpy(),
        "party_type": codes("party_type", visitors.party_types),
        "lodging": codes("lodging", list(visitors.lodging)) if "lodging" in parties else np.full(n, -1),
        "weight": values("weight", 1),
    }
    for leg, name in zip(LEGS, ("arriving", "departing"), strict=True):
        columns[name] = values(name, 0) if f"{leg}_gateway" not in parties else parties[f"{leg}_gateway"].notna()
    ids = parties.party_id.to_numpy(np.int64)
    zeros = np.zeros(n, np.int8)
    purpose = np.full(n, -1, np.int8)
    draw = _uniform(settings.seed, _PURPOSE, ids)
    for name, entry in visitors.day_visitors.items():
        if shares := entry["purposes"]:
            at = (parties.segment == name).to_numpy()
            upto = np.cumsum([shares.get(p, 0) for p in settings.purposes])
            purpose[at] = np.searchsorted(upto / upto[-1], draw[at], side="right")
    return Parties(
        household_id=ids,
        home_zone=landuse.index(parties.home_zone_id.to_numpy()),
        hh_size=size,
        adults=adults,
        children=children,
        workers=np.zeros(n, np.int16),
        income=income,
        income_band=np.searchsorted(settings.income_bands, income, side="right").astype(np.int8),
        cars_synthetic=values("car", 0).astype(np.int8),
        hh_columns={name: np.asarray(value, np.float64) for name, value in columns.items()},
        person_id=ids,
        household_index=np.arange(n, dtype=np.int32),
        age=np.full(n, 40, np.int16),
        worker=zeros,
        student=zeros,
        industry=np.full(n, -1, np.int8),
        person_type=segment.astype(np.int8),
        person_columns={},
        tour_purpose=purpose,
    )
