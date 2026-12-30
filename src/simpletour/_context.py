"""State shared by the model steps of one demand model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from simpletour._data.containers import OutOfHomeTours, Tours, Trips
from simpletour._terms import N_LOGSUM_SEGMENTS, N_SEGMENTS

if TYPE_CHECKING:
    from simpletour._data.centroids import Stations
    from simpletour._data.landuse import LandUse
    from simpletour._data.population import Population
    from simpletour._data.settings import Coefficients, Settings, ZoneFares
    from simpletour._data.skims import SkimStore


def _empty(dtype: type = np.int32, shape: int | tuple[int, ...] = 0) -> np.ndarray:
    return field(default_factory=lambda: np.empty(shape, dtype))


@dataclass
class ModelContext:
    """A model's settings, coefficients, inputs, skims and stations, and the choices the steps add to them"""

    settings: Settings
    coefficients: Coefficients
    landuse: LandUse
    population: Population
    skims: SkimStore
    stations: Stations
    centroid_ids: np.ndarray  # int64[N]: the zones, then the other centroids
    zone_fares: ZoneFares | None = None  # fares between fare zones, where the settings give them

    # What the steps fill; empty until then
    # Destination logsums of the current skims and lot prices for the purposes `logsum_purposes` (indices), float32
    # (zones, purposes held, logsum segments, zones): the start of `logsum_buffer`, held by _steps.logsums.need
    logsums: np.ndarray = _empty(np.float32)
    logsum_purposes: tuple[int, ...] = ()
    logsum_buffer: np.ndarray = _empty(np.float32)
    # Kept from the logsums until the tours have destinations (_steps.logsums): by usual location, "work" or "school",
    # the logsums at the zones that later steps read, float32 (persons with that zone, car sufficiencies), or None until
    # their purpose's logsums go; by the index of a purpose without a usual location, float64 (zones, logsum segments),
    # its accessibility, and where its terms differ by income band or person type, float64 (term segments, zones, logsum
    # segments)
    usual_logsum: dict[str, np.ndarray | None] = field(default_factory=dict)
    accessibility: dict[int, np.ndarray] = field(default_factory=dict)
    term_accessibility: dict[int, np.ndarray] = field(default_factory=dict)
    skims_version: int = -1  # the `SkimStore.version` that the above and `od_terms` are of; -1: none yet
    # Basis functions of the location choices' distance and time terms over the current skims, by road field and form,
    # by road field and form, the basis functions, float32 (zones, zones): _steps.destination.od_basis
    od_terms: dict[tuple, list[np.ndarray]] = field(default_factory=dict)
    # By mode with a distance term in departure_mode.yml: the term and what it adds to a tour by home and destination,
    # float32 (zones, zones), over the current skims (_steps.departure_mode.distance_terms)
    mode_distance: dict[str, tuple[dict, np.ndarray]] = field(default_factory=dict)
    # The accessibility measures of the settings by name, float64 [Z], of this demand iteration (_steps.measures)
    measures: dict[str, np.ndarray] = field(default_factory=dict)
    measures_current: bool = False  # the logsum ones were computed since the last departure-mode choice
    # Step 1, per person: zone index; -1 not a worker (or not a student); -2 works from home full time
    work_zone: np.ndarray = _empty()
    school_zone: np.ndarray = _empty()
    # and the tier of work from home: 1 full time, 2 onwards the hybrid tiers, 0 for everyone else (_steps.location)
    wfh_tier: np.ndarray = _empty(np.int8)
    # Step 2, per household: cars 0..3 (3 = 3 or more) and their car sufficiency
    cars: np.ndarray = _empty(np.int8)
    segment: np.ndarray = _empty(np.int8)
    # Steps 3-8 and the trip builder
    tours: Tours = field(default_factory=lambda: Tours.empty(0))
    out_of_home: OutOfHomeTours = field(default_factory=lambda: OutOfHomeTours.empty(0))
    trips: Trips = field(default_factory=lambda: Trips.empty(0))
    # What each out-of-home tour of step 8 could take, by calibration measure: "out_of_home_hours", the purpose of its
    # anchor tour and bool (tours, hours from day_start), and "out_of_home_mode_shares", its purpose and bool (tours,
    # modes)
    out_of_home_open: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    # For calibration, from _steps.departure_mode.run(ctx, expected=True): sums of the tours' probabilities by purpose,
    # "mode" float64 (purposes, modes), "out_hour" and "ret_hour" float64 (purposes, hours from day_start), "duration"
    # float64 (purposes, hours)
    expected_departure: dict[str, np.ndarray] = field(default_factory=dict)
    # Carried between runs as warm starts: "work" (sectors, zones), "school" (levels, zones)
    shadow_prices: dict[str, np.ndarray] = field(default_factory=dict)
    # Step 1 has shadow priced the zones with these coefficients, as the estimation of the usual locations needs
    current_shadow_prices: bool = False
    fixed_long_term: bool = False  # steps 1 and 2 were loaded: `DemandModel.run` and calibration leave them

    @property
    def bands(self) -> int:
        """The VoT bands of the departure-time and mode choice: the income bands, or one where they share their cost"""
        return self.coefficients.departure_mode.cost_by_band.shape[1]

    def band(self, households: np.ndarray | slice = slice(None)) -> np.ndarray | None:
        """The VoT band of each of `households`, its income band, int8; None with one band"""
        return self.population.income_band[households] if self.bands > 1 else None

    def person_segment(self, segment: np.ndarray, persons: np.ndarray | slice = slice(None)) -> np.ndarray:
        """Logsum segment of `persons`, from the car sufficiency of every household

        (VoT band * fare classes + fare class) * 5 + the segment of the car sufficiency and the person's age.
        """
        household = self.population.household_index[persons]
        by_person = segment[household]
        under_age = self.population.age[persons] < self.settings.driving_age
        fare_class = self.settings._fare_class[self.population.person_type[persons]].astype(np.int32)  # wider than int8
        own = fare_class * N_LOGSUM_SEGMENTS + by_person + (N_SEGMENTS - 1) * (under_age & (by_person > 0))
        if (band := self.band(household)) is None:
            return own
        return own + band.astype(np.int32) * len(self.settings._fares) * N_LOGSUM_SEGMENTS  # wider than int8
