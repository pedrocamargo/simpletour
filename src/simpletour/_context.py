"""State shared by the model steps of one demand model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from simpletour._data.containers import Tours, Trips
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
    # Destination logsums of the current skims, float32 (zones, purposes, logsum segments, zones): _steps.logsums
    logsums: np.ndarray = _empty(np.float32)
    shopping_accessibility: np.ndarray = _empty(np.float64, (0, 5))  # (zones, logsum segments): of the logsums step
    # Distance terms of the location choices, float32 (2, zones, zones), of the current skims: _steps.destination
    od_terms: np.ndarray | None = None
    # Step 1, per person: zone index; -1 not a worker (or not a student); -2 works from home full time
    work_zone: np.ndarray = _empty()
    school_zone: np.ndarray = _empty()
    # and the tier of work from home: 1 full time, 2 onwards the hybrid tiers, 0 for everyone else (_steps.location)
    wfh_tier: np.ndarray = _empty(np.int8)
    # Step 2, per household: cars 0..3 (3 = 3 or more) and their car sufficiency
    cars: np.ndarray = _empty(np.int8)
    segment: np.ndarray = _empty(np.int8)
    # Steps 3-7 and the trip builder
    tours: Tours = field(default_factory=lambda: Tours.empty(0))
    trips: Trips = field(default_factory=lambda: Trips.empty(0))
    # For calibration, from _steps.departure_mode.run(ctx, expected=True): sums of the tours' probabilities by purpose,
    # "mode" float64 (purposes, modes), "out_hour" and "ret_hour" float64 (purposes, hours from day_start)
    expected_departure: dict[str, np.ndarray] = field(default_factory=dict)
    # Carried between runs as warm starts: "work" (sectors, zones), "school" (levels, zones)
    shadow_prices: dict[str, np.ndarray] = field(default_factory=dict)
    fixed_long_term: bool = False  # steps 1 and 2 were loaded: `DemandModel.run` and calibration leave them

    def location_segment(self) -> np.ndarray:
        """Car sufficiency per household for the location choices: synthetic cars until step 2 has run or been loaded"""
        if self.segment.size:
            return self.segment
        return self.population.car_sufficiency(self.population.cars_synthetic)

    def person_segment(self, segment: np.ndarray, persons: np.ndarray | slice = slice(None)) -> np.ndarray:
        """Logsum segment of `persons`, from the car sufficiency of every household"""
        by_person = segment[self.population.household_index[persons]]
        under_age = self.population.age[persons] < self.settings.driving_age
        fare_class = self.settings.fare_class[self.population.person_type[persons]]
        return fare_class * N_LOGSUM_SEGMENTS + by_person + (N_SEGMENTS - 1) * (under_age & (by_person > 0))
