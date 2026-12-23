"""State shared by the model steps within one run."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from simpletour.data.containers import Tours, Trips
from simpletour.terms import N_SEGMENTS

if TYPE_CHECKING:
    from simpletour.data.landuse import LandUse
    from simpletour.data.population import Population
    from simpletour.data.settings import Coefficients, Settings
    from simpletour.data.skims import SkimStore
    from simpletour.data.stations import Stations


def _empty(dtype: type = np.int32, shape: int | tuple[int, ...] = 0) -> np.ndarray:
    return field(default_factory=lambda: np.empty(shape, dtype))


@dataclass
class ModelContext:
    """A run's settings, coefficients, inputs, skims and stations, and the choices the steps add to them"""

    settings: Settings
    coefficients: Coefficients
    landuse: LandUse
    population: Population
    skims: SkimStore
    stations: Stations
    iteration: int = 1  # feedback iteration, from 1

    # What the steps fill; empty until then
    # Destination logsums of this iteration, float32 (zones, purposes, logsum segments, zones): steps.logsums
    logsums: np.ndarray = _empty(np.float32)
    # Distance terms of the location choices, float32 (2, zones, zones), of this iteration: steps.destination
    od_terms: np.ndarray | None = None
    # Step 1, per person: zone index; -1 not a worker (or not a student); -2 works from home full time
    work_zone: np.ndarray = _empty()
    school_zone: np.ndarray = _empty()
    # Step 2, per household: simulated cars 0..3 (3 = 3 or more) and their car sufficiency
    cars: np.ndarray = _empty(np.int8)
    segment: np.ndarray = _empty(np.int8)
    shopping_accessibility: np.ndarray = _empty(np.float64, (0, 5))  # (zones, logsum segments): step 2, read by step 3
    # Steps 3-7 and the trip builder
    tours: Tours = field(default_factory=lambda: Tours.empty(0))
    trips: Trips = field(default_factory=lambda: Trips.empty(0))
    # For calibration, from steps.departure_mode.run(ctx, expected=True): sums of the tours' probabilities by purpose,
    # "mode" float64 (purposes, modes), "out_hour" and "ret_hour" float64 (purposes, hours from day_start)
    expected_departure: dict[str, np.ndarray] = field(default_factory=dict)
    # Carried across feedback iterations as warm starts: "work" (sectors, zones), "school" (levels, zones)
    shadow_prices: dict[str, np.ndarray] = field(default_factory=dict)

    def __repr__(self) -> str:  # `aeq run` prints what a run function returns
        return f"ModelContext({len(self.tours):,} tours, {len(self.trips):,} trips)"

    def location_segment(self) -> np.ndarray:
        """Car sufficiency per household for the location choices: synthetic cars until step 2 has run once"""
        if self.segment.size:
            return self.segment
        return self.population.car_sufficiency(self.population.cars_synthetic)

    def person_segment(self, segment: np.ndarray, persons: np.ndarray | slice = slice(None)) -> np.ndarray:
        """Logsum segment of `persons`, from the car sufficiency of every household"""
        by_person = segment[self.population.household_index[persons]]
        under_age = self.population.age[persons] < self.settings.driving_age
        return by_person + (N_SEGMENTS - 1) * (under_age & (by_person > 0))
