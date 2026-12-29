# Mount Isa example

A small example model of Mount Isa, Queensland, for simpletour (https://github.com/pedrocamargo/simpletour), built
from open data: 52 zones, base year 2021, an average weekday. It is an AequilibraE project:
simpletour makes the demand, AequilibraE 2.0 the skims and the assignment, and the code in `run/` joins them in a
feedback loop. It is not estimated, calibrated or validated for Mount Isa: the behaviour is transferred from the
Toowoomba model, and its results are illustrations.

## What it shows

Besides a tour-based model of six purposes, the example uses these features. None of its values was estimated on Mount
Isa data, and they are only roughly sensible there. Those from Toowoomba come from its model with simpletour 0.7,
estimated on the Queensland Household Travel Survey and calibrated to it and the Census; its bus is left out. The whole
study area is one SA2, so the districts are not areas of any authority: they are illustrative groupings made for the
example from the zones' shapes, the city west of the Leichhardt River, the city east of it and the outlying zones
(`inputs/districts.csv`).

| Feature | In `demand_model/coefficients/` | Values |
| --- | --- | --- |
| [Out-of-home tours](https://pedrocamargo.github.io/simpletour/files/out-of-home.html), from work or school and back | `out_of_home.yml` | Toowoomba's, rounded, without its bus; tours from school are very rare, as its survey has next to none |
| Up to [three stops a leg](https://pedrocamargo.github.io/simpletour/files/stops.html#number) | `max_per_leg` and `number` of `stops.yml` | the number constants of Toowoomba |
| [Departure hours by mode](https://pedrocamargo.github.io/simpletour/files/departure-mode.html#mode-departure) | `mode_departure.csv`, the car driver's | Toowoomba's |
| A [distance term of a mode](https://pedrocamargo.github.io/simpletour/files/departure-mode.html#distance) | `distance.walk` of `departure_mode.yml`, a spline from 1 km | Toowoomba's slope per km of walking beyond 1 km; the knot at 1 km is an assumption |
| [Spline](https://pedrocamargo.github.io/simpletour/files/forms.html) and linear plus log destination distance | `tour_destination.yml`: splines for escort, personal business and social tours | fitted to an earlier estimate of Toowoomba |
| Car ownership rising with income up to $150,000 a year, a spline | `terms.log_income` of `car_ownership.yml` | Toowoomba's slope; the cap, which binds for over a third of the households, is an assumption |
| Social tours by household income, in bands | `social.income` of `tour_frequency.yml` | assumptions, not from Toowoomba |
| [District terms](https://pedrocamargo.github.io/simpletour/files/tour-destination.html#districts): staying in the home district, and a river crossing | `same_district` and `district_pairs` of `tour_destination.yml`, shopping and social | assumptions; the shopping and social constants of `tour_frequency.yml` are lowered by 0.06 and 0.095, so that the terms don't add tours |

The other coefficients are transferred from an earlier estimation of the Toowoomba model, several of them calibrated too.

## Running it

With simpletour, AequilibraE 2.0 and PopulationSim installed (from GitHub: the 0.10.0 release on PyPI needs numpy
older than 2, `pip install "populationsim @ git+https://github.com/ActivitySim/populationsim@64449c8a0c34"`), from the
folder that holds this one:

```
aeq -p mount_isa run demand_model            # the synthetic population, then the model
aeq -p mount_isa run synthesise_population   # the population alone
```

A run makes the synthetic population first, from the tables of `inputs/population/`, and writes its results in
`demand_results/`, `matrices/` and `results_database.sqlite`, which this folder doesn't include.

## Road network (ODbL 1.0)

The network database, `project_database.sqlite`, is licensed under the Open Database License (ODbL) 1.0,
https://opendatacommons.org/licenses/odbl/1-0/, **not** under the licence of the simpletour package. ODbL is
share-alike: a database adapted from it that you use publicly must be offered under the ODbL too.

It comes from the transportation theme of Overture Maps, release 2026-12-16.0, which derives from OpenStreetMap:

- © OpenStreetMap contributors. Available under the Open Database License.
- Data from TomTom.
- Overture Maps Foundation, https://overturemaps.org

It was cut to the study area, converted to an AequilibraE network, given zone centroids with their connectors, and cleared of the links that no trip would use. Its zone polygons are ABS SA1s (CC BY 4.0, below).

## Other data (CC BY 4.0)

Licence: https://creativecommons.org/licenses/by/4.0/. All of it was processed for this model.

The land use, in the `zones` layer of `project_database.sqlite`:

- Australian Bureau of Statistics: Australian Statistical Geography Standard (ASGS) 2021 and Census 2021.
- State of Queensland (Department of Education): state school enrolments 2019, non-state school enrolments 2021, school
  details of May 2020 and the Spinifex State College campus page.
- State of Queensland (Department of Resources): Property address Queensland.
- State of Queensland (Department of Environment and Science): land use mapping (QLUMP).

`inputs/population/`, from which `run/population.py` makes the synthetic population with PopulationSim:

- Australian Bureau of Statistics: Census 2021 (the controls, ages, industries and incomes of the zones).
- State of Queensland (Department of Transport and Main Roads): Household Travel Survey, Toowoomba 2019-20 (the seed
  households and persons).

`demand_model/coefficients/`, but for the assumptions above: estimated for the Toowoomba model on the Household
Travel Survey, Toowoomba 2019-20, State of Queensland (Department of Transport and Main Roads).

`development/calibration_targets.yml`: based on Australian Bureau of Statistics data, Census 2021, General Community
Profile, table G62. `development/calibration_targets_features.yml` has its work mode shares, and assumed values.

## Also consulted, not reproduced

- TAFE Queensland, Mount Isa campus page: only the campus's street address.
- Mount Isa City Council, parking page: only the fact that parking has time limits and no fee.
