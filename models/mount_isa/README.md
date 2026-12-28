# Mount Isa example

A small example model of Mount Isa, Queensland, for simpletour (https://github.com/pedrocamargo/simpletour), built
from open data: 52 zones, base year 2021, an average weekday. It is an AequilibraE project:
simpletour makes the demand, AequilibraE 2.0 the skims and the assignment, and the code in `run/` joins them in a
feedback loop. It is not estimated, calibrated or validated for Mount Isa: the behaviour is transferred from the
Toowoomba model, and its results are illustrations.

It shows two ways to write a destination's distance term, in `demand_model/coefficients/tour_destination.yml`
([functional forms](https://pedrocamargo.github.io/simpletour/files/forms.html)): escort, personal business and social
tours have a piecewise-linear spline, the other purposes linear and log terms.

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

`demand_model/coefficients/`: estimated for the Toowoomba model on the Household Travel Survey, Toowoomba 2019-20, State of
Queensland (Department of Transport and Main Roads).

`development/calibration_targets.yml`: based on Australian Bureau of Statistics data, Census 2021, General Community
Profile, table G62.

## Also consulted, not reproduced

- TAFE Queensland, Mount Isa campus page: only the campus's street address.
- Mount Isa City Council, parking page: only the fact that parking has time limits and no fee.
