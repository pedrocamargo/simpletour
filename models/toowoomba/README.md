# Toowoomba model

A tour-based model of Toowoomba, Queensland, for simpletour (https://github.com/pedrocamargo/simpletour): 350 zones and
12 external stations, base year 2021, an average weekday. It is an AequilibraE project: simpletour makes the demand,
AequilibraE 2.0 the skims and the assignments of cars, trucks, public transport and bicycles, and the code in `run/`
joins them in a feedback loop. **The bus timetable is of 2027**, not of the base year: Translink's feed as downloaded in
December 2026, on the service day 10 February 2027.

## What it has

- A synthetic population, work from home, usual work and school locations and car ownership.
- Tours of six purposes by car driver, car passenger, bus, walking and bicycle, with up to three stops a leg.
- Tours from work or school and back.
- Light, rigid and articulated commercial vehicles and external traffic, assigned with the residents' cars in eight
  periods; buses, paid parking and cyclists' route choice.

It uses these features of simpletour 0.7:

- [Distance splines](https://pedrocamargo.github.io/simpletour/files/forms.html) for the destinations of escort,
  shopping and social tours.
- [District terms](https://pedrocamargo.github.io/simpletour/files/tour-destination.html#districts): the zones have
  their SA2 in `district` (`inputs/districts.csv`), and usual places and tour destinations have a `same_district` term.
- [Up to three stops a leg](https://pedrocamargo.github.io/simpletour/files/stops.html) and
  [out-of-home tours](https://pedrocamargo.github.io/simpletour/files/out-of-home.html) (`out_of_home.yml`).
- A [distance term](https://pedrocamargo.github.io/simpletour/files/departure-mode.html) of walking, and departure and
  return hour terms by mode (`mode_departure.csv`).
- [Calibration targets](https://pedrocamargo.github.io/simpletour/files/calibration-targets.html) on, among others,
  tour durations, hours by mode, stops per leg, the purpose of trips' destinations, the length of walk trips,
  same-district shares and out-of-home tours.

## Where the parameters come from

The demand coefficients were estimated on the Household Travel Survey, Toowoomba 2019-20, of the Queensland Department of
Transport and Main Roads, and calibrated to it and to the Census, not to traffic counts
(`development/calibration_targets_all.yml`; `demand_model/coefficients/SOURCE`). Traffic counts give the external
traffic and calibrate the trucks and the road delay (`demand_model/`).

## Running it

With simpletour, AequilibraE 2.0 and PopulationSim installed (from GitHub: the 0.10.0 release on PyPI needs numpy
older than 2, `pip install "populationsim @ git+https://github.com/ActivitySim/populationsim@64449c8a0c34"`), from the
folder that holds this one:

```
aeq -p toowoomba run demand_model            # the synthetic population, then the model
aeq -p toowoomba run synthesise_population   # the population alone
aeq -p toowoomba run calibrate               # after a run: to development/calibrated/
```

A run makes the synthetic population first, from the tables of `inputs/population/`, and writes its results in
`demand_results/`, `matrices/`, `path_files/` and `results_database.sqlite`, which this folder doesn't include.

## Road network (ODbL 1.0)

The network database, `project_database.sqlite`, is licensed under the Open Database License (ODbL) 1.0,
https://opendatacommons.org/licenses/odbl/1-0/, **not** under the licence of the simpletour package. ODbL is
share-alike: a database adapted from it that you use publicly must be offered under the ODbL too.

It comes from the transportation theme of Overture Maps, release 2026-12-16.0, which derives from OpenStreetMap:

- © OpenStreetMap contributors. Available under the Open Database License.
- Data from TomTom.
- Overture Maps Foundation, https://overturemaps.org

It was cut to the study area, converted to an AequilibraE network with the posted speed limits and turn restrictions
of the segments, given zone and external station centroids with their connectors, and cleared of the links that no trip
would use. Links closed to cars (mostly footways, the sidewalks drawn beside city streets) were then taken out of the
walking network, except where a shortest walk between two zones still uses them when such links cost 20% more. Its zone polygons are ABS SA1s, and the slopes of its links
come from Geoscience Australia's elevation models (both CC BY 4.0, below). The zones' `rigid_truck_factor` triples
the rigid truck trips of the zones where few people live or work.

## Other data (CC BY 4.0)

Licence: https://creativecommons.org/licenses/by/4.0/. All of it was processed for this model.

The land use, in the `zones` layer of `project_database.sqlite`:

- Australian Bureau of Statistics: Australian Statistical Geography Standard (ASGS) 2021 and Census 2021.
- State of Queensland (Department of Education): state school enrolments, non-state school enrolments and school
  details of May 2020.
- University of Southern Queensland: annual report 2021 (CC BY 3.0 AU), for its enrolments.

`public_transport.sqlite`: State of Queensland (Translink), General Transit Feed Specification feed of Toowoomba.

`inputs/population/`, from which `run/population.py` makes the synthetic population with PopulationSim:

- Australian Bureau of Statistics: Census 2021 (the controls, ages, industries and incomes of the zones).
- State of Queensland (Department of Transport and Main Roads): Household Travel Survey, Toowoomba 2019-20 (the seed
  households and persons).

`inputs/districts.csv` and `district_flows.csv`: the surveyed tours between the SA2s of the study area, from the
Household Travel Survey, Toowoomba 2019-20, State of Queensland (Department of Transport and Main Roads).

`demand_model/external.yml` and `inputs/external_*.csv`: State of Queensland (Department of Transport and Main Roads),
traffic census for the state-declared road network, and traffic data averaged by hour of day and day of week, 2021.

Link slopes: Commonwealth of Australia (Geoscience Australia), SRTM 1 second hydro-enforced and LiDAR 5 m digital
elevation models.

`demand_model/coefficients/`: estimated and calibrated on the Household Travel Survey, Toowoomba 2019-20, State of
Queensland (Department of Transport and Main Roads), and the Census 2021 of the Australian Bureau of Statistics.

`development/calibration_targets_all.yml`: the same survey and Census.

## Parameters from publications

- Route choice of cyclists (`demand_model/cycling.yml`): Broach, Gliebe and Dill (2011), table 2.
- Commercial vehicle trip rates (`demand_model/commercial.yml`) and the rigid truck trips of a zone (`external.yml`):
  Federal Highway Administration, Quick Response Freight Manual (1996) and Quick Response Freight Manual II (2007).
  Their scales and `rigid_truck_factor` are fitted to the traffic counts.
- Passenger-car equivalents of trucks: Department of Transport and Main Roads, Cost-benefit Analysis Manual.
- Delay function of the roads: Akçelik (1991), Travel time functions for transport planning purposes.
