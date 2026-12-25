# Changelog

## 0.5.0 (unreleased)

The destination logsums are computed as the steps reach them, for as many purposes at a time as fit in the new
`logsum_memory` setting, in GiB (1 unless set, and one purpose at least), and are dropped once the tours have their
destinations. Results don't depend on it. A model whose logsums fit, as those of up to about 2,990 zones with six
purposes and one fare do, computes them in one call as before; a larger one holds part of them at a time, for more time
in the logsum step: a model of 4,000 zones holds three of its six purposes, for 0.96 GB less memory and about 6% more
time in that step. The kernel gathers the skims' return legs a strip of destinations at a time, with the same results,
which makes a call about 10% faster at 2,000 to 4,000 zones, with less memory, and a call for a group of purposes much
cheaper. A step prepares the model itself when the skims change, which `SkimStore.version` counts, so nothing has to be
called first.

The household and person tables are those that PopulationSim writes and ActivitySim reads, with ActivitySim's names for
the keys and the home zone, so a tool that shows those populations shows simpletour's. A persons table may leave out
`person_id`, as PopulationSim's output does: a person's id is then `household_id` × 100 + `PNUM`, the person's number in
the household from 1 to 99, which no order of the rows changes. The optional `population.columns` of the settings gives
the files' names of the layout's columns, such as `{home_zone_id: TAZ, PNUM: per_num}`, so that PopulationSim's CSV
files are read as they are.

Breaking changes:

- `DemandModel.logsums` and `compute_logsums` are gone. `destination_logsums(purpose)` gives the logsums of one purpose
  on the current skims and lot prices, which after a run are those it ended with, where `logsums` gave those it started
  with.
- `choose_tour_frequency` and `choose_tour_destinations` are merged into `choose_tours`.
- The households' home zone is `home_zone_id`; `home_zone` is no longer read.
- `sex` is no longer a required person column; the coefficient files can still name it like any other.
- `SyntheticPopulation.write` writes `synthetic_households.parquet` and `synthetic_persons.parquet`, with `home_zone_id`
  and `PNUM`, in place of `households.parquet` and `persons.parquet`.
- The Mount Isa example's households have `home_zone_id`, and its persons `PNUM`.

Work from home can have hybrid tiers, of some days a week at home, between commuting on every working day and working
from home full time. They are optional, named under `hybrid` in the `work_from_home` section of `work_location.yml`,
each with the terms of working from home full time and a `commute_probability`. Without them the model and its results
are as before. With them the choice is a multinomial logit, keyed so that a tier added at the end moves only the workers
who take it. A worker of a hybrid tier chooses a work zone, which counts against employment in shadow pricing and enters
car ownership as a commuter's does, and commutes on the simulated day with the tier's probability, by a keyed draw that
the feedback iterations and the scenarios of the same seed repeat: on a day at home they make no work tour. The person
choices of a model with tiers add `wfh_tier` and `commutes_today`, `load_long_term_decisions` reads `wfh_tier` back,
and calibration targets the shares of workers by tier in a new `work_from_home` section. `check_model` warns of a
positive `commute_logsum` of working from home.

Purposes can have any name. A purpose other than the six known ones gives its `code`, from 1 to 9 and unique, which keys
its draws and is its digit in the tour ids, and may take the usual work or school location, `usual_location: work` or
`school`, in a model without work or education: the steps read the usual locations, the accessibility purpose and the
person types from the settings. A model has at most nine purposes. `population.person_types` gives the model's own
person types, from typed rules on age, `worker` and `student`, the first that applies giving the type, or from a column
of the persons table with their names or their numbers from 1, so that an ActivitySim `ptype` column reads as it is;
without it, the eight types and rules of before. The coefficient files, fares and departure shifts name the model's
purposes and person types: entries for known ones that a model lacks are still checked and ignored, and others are
errors. `departure_surface` takes the model's person types, and `check_model` checks the work and school location of
whichever purposes go to them. `population.income_bands`, one or two limits of household income, puts each household
in an income band from 0 to 2.

`DemandModel.person_logsums()` gives the expected tours of every person and the utility of a tour by purpose, analytic
and without simulation noise, and `DemandModel.accessibility()` that utility by home zone, purpose and logsum segment.
`simpletour.consumer_surplus(base, scenario, by=("income_band", "purpose"))` gives the surplus of a scenario by the
logsum and the rule of half, in minutes of car time and in currency, by any of income band, purpose and home zone; the
purposes with `logsum: 0` use the mean logsum over the destination probabilities. `write_outputs(..., logsums=True)`
also writes `person_logsums.parquet`, with digests of the long-term decisions and destination utilities, and
`zone_accessibility.parquet`.

`SkimStore` counts its changes in `version`, which each call of a setter or of `load_state` raises by one. Its transit
arrays hold the transit groups in turn along their first axis, each with every transit period, and `set_transit` takes a
group's name in `group`, which a model with one group leaves out. In a model with bike-and-ride it also keeps the bike
distances from zones to stations and back, `bike_zs` and `bike_sz`, from the arrays of `set_active`, and saves them with
the state. A model with one transit group and no bike-and-ride has the arrays, saved files and results of before.
Internally, the kernels of the departure time and mode choice and of the logsums take the modes and nests as a table,
`Settings.mode_table`, filled from the settings, with the same results.

In the documentation:

- A new page, Welfare and accessibility, among the concepts, gives the definitions, the conditions for results without
  noise and an example on Mount Isa, with the references of Small and Rosen (1981), de Jong et al. (2007), Williams
  (1977) and Neuburger (1971)

## 0.3.0

Long-term and short-term decisions are separate, so that a scenario can keep the long-term ones of its base.
`DemandModel.long_term_decisions` makes the work from home, usual work and school zone and car ownership choices, and
the new `short_term_decisions` those of the tours, their destinations, times, modes and stops, and the trips.
`load_long_term_decisions`, or the optional `long_term_decisions` key of the settings, takes the household and person
choices that a run wrote; `run` and `calibrate` then make the short-term choices only, and `calibrate` refuses targets
of car ownership and of the distance to work or school. The shopping accessibility is computed with the destination
logsums.

Breaking changes:

- `choose_car_ownership` is gone: `long_term_decisions` chooses the cars too.
- `write_outputs` needs a folder, and takes a suffix for the file names.
- The settings key `output` and `Settings.output_folder` are gone, and a settings file with `output` doesn't load.
- The run module of the Mount Isa example writes the demand results to a `demand_results` folder in the folder of the
  active AequilibraE scenario, in files named by iteration such as `trips_iter_01.parquet`, with `convergence.csv` and
  `state.npz` of the last iteration, and every matrix to the `matrices` folder, in OMX: `demand_<period>_iter_01.omx`
  and the skims. It saves the assignment results in the scenario's results database as `traffic_<period>_iter_<nn>`, and
  no longer writes `link_flows_<period>.parquet`. `last_iteration_only` in the `feedback` section of `assignment.yml`,
  off by default, keeps only the last iteration.
- The run module makes the external trips and commercial vehicles in the run, from the new `vehicles` section of
  `assignment.yml`, which replaces `road.background`. OMX files of other vehicles go in `vehicles.matrices`.
- The run module is now several files, which import each other as the package `run`. `warm_start` takes the folder of a
  project or scenario, and `last_run` gives a model with the skims of its last run.
- The calibration targets of the Mount Isa example are in `development/`.

The run module also assigns the pedestrians, cyclists and passengers of the last iteration, and saves them as
`walk_<period>_iter_<nn>`, `bike_<period>_iter_<nn>` and `transit_<period>_iter_<nn>`. It can skim the timetable of the
project's transit database, and give cyclists a choice of routes by slope, traffic and turns.

Park-and-ride lots and kiss-and-ride stations are now alternatives of the departure time and mode choice itself, so
that a change to one only moves tours to or from it. The probabilities are the same, but the simulated results of
park-and-ride and kiss-and-ride tours change.

Results depend much less on how often a model has run on the same skims. Departure time and mode now prices full
park-and-ride lots within its step, until their expected use is within capacity, where it moved the prices once a run;
the optional `shadow_pricing` in `departure_mode.yml` has `max_iterations` and `tolerance`. A lot of unlimited capacity
that starts from a negative price no longer fails. A model without cars yet chooses the usual locations and cars twice
in its first run, the second time with its own cars instead of the synthetic ones, and so does the first iteration of
`calibrate`, which now matches `run`.

Person types can pay their own transit fare, such as a concession or a free ride: `fare.person_type` in the `skims`
section of the settings. It enters the mode choice of their tours and the logsums behind their usual locations, the
commute term of car ownership, tour frequency and destinations. Without it nothing changes. With it and a transit mode,
`DemandModel.logsums` repeats its five segments for every distinct fare, the general one first.

Transit fares can depend on fare zones: `fare.zones`, a mapping or a CSV or Parquet table of fares from one fare zone
to another, is added to the fare of each leg, by the `fare_zone` column of the land use and of the park-and-ride and
kiss-and-ride centroids, and person types can have tables of their own. Without it nothing changes.

`simpletour.model_diagram`, `departure_surface`, `values_of_time` and `distance_decay`, like `choice_tree`, read a
model's files without its population: they give its chain of steps as a Mermaid diagram, and its departure terms,
values of time and distance decay as DataFrames.

`simpletour.check_model` warns of parameters that load but are implausible, such as a positive time coefficient,
farther destinations that are more attractive, or a `time_scale` or `lot_scale` below 0.1, where single precision loses
accuracy, and `DemandModel` logs the warnings when it loads a model.

The new module `simpletour.synthesis` draws a synthetic population without a sample, for regions with only zone totals
and regional tables. `synthesise_population` matches each zone's households and persons exactly and, as the sample-free
methods of Gargiulo et al. (2010) and Barthelemy and Toint (2013) do, forms households from tables of household type and
size, relationship in the household by age and sex, and births by the mother's age, the last two optional: couples and
lone parents are adults, and children live with parents of a likely age. Work, study, industry, cars and income come
from their own tables, each per zone or for the whole region, with keyed draws and a fit report. It raises a
`ValueError` on persons in zones without households, unknown household types and rate rows that add up to more than 1.
A new docs section, Synthetic populations, says what to use with what data, describes the generator and compares it with
PopulationSim on the Mount Isa example; a new example shows it.

`synthesise_population` numbers households and persons within their zone, as `zone_id * 10**7 + n`, so a change to one
zone leaves the ids of the others, and with them their error terms, as they were.

A model whose stop purposes are all outside `purposes`, such as one of work tours only, now loads: a leg left without a
stop purpose of positive weight has no stops.

A base and its scenarios must share the seed: `save_state` stores it, and `write_outputs` puts it in the household and
person choices, so that `load_state` and `load_long_term_decisions` refuse those of another seed. States and choices
without a seed, such as those of earlier versions, load as before.

A wrongly specified file now raises a `ValueError` that names the file and the key where it raised other errors or
loaded silently: missing files, broken YAML, values of the wrong type, a candidate count that is negative, or 0 for an
enabled park-and-ride or kiss-and-ride, a key given twice, in calibration targets too, and a purpose without values in a
section that has no `all` (mode constants aside). Paths in `settings.yml` written with backslashes, as on Windows, now
read on every platform.

Two numerical errors are fixed: the single-precision logarithm in the destination logsums was wrong for very small
values, and destination choice with a negative `logsum` coefficient could choose an unreachable zone.

The `periods` table of the Mount Isa example's AequilibraE project has the eight periods of its settings, in seconds from
midnight, after the whole day.

In the documentation:

- The Model files page has a clickable map of the model, and so does the data flow of the Concepts page
- Each coefficient page draws the example model's parameters in a "Parameter views" section
- A new example, Parameter views, in a gallery category of its own for model parameters
- A new page, Explore your model, opens your own model folder in the browser: its map, parameter charts and values, and
  the model checks
- A new page, Checking a model, lists the errors and warnings, with the reason for each rule

## 0.2.0

simpletour is now the demand model and its calibration alone, behind one class, `simpletour.DemandModel`: it takes skims
and gives trips. Assignment, skimming and the demand and supply loop belong to the code around it, which in the Mount Isa
example is the run module of its AequilibraE project.

Breaking changes, with no aliases for the old names:

- `DemandModel` and its skim store `SkimStore` replace `model.entry`, `model.feedback`, `calibration` and the other
  modules, which are now private. `simpletour` also has `MODES`, `PERSON_TYPES` and `read_person_types`, which gives
  the person types of a synthetic population before there is a model.
- The package no longer depends on AequilibraE. The AequilibraE supply, the feedback loop, the demand OMX files, the
  link flows and `convergence.csv` are gone from it.
- The command lines `python -m simpletour.model.entry` and `python -m simpletour.calibration` are gone.
- The stations table is now the centroids table: `inputs.centroids` replaces `inputs.stations`, `centroid_id` replaces
  `station_id`, and `node_id` is gone, as the centroid id is the node. `pnr` and `knr` are optional (0), and `capacity`
  and `daily_cost` are needed only where `pnr` is 1. It may list centroids with neither, such as traffic generators.
- The settings section `stations` is now `transit_access`.
- The settings sections `aequilibrae` and `feedback` are no longer part of the settings file, and are errors there.
- The error terms of park-and-ride lots and kiss-and-ride stations are now keyed by the centroid id, the network node,
  where 0.1.0 keyed them by `station_id`. The lot and station id columns of the outputs (`pnr_lot_id`,
  `knr_out_station_id` and `knr_ret_station_id`) hold centroid ids.
- Skims are set with `model.skims.set_road`, `set_transit` and `set_active`, as arrays over all the centroids, walk and
  bike distances too.

A model whose 0.1.0 `station_id` differed from its `node_id` gets different lot and station draws, so its results can
differ. Everything else is unchanged on the same skims.

`DemandModel.landuse`, `coefficients` and `logsums` read the land use, the coefficient files with the model's
current values, and the destination logsums of the current skims. `simpletour.choice_tree` draws the nested logit
of departure time and mode of a purpose from a model's files, as a Mermaid diagram.

## 0.1.0

First release: a simple tour-based travel demand model, designed to be highly performant, easy to estimate and calibrate, and to serve the planning needs of most small-to-medium cities. It works well with AequilibraE 2.0.

- Usual work and school location, work from home, car ownership, tour frequency, tour destination, departure time and
  mode (with park-and-ride and kiss-and-ride) and intermediate stops, as multinomial and nested logit models
- Explicit error terms from a keyed hash, with the same results for any number of threads
- C++ kernels with OpenMP, behind Cython
- Feedback with AequilibraE's road assignment and skimming by period, using the method of successive averages
- Shadow prices for work and school locations and for park-and-ride lots
- YAML settings and coefficient files, and base-year calibration on fixed skims
- Calibration aids: special generator targets (trips arriving at chosen zones), road capacity, free-flow speed and
  delay parameters by link type, and the intrazonal skim ratio, all set in YAML
- Fixed background demand (such as external and commercial vehicle trips) assigned with the model's cars
- A model lives in its AequilibraE project and runs from its run module, `project.run["demand_model"]()` or `aeq`
- A small example model of Mount Isa (Queensland), built from open data, that ships with the package as such a project
- Tours and trips as Parquet, and demand as AequilibraE matrices
- Wheels for Windows, Linux and macOS, Python 3.11 to 3.14
