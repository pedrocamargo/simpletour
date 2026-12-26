# Changelog

## Unreleased

`inputs.landuse` can also be a table of a SQLite database, such as the zones layer of an AequilibraE project database,
written as a `database` and a `table`, or a list of files and tables whose columns join on `zone_id`. Every source needs
the same zones, and a column in two of them is an error. The database is read only with Python's own `sqlite3`, so no
dependency is added. `Settings.landuse_path` becomes `Settings.landuse_sources`, and `LandUse.read` takes the sources.

## 0.6.0 (unreleased)

Coefficients can be estimated from a household travel survey with Biogeme, in the new `simpletour.estimation`. A
`Survey` takes a model with skims and three tables, households, persons and tours, in the population layout with the
observed choices. `departure_time`, `mode_choice`, `tour_destination`, `work_location`, `school_location`,
`car_ownership` and `tour_frequency` each build the data of a step's likelihood with the step's own code, and
`tour_destination`, `work_location` and `school_location` can sample their alternatives. Work from home and stops are
not estimated, but transferred and calibrated.

A `Spec` says which places of a coefficient file, such as `utility.all.walk_time`, are free, tied or set, with `hats`
and `steps` as bases of the hour terms, and the choice of specification stays in the modeller's script. `estimate` first
checks that the likelihood at the files' values gives the engine's own log-probability of every observed choice, within
1e-4, and then runs Biogeme. `Result.write` puts the estimates into a copy of the coefficient files, which lose their
comments, loads it and compares, and leaves a file as it was where that fails. It raises where `calibrate` has changed
coefficients of the model that its files don't have. `DemandModel.read_coefficients` takes the coefficient files of a
folder in place of those of the settings.

The usual locations are estimated with the model's shadow prices as a fixed offset, so `work_location` and
`school_location` raise unless the long-term decisions have been made since the last `read_coefficients` or
`load_state`. The prices depend on the coefficients that are estimated, so `estimation.estimate_usual_location`
maximises a profile likelihood with SciPy: at every value of the coefficients the location choice is shadow priced to
convergence, and the robust standard errors count the response of the prices; it assumes well-converged skims. The
prices take up the terms of the zone alone, size weights and zone columns, which it refuses to estimate. With
`districts`, a land-use column of district ids, the two data functions estimate a constant per district at fixed
prices, which stands in for the zone effects that shadow prices capture in application and is not written to the
coefficient files.

Estimation also refuses a place that the data doesn't hold, `all` in data of one purpose, which would write over the
other purposes, a `time_scale` moved in `departure_time`, or in `mode_choice` for a purpose with
`person_type_departure` shifts, and basis hours out of order.

Only `Spec`, `check`, `biogeme`, `estimate` and `estimate_usual_location` need Biogeme, which is not a dependency.
Biogeme 3.3.5 needs Python 3.12 or newer and declares `pandas<3`, so there is no `simpletour[estimation]` extra: the
documentation shows how to install it with uv. CI has a job that installs it and runs the estimation tests.

Parking can be priced by the hour, and part of the workers can park free. Three optional keys of `skims`,
`parking_rate_column`, `parking_cap_column` and `free_parking_column`, name land-use columns: a rate per hour parked,
the most a tour pays of it, and the share of the workers with a job in the zone who pay no parking there. A car driver's
tour pays the rate times the hours from the outbound to the return hour, one at least, up to the cap, with the cost per
tour of `parking_cost_column`, both times the purpose's `parking_share`. It adds no coefficient. The charge enters every
hour pair, so it moves car drivers to other modes and to shorter stays, and through the destination logsums it reaches
work from home, the work and school locations, car ownership, tour frequency, tour destinations and the consumer
surplus. Passengers and stops pay nothing, and station lots keep their daily cost.

A free share applies to the tours of the purposes whose usual location is work: their logsum to a zone is the mean of
those with and without parking by the zone's share, and each worker then has a keyed draw at their work zone, which a
`free_parking` of 0 or 1 in the persons table replaces. `DemandModel.persons` and the person choices give
`free_parking`. In estimation, `departure_time` takes the hourly charge of each hour pair and `mode_choice` splits it
between the cost term and a fixed offset, and a survey can say in `free_parking` who parks free. A cap without a rate, a
negative rate or cap and a share outside 0 to 1 are errors, and `check_model` warns of parking settings that do not do
what they seem to. A model calibrated before its parking was priced needs calibrating again.

Calibration has three new targets. `mode_shares` can be given under `all`, as shares of the tours of every purpose
together, which move the mode's constants of every purpose; a mode can't have a target both there and under a purpose.
`work_from_home` can give `worked_at_home`, the share of workers at home on the day, as a census does, which moves the
constants of working from home and of every hybrid tier alike. `tour_durations`, the shares of a purpose's tours by the
hours from the outbound to the return departure, moves the duration terms.

`DemandModel.summary()` gives the tours, trips, person km, vehicle km and parking paid by purpose, mode and period, and
`write_outputs(..., summary=True)` writes it as `summary.parquet`. `simpletour.compare(base, scenario, by=("mode",))`
gives the differences of two models, summaries or summary files. `simpletour.elasticities(model)` changes road times,
the operating cost, tolls, parking prices, fares, transit in-vehicle time and transit waiting, one at a time by 10%,
runs the short-term steps, or with `long_term=True` the long-term ones too, and gives the arc elasticities of the
summary's measures by mode. Its skims are fixed, so an elasticity with congestion is a scenario run with feedback.

The example's run module has a new `elasticities`, which writes `elasticities.csv`. Its `demand_model` takes a
`coefficients` folder and writes the summary of every iteration, as `summary_iter_<nn>.parquet`, and its `calibrate`
takes `rounds`: each one after the first calibrates on the skims of a run with the coefficients of the one before. The
documentation has pages on estimation and on scenarios and elasticities, with an example of each.

Without the three parking keys, a model of 0.5 gives the same results in 0.6, bit for bit: tours, trips, household and
person choices, trip matrices, destination logsums, saved state and skims. This is verified on Windows x86-64, on Mount
Isa, a copy of Toowoomba and two generated regions.

## 0.5.0 (2026-12-26)

A model's modes and the tree of nests above them are its own. `modes` in the settings is a mapping of named modes, each
an instance of one of eight kinds, `car_driver`, `car_passenger`, `transit`, `park_and_ride`, `kiss_and_ride`, `walk`,
`bike` and the new `bike_and_ride`, with its nest, its code and the keys of its kind: the transit skims of its transit
legs (`skims`), the speed and range of a walk or bike mode (`speed_kmh` and `max_km`), the candidates, stations and lots
of a station-access mode, and the assignment classes of its trips (`assignment` and `access_assignment`). The new
`nests` names the nests, each with its parent and code, so nests can be of any depth and modes can hang from the root. A
model can have several modes of a kind, such as a bus and a rail mode, or a bike and an e-bike: they share the terms of
their kind and differ by their constants, skims, fares, speed, range, nest and stations. The codes are the modeller's,
1 to 99 for a mode and 0 to 99 for a nest. A mode named after its kind has the kind's code, and the nests `car`,
`transit` and `active` have 0, 1 and 2, unless they give another. A code keys the error terms of its mode or nest, so a
mode added to a model moves no other mode's draws. `departure_mode.yml` names the model's own modes and nests:
`nest_scale` has a scale for every nest, checked over the tree, and `constants` and `person_columns` are keyed by mode.

`skims.transit` names groups of transit skims, such as one per network of buses, light rail and rail, each with skims in
every transit period, which `SkimStore.set_transit` takes by `group`, and optionally with a complete fare of its own. A
transit leg rides one group and pays that group's fare, with no fare through from one group to another. A person type's
fare class is the list of its fares on the groups, and every fare class adds a set of destination logsums, as every
distinct fare did.

Each station-access mode has its own stations, the centroids with 1 in the column of its `stations` key, or of its name,
and its own number of `candidates`, the nearest stations that a home zone chooses from: by free-flow car time for
park-and-ride and kiss-and-ride, and by bike distance within the mode's range for bike-and-ride. A mode that parks has
its own lots, from the `capacity` and `daily_cost` columns that it names, priced for capacity apart from those of any
other mode. Bike-and-ride cycles to a station, parks the bike and rides transit beyond it, from the same station both
ways. Its bike leg is on the bike distances to and from the stations, from the arrays of `set_active`, at the mode's
speed and within its range; it needs no car or licence, and its bike parks have a limit and a cost only where it names
their columns. A station that the bike distances don't reach within the range is never a candidate of bike-and-ride, and
a model raises an error if it has to fix the candidates of bike-and-ride before it has the bike distances.

`cost` in `departure_mode.yml` can be a list of one value for each income band of `population.income_bands`, under `all`
or by purpose, so that the value of time depends on income. A model whose `cost` is the same in every band has one band
in the choices. Otherwise the bands are value-of-time bands: the tours of a household's persons take the `cost` of its
band in every money term, from operating costs to fares and the lots' daily cost. The destination logsums have the
segments of every band, which multiplies their memory, and every choice that reads them takes those of the person's
band. The car matrices come by band, as `<class>_vot1` to `<class>_vot3`, so that the road assignment can give each band
its own value of time, the tours and trips have `vot_band`, `values_of_time` gives a row per purpose and band, and the
welfare's currency is over the `cost` of each person's band. Income bands count from 1 wherever they are shown: in
`vot_band`, in the names of the matrices and in the `income_band` of `person_logsums`, `consumer_surplus` and
`values_of_time`.

The `mode` of the tours and trips is the mode's code: `DemandModel.modes` gives the names by code, and `tours.parquet`
and `trips.parquet` carry them in their metadata, as JSON under `modes`. The trips go to the assignment classes of their
mode, numbered from 1 in the trips' `assign_class` (0 where they are not assigned), and `trip_matrices` gives a matrix
of each class, by name; the class of a kiss-and-ride mode's `access_assignment` holds the trips of its unsimulated
driver. Stops follow the kind of the tour's mode: those of a transit mode weigh the skims of its group, and those of a
walk or bike mode stay within its range. `save_state` keeps the lot prices and candidates by mode, with the bike
distances to the stations in a model with bike-and-ride. A warm start takes the road skims only, so a scenario that adds
bike-and-ride warm-starts from a base without it.

On the same skims and seed, a model of 0.3 written in the new layout, with its modes in their order of 0.3 and the codes
3, 4 and 5 for walk to transit, park-and-ride and kiss-and-ride, gives the results of 0.3 bit for bit: tours, trips,
household and person choices, trip matrices, destination logsums and saved state. This is verified on Windows x86-64, on
Mount Isa, a copy of Toowoomba and two generated regions with park-and-ride, kiss-and-ride, lots that fill, fares by
person type and fare zones. Neither the Windows nor the x86-64 Linux wheels are built with fused
multiply-add. The aarch64 Linux and macOS arm64 wheels are not verified: their compilers may fuse a multiplication
and an addition into one instruction, so the formulas that 0.5 rearranged may give results that differ in the last bits.

The destination logsums are computed as the steps reach them, for as many purposes at a time as fit in the new
`logsum_memory` setting, in GiB (2 unless set, and one purpose at least), and are dropped once the tours have their
destinations. Results don't depend on it. A model whose logsums fit, as those of up to about 4,230 zones with six
purposes, one fare class and one band do, computes them in one call as before; a larger one holds part of them at a
time, for less memory and more time in the logsum step: at 5,000 zones the default holds four of its six purposes,
1.0 GB less. The kernel gathers the skims' return legs a strip of destinations at a time, with the same results, which
makes a call about 10% faster at 2,000 to 4,000 zones, with less memory, and a call for a group of purposes much
cheaper. A step prepares the model itself when the skims change, which `SkimStore.version` counts, so nothing has to be
called first.

The household and person tables are those that PopulationSim writes and ActivitySim reads, with ActivitySim's names for
the keys and the home zone, so a tool that shows those populations shows simpletour's. A persons table may leave out
`person_id`, as PopulationSim's output does: a person's id is then `household_id` × 100 + `PNUM`, the person's number in
the household from 1 to 99, which no order of the rows changes. The optional `population.columns` of the settings gives
the files' names of the layout's columns, such as `{home_zone_id: TAZ, PNUM: per_num}`, so that PopulationSim's CSV
files are read as they are; a column named there is read under the file's name only.

Breaking changes:

- `modes` is a mapping only. The list of mode names is no longer read, and with it go the fixed names `walk_transit`,
  `pnr` and `knr` and the `transit_access` section, whose candidates each station-access mode now gives.
  `simpletour.MODES` is gone: `DemandModel.modes` gives the names of the modes by code.
- `departure_mode.yml` names the model's modes and nests only: constants, person columns and nest scales of others are
  errors.
- The centroids table marks the stations of each station-access mode in its own column, and the lots of each mode that
  parks in the `capacity` and `daily_cost` columns that it names. `pnr` and `knr` are no longer read, and a
  station-access mode without a station is an error.
- The `mode` of the tours and trips is the mode's code, not its position among the modes.
- `out_station` and `ret_station`, with `out_station_id` and `ret_station_id`, the station of each leg of a
  station-access mode, replace `pnr_lot`, `knr_out_station` and `knr_ret_station` and their ids.
- `trip_matrices(period, classes=None)` replaces `trip_matrices(period, transit=True)`: a matrix of each assignment
  class that the modes name, in place of the fixed `car` and `transit`.
- `state.npz` has `lot_price_<mode>` and `candidates_<mode>` in place of `lot_price`, `pnr_candidates` and
  `knr_candidates`, so the lot prices and candidates of a state saved by 0.3 are not read, and `load_state` refuses a
  state without a seed, as those saved before 0.3 are.
- `DemandModel.logsums` and `compute_logsums` are gone. `destination_logsums(purpose)` gives the logsums of one purpose
  on the current skims and lot prices, which after a run are those it ended with, where `logsums` gave those it started
  with.
- `choose_tour_frequency` and `choose_tour_destinations` are merged into `choose_tours`.
- The households' home zone is `home_zone_id`; `home_zone` is no longer read.
- `sex` is no longer a required person column; the coefficient files can still name it like any other.
- `SyntheticPopulation.write` writes `synthetic_households.parquet` and `synthetic_persons.parquet`, with `home_zone_id`
  and `PNUM`, in place of `households.parquet` and `persons.parquet`.
- The Mount Isa example's households have `home_zone_id`, and its persons `PNUM`. Its settings declare its four modes
  and two nests, its `departure_mode.yml` has no `walk_transit` constants or `transit` scale, and its centroids table no
  `pnr` and `knr` columns.
- The example's run module takes the modes by code and the matrices by class: it assigns to the road the classes of the
  vehicle trips, each as the sum of its bands, finds transit by the modes' kind, reads and saves the transit skims of
  each group, as `skims_transit_<group>_<transit period>.omx` with several groups and with the files of each group in
  `transit.skims` of `assignment.yml`, and gives bike-and-ride the bike distances to and from the stations. A warm start
  takes the road skims only, and the external and commercial vehicles read the model's own land use, so a CSV land use
  runs too. A copy of the 0.3 run module doesn't run on 0.5.

Work from home can have hybrid tiers, of some days a week at home, between commuting on every working day and working
from home full time. They are optional, named under `hybrid` in the `work_from_home` section of `work_location.yml`,
each with the terms of working from home full time and a `commute_probability`. Without them the model and its results
are as before. With them the choice is a multinomial logit, keyed so that a tier added at the end moves only the workers
who take it. A worker of a hybrid tier chooses a work zone, which counts against employment in shadow pricing and enters
car ownership as a commuter's does, and commutes on the simulated day with the tier's probability, by a keyed draw that
the feedback iterations and the scenarios of the same seed repeat: on a day at home they make no work tour. The person
choices of a model with tiers add `wfh_tier` and `commutes_today`, `load_long_term_decisions` reads `wfh_tier` back, and
calibration targets the shares of workers by tier in a new `work_from_home` section. `check_model` warns of a positive
`commute_logsum` of working from home.

Purposes can have any name. A purpose other than the six known ones gives its `code`, from 1 to 9 and unique, which keys
its draws and is its digit in the tour ids, and may take the usual work or school location, `usual_location: work` or
`school`, in a model without work or education: the steps read the usual locations, the accessibility purpose and the
person types from the settings. A model has at most nine purposes. `population.person_types` gives the model's own
person types, from typed rules on age, `worker` and `student`, the first that applies giving the type, or from a column
of the persons table with their names or their numbers from 1, so that an ActivitySim `ptype` column reads as it is;
without it, the eight types and rules of before. The coefficient files, fares and departure shifts name the model's
purposes and person types: entries for known ones that a model lacks are still checked and ignored, and others are
errors. `departure_surface` takes the model's person types, and `check_model` checks the work and school location of
whichever purposes go to them. `population.income_bands`, one or two limits of household income, puts each household in
an income band from 1 to 3.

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
the state. With one transit group and no bike-and-ride, its arrays and saved skims are those of 0.3.

`check_model` checks a model of any modes and nests: the time terms and the stops by the kind of each mode, with
`bike_time` covering the bike leg of bike-and-ride, and the candidates of each station-access mode against its own
stations; it warns of a transit group whose skims no mode takes. `choice_tree` draws the declared tree, of any depth,
`model_diagram` counts the stations of each station-access mode and names the transit groups, and the Explore page shows
the modes and nests as the settings declare them, the stations of each station-access mode, the hybrid tiers of work
from home as columns and the fare tables of every transit group.

Calibration targets the shares of the model's own modes, by name, in `mode_shares` and in the `mode` of a zone target. A
constant's step is scaled by the scale of its mode's nest, or by 1 for a mode under the root, so that any tree
calibrates, and the calibrated constants are written under the modes' names. A mode that parks takes no step up while
every open lot of it that some zone has as a candidate has a price: its lots hold the mode's tours, and a higher
constant only lowered their prices by as much, so the constant grew with `max_iterations`. A purpose's share may then
stay below its target, as other purposes keep their spaces.

The kernels read the thread count once, and size their buffers and parallel regions from it: on Windows, another thread
of the process, such as one running a second model, could change the count in between and give a parallel region more
threads than buffers.

The synthesis writes cars, sex, worker, student, industry and the person attributes in the smallest integer type that
holds their codes, where codes above 127 wrapped. It refuses a rate table whose sex codes aren't those of `age_sex`, a
female code that isn't one of them, and a table by zone without a zone of the zones table, naming the table.

The Windows wheels carry the C++ and OpenMP runtime libraries of Visual C++ that the kernels need, `msvcp140.dll` and
`vcomp140.dll`, so simpletour imports on a machine without the Visual C++ Redistributable.

In the documentation:

- A new page, Modes and nests, among the model files: the kinds and their keys, the codes, the tree and its scales,
  transit groups, stations, assignment classes and outputs, with Mount Isa and a medium city as examples
- The pages of the settings, centroids, skims, departure time and mode, park-and-ride (now with bike-and-ride), feedback
  and calibration targets describe the new layout
- A new page, Welfare and accessibility, among the concepts, gives the definitions, the conditions for results without
  noise and an example on Mount Isa, with the references of Small and Rosen (1981), de Jong et al. (2007), Williams
  (1977) and Neuburger (1971)
- The Benchmarks page has the figures of 0.5, and those of the regions as the medium city, which
  `benchmarks/components.py --medium-city` runs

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
