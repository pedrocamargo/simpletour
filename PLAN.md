# Simple-tour demand model: design

A simple tour-based demand model designed to be highly performant, easy to estimate and calibrate, and to serve the
planning needs of most small-to-medium cities: person-level discrete choices, run as a microsimulation on a synthetic
population with explicit error terms, built as a separate package that works well with AequilibraE: it can sit on an
AequilibraE project and feed its assignment. Its structure is not too dissimilar from the Dutch LMS and Sydney's STM
(home-based tours with one primary destination, plus detours), rather than ActivitySim's activity-based chain. The
focus is application speed and memory: 4,000 zones and 8 time periods in under 20 GB.

This note records the design and its reasons. The contracts between the modules are in [INTERFACES.md](INTERFACES.md),
and every input file is documented in the Model files section of the
[documentation](https://pedrocamargo.github.io/simpletour/).

## Destination choice prototype

A numba prototype benchmark (24 threads, synthetic data, 3,000 zones, 1M choosers) backs the destination-choice design:

| Kernel | Time | ns per chooser-zone pair per thread |
| --- | --- | --- |
| Per pair, Gumbel with two logs | 3.11 s | 24.9 |
| Grouped by (origin, segment), two logs | 3.05 s | 24.4 |
| Grouped, bound test | 0.71 s | 5.7 |
| Grouped, bound test, one hash mix per pair | 0.19 s | 1.5 |
| Inverse CDF, ungrouped (Monte Carlo, for reference) | 0.64 s | 5.1 |

- With the same hash, the grouped and bound-test kernels make exactly the same choices as the per-pair kernel (100% of
  1M), with 3.86 exact Gumbel draws per chooser out of 3,000 zones. The one-mix hash draws different errors with the
  same distribution: zone shares within 0.00021 of the four-mix run.
- Keyed draws reproduce MNL probabilities: shares [0.1363 0.2249 0.3707 0.1011 0.1670] (one-mix hash
  [0.1367 0.2247 0.3706 0.1013 0.1666]) against [0.1364 0.2250 0.3709 0.1011 0.1666] over 2M draws.
- Raising one zone's size term by 0.5 moved 0.68% of choosers with keyed errors, all to that zone. Inverse CDF on the
  same random numbers moved 21%, and 20.3% switched between zones the change never touched.

## Decisions

| Topic | Decision |
| --- | --- |
| Structure | Simple tours plus detours, seven models. No day pattern, household interactions, joint tours, escorting, subtours or activity scheduling |
| Choice models | MNL and nested logit throughout. Destination choice, not gravity |
| Population | Every person of a synthetic population is simulated |
| Error terms | Explicit Gumbel errors from a counter-based hash of (seed, step, chooser key, alternative key): never stored, never redrawn |
| Zones | One zone system, the project's zones. Destination choice enumerates every zone; no sampling of alternatives |
| Heterogeneity in destination choice | Utilities vary between persons only through discrete segments (purpose, car sufficiency, sector or school level), so one utility row serves every chooser of an (origin, segment) group |
| Time periods | 8 periods in the target model, fewer by configuration. Departure-time choice over outbound/return period pairs (36 for 8 periods), built on hourly elemental alternatives so any period definition gives consistent results |
| Memory | 4,000 zones and 8 periods in under 20 GB including assignment; 64 GB is the ceiling |
| Speed | C++ kernels with OpenMP behind Cython, built with meson-python like AequilibraE. No numba or JAX at run time |
| Packaging | A separate package that depends on AequilibraE 2.0. Engine kernels and model steps ship together, as wheels for Windows, Linux and macOS |
| Feedback | MSA on road skims, updated in place as each period's new skims arrive |
| Park-and-ride and kiss-and-ride | Stations are centroids in the road and transit graphs. Each tour chooses among the k stations nearest its home zone, with k a setting |
| Parameters | YAML: a settings file and one coefficient file per step. CSV only for tables that are genuinely large |
| ActivitySim | Not a dependency: 1.6.0 needs pandas < 3 and AequilibraE 2.0 needs pandas ≥ 3, and its components take a `workflow.State` that carries its whole config and data model. Borrowed: the idea of canonical tour and trip ids |
| Tools around the model | PopulationSim, or any synthesiser, for the population; Biogeme or larch for estimation. None is a dependency of the package: they exchange files with the model, and the examples run them in the notebooks' environment |

The purposes and modes are fixed in the code (`keys.PURPOSES`, `terms.MODES`); the settings choose among them.

## Model structure

The whole chain reruns in every feedback iteration, starting with the destination logsums (below). Fixed errors mean a
choice only moves when its utilities move.

**Long term**

1. **Usual work and school location.** Workers first choose whether they work from home full time (binary logit on
   the commute destination logsum and person terms); commuters then choose a work zone. Students choose a school zone
   by level (such as primary, secondary and tertiary). MNL over all zones: size terms (employment by sector, enrolment
   by level), mode-choice logsum, distance terms, intrazonal constant. Shadow prices on the size terms match zonal
   employment and enrolment, rescaled at each update to the workers who don't work from home. In the first feedback
   iteration the logsum segment uses the synthetic household's cars; from the second on, the cars simulated in the
   previous iteration.
2. **Car ownership.** Households choose 0, 1, 2 or 3+ cars. MNL on household composition, income, density, the
   workers' logsums to their usual work zones and the home zone's shopping accessibility.

**Daily, per person**

3. **Tour frequency.** Per purpose, a chain of binary logits: at least one tour, then another, up to the purpose's
   maximum. Purposes go in the order of the settings, such as work, education, escort, shopping, personal business,
   social and recreation, and tours already chosen enter the later models. A destination logsum links tour-making to
   accessibility and congestion: for work and education, to the usual location; for the other purposes, over all
   destinations from the home zone. Work tour frequency covers telework days.
4. **Tour destination.** Work and education tours go to the usual location. Other purposes: MNL over all zones with
   size terms by purpose, the purpose's mode-choice logsum for the person's segment, distance terms and an intrazonal
   constant.
5. **Departure time.** A pair of outbound and return periods, return not earlier than outbound: 36 pairs for 8 periods.
   - The elemental alternatives are hour pairs (outbound hour h1, return hour h2 ≥ h1). A period pair's preference
     term aggregates them (Ben-Akiva and Lerman's aggregation of elemental alternatives):
     τ ln Σ over h1 ∈ p, h2 ∈ q, h2 ≥ h1 of exp((α_out[h1] + α_ret[h2] + δ(h2 − h1)) / τ), with hourly constants α,
     a duration function δ in hours and τ the scale of the period pairs within a mode (`time_scale`). The hour pairs
     are leaves of the mode node and share its scale, so where skims don't differ between periods, the period
     definition doesn't change the shares. It is a table of one value per period pair for each purpose and person type,
     computed once (and again for a tour whose person already has tours placed), so coefficients estimated by hour
     apply to any period definition, including fewer periods.
   - Each leg's utility takes the skims of its own period (outbound from origin to destination, return back), so
     congestion, time-varying tolls and service levels reach the timing choice, and congested peaks lose tours to their
     shoulders.
   - The outbound and return hours are drawn jointly given the chosen period pair, from the same hour-pair terms
     over τ (keyed draw), for dynamic assignment and reporting.
   - A person's tours are placed one after the other. A tour must return by the hour a placed tour leaves, or leave
     from the hour it returns; period pairs with no feasible hour pair are unavailable.
6. **Tour mode.** Car driver, car passenger, transit with walk access, park-and-ride, kiss-and-ride, walk and bike,
   nested as car, transit and active. Steps 5 and 6 are one nested logit over (period pair, mode), simulated as one
   utility maximisation (see Explicit error terms). The tree nests mode over time (root → mode nests → modes → period
   pairs), which lets destination logsums be computed by decomposition; time over mode would need a logsum kernel of
   its own. Households without a car have no car driver or park-and-ride, and neither do persons under the driving age,
   in their tours and in their destination logsums.
7. **Detours.** Stops per tour (none or one on each leg: 4 alternatives). Stop purpose from a table by tour purpose and
   leg, drawn with keyed errors (argmax of ln p + ε). Stop location by MNL over all zones on the tour mode's added
   impedance (O→S + S→D − O→D) with size terms by stop purpose. Stop trips take the tour mode and the leg's period.
   Park-and-ride and kiss-and-ride tours make no stops.

**Park-and-ride and kiss-and-ride**

- **Stations are centroids.** Park-and-ride lots and kiss-and-ride drop-off points are centroids of their own in the
  road and transit graphs, from one station table (node, coordinates, capacity, daily cost, and whether it serves
  park-and-ride, kiss-and-ride or both). Legs to and from a station are skimmed directly, with no zone approximation,
  which matters most in large zones.
- **Park-and-ride:** a lot choice sits under the park-and-ride alternative: MNL over the tour's candidate lots on the
  car leg O→lot and transit leg lot→D in the outbound period, transit D→lot and car lot→O in the return period, and the
  parking cost. The same lot serves both legs. Candidates are the k nearest lots to the home zone by free-flow car time,
  with k a setting, fixed at the start of a run so the sets don't change between feedback iterations; a tour costs at
  most k lots × 36 period pairs. Lot capacity uses a one-sided shadow price (only where expected use exceeds
  capacity), updated once per feedback iteration. Trips: car driver O→lot and transit lot→D, reversed on return.
- **Kiss-and-ride:** no car is left behind, so each leg chooses its drop-off station on its own (separable logsums),
  among the home zone's k nearest kiss-and-ride stations (a separate setting, fixed the same way), with no parking cost
  or capacity. The unsimulated driver's car trips (home → station → home on each kiss-and-ride leg) are added to car
  demand; escort tours are defined without drop-offs at stations, so the two don't double count.
- **Lot and station sub-choices:** the park-and-ride and kiss-and-ride leaves carry the logsum over their candidates;
  once the mode is chosen, the lot or stations are drawn with keyed errors.
- **Skims:** the road and transit skims cover zones and stations together. The store keeps the zone × zone block plus
  the zone → station and station → zone blocks, and drops station × station.
- **AequilibraE:** the road graph is prepared with zones and stations as centroids, each station a node of the project
  with connectors. The transit OMX skims list the stations with the zones.

**Output:** tours, and one row per trip (person, tour, leg, origin, destination, period, departure hour, mode,
purpose). Car driver trips are vehicle trips, so no occupancy factors; the other modes are person trips. Commercial Vehicles,
external and visitor demand stay outside the model: fixed matrices, which can be assigned with the model's cars, or
models of their own.

**Logsum segments:** purpose × car sufficiency (no car; fewer cars than adults; at least one car per adult), and for
persons under the driving age the last two again without car driver and park-and-ride: five segments. An income band
can be added if estimation supports it.

**Destination logsum** (steps 1 to 4): the full departure-time and mode logsum, over all period pairs and modes, for
the origin, logsum segment and purpose, with departure and duration terms by purpose only (not person type) at this
level. It is computed once per feedback iteration and stored as float32 (origins × purposes × logsum segments × zones:
1.9 GB at 4,000 zones and 6 purposes), which serves location, car ownership, frequency and destination choice.

## Explicit error terms

- **Draws.** Per chooser, K = mix(seed ⊕ mix(step ⊕ mix(chooser key))); per alternative, A = mix(alternative key + γ);
  U = mix(K ⊕ A) on (0, 1) and ε = −ln(−ln U). One 64-bit mix per pair. A draw depends on nothing else: chunking,
  thread count, processing order, running a subset and adding zones all leave it unchanged.
- **Keys.** Step ids are fixed integers and never renumbered. Chooser keys come from the population's own ids:
  household for car ownership; person for location and frequency; (person, purpose, instance) for tours;
  (person, purpose, instance, leg) for stops. Alternative keys are zone ids, not indices, for destinations, and fixed
  codes elsewhere. A choice that flips upstream only changes that person's later draws.
- **Nested logit** is simulated as one utility maximisation (McFadden's construction):
  U = V + λ_parent·ε + Σ over ancestor nests m of λ_m·ln S_m. Here S_m is a positive stable variate with index
  λ_m/λ_parent(m), drawn from two keyed uniforms (Kanter's representation). Improving one alternative then only
  attracts choosers to it. Simulating top-down reproduces the probabilities but moved 3% of choosers between untouched
  alternatives in a prototype test. Nest and alternative keys don't collide.
- **Consequences.** Demand is a deterministic function of skims, inputs and seed. Shadow prices, calibration and the
  demand–supply loop converge without Monte Carlo chatter, and scenario differences are policy effects. Absolute
  results still depend on the seed, so base-year checks compare a few seeds.

## Skims

Periods are defined per region; the target has 8, for example 03–06, 06–07, 07–08, 08–09, 09–15, 15–17, 17–19, 19–03.

| Source | Skims | Matrices at 8 periods |
| --- | --- | --- |
| `TrafficAssignment` per period: `skim_congested(fields)` only, with `TrafficClass(skimming=...)` left empty | congested time, distance, toll (zero without tolls) | 24 |
| Transit, per transit period: OMX files | in-vehicle time, waiting time, walking time (access, egress and transfers), boardings | 32 with 8 transit periods |
| Graph skims of the walk and bike modes (or the road free-flow distance), once | distance | 2 |

- `TrafficClass(skimming=...)` would skim every iteration into an array per assignment state; `skim_congested` alone
  returns time, cost and the requested fields once.
- Transit skims come from OMX files, one per transit period, as AequilibraE 2.0.0 has no transit assignment to skim
  them with. Transit periods can be fewer than demand periods.
- **Availability and intrazonal rules.** Transit is unavailable where boardings are zero or a component isn't finite,
  and always intrazonally. Road, walk and bike intrazonal values come from a rule: `intrazonal_ratio` (half unless set)
  times the smallest value to another zone, field by field.
- **MSA blend:** S ← S + (new − S)/k where both are finite; the new value where only it is finite; unavailable where
  the new value isn't finite.
- Transit skims don't depend on transit demand (no crowding), so they are skimmed once. The model doesn't assign
  transit: it writes each period's transit demand, for assignment outside the loop. With crowding, the loop would have
  to assign and skim transit in every iteration.
- Fares aren't skimmed (fares only appear in GTFS import and export), so a fare rule works from boardings and road
  distance: a flat fare, plus an amount per extra boarding and per kilometre.

## Memory

Estimated budget for 4,000 zones, 8 periods, 5M persons; a float32 matrix is 64 MB.

| Item | Size |
| --- | --- |
| Skims, 58 float32 matrices | 3.7 GB |
| Detour factor matrices for car, transit, walk and bike, one period at a time (below) | 0.5 GB |
| Zone → station and station → zone skim blocks (200 stations, 7 skims, 8 periods) | 0.4 GB |
| Synthetic population, columnar (5M persons, 2M households) | 0.4 GB |
| Tours and trips, columnar (6M tours, 15M trips) | 1.0 GB |
| Demand matrices for the period being assigned | 0.5 GB |
| Skims arriving from AequilibraE for one period (road and transit, float64, zones and stations) | 1.4 GB |
| Destination logsums for the iteration, float32 | 1.9 GB |
| AequilibraE assignment, one period at a time | 2–4 GB, to be measured |
| Python and libraries | 1 GB |
| **Total** | **about 13–15 GB** |

The loop also keeps each period's car demand of the previous iteration, in float32, for its demand change (0.6 GB),
and the logsums hold transit leg utilities between stations and zones while they are computed (0.3 GB).

- Tour-level departure-time and mode utilities are never stored: each tour's are built inside the kernel.
- The feedback loop averages skims (MSA) in place: each period's new skims are blended into the stored float32 skims
  as they arrive, so averaging needs no second copy beyond the period in transit, already counted above.
- Levers if needed: transit skims on 4 service periods (−1.0 GB), float16 skims (−1.9 GB). At 64 GB the same design
  fits about 8,000 zones (skims 14.8 GB in float32).

## Performance

Target: 4,000 zones, 8 periods and 5M persons run the whole chain in under a minute per feedback iteration on a
24-thread workstation, so the loop's time is the assignment's. At the prototype's 1.5 ns per pair per thread, a
destination step over 1–2 × 10^10 chooser-zone pairs takes about 1 s.

- **C++ kernels, OpenMP, Cython bindings**, compiled with meson-python, the toolchain AequilibraE uses for its own. They
  parallelise over groups and choosers with no locks; results are identical for any thread count.
- **Group, then enumerate.** Choosers are sorted by (origin, segment); each group's utility row and its exponentials
  are computed once and reused by every chooser in the group.
- **Bound test.** Alternative j can beat the current best value B only if U_j > exp(−e^(V_j − B)) ≥ 1 − e^(V_j − B).
  With w_j = e^(V_j − Vmax) stored per group, the check is one multiply and a compare; the exact Gumbel is computed
  for the few alternatives that pass (3.9 of 3,000 per chooser in the prototype). Same choices, no logs per pair.
- **Detour factorisation.** For detours, w_j = S_j · X[O, j] · X[j, D] with X = exp(β · impedance), β ≤ 0, for the
  tour mode and period, kept with its transpose so both reads are contiguous: two multiplies per pair, no exponentials.
  Built one period at a time. Valid while the detour utility is linear in one impedance per mode with one β. X is
  float32 but the products are taken in double, so long tours don't underflow to all-zero rows.
- **Destination logsum rows** are the largest cost per iteration: 24,000 (origin, purpose) rows × 4,000 zones × 180
  alternatives, shared by the five segments, is about 2 × 10^10 leaves. The kernel doesn't loop over them: for each mode
  it builds the sum over period pairs from per-period exponentials of the outbound and return legs.
- **Departure time and mode** per tour: one gather of each skim per period and leg (O→D outbound, D→O return), then
  180 alternatives (36 pairs × 5 modes; 252 with park-and-ride and kiss-and-ride, plus their lot and station
  choices) and one utility maximisation with keyed nest and leaf draws. Persons are simulated by home zone, so that
  consecutive ones read the same skim rows.
- **Iterate on expectations, simulate once.** Shadow prices (locations and lots) are adjusted on expected values, then
  choices are simulated once with keyed errors. Calibration takes mode and departure-hour shares from expected values
  too, and the other measures from the simulation, which the keyed errors make deterministic. Expected values are
  reduced in a fixed order, so results stay identical across thread counts.
- **Columnar data.** Persons, tours and trips are column arrays (Parquet on disk, numpy in memory); pandas only at the
  edges. Skims are float32 zone × zone arrays shared with the kernels without copies.
- **SIMD.** Inner loops are written for the compiler to vectorise (the rare bound-test passes fall back to scalar
  code); explicit SIMD (for example Highway) only where profiling asks for it. The prototype used LLVM with
  host-native instructions; the package is compiled for x86-64-v2 by default (the meson option `x86_64_baseline`), and
  an x86-64-v3 build with MSVC makes the destination logsums about 20% faster.
- **JAX or GPU for application:**
  - The candidate is destination choice over all zones, a dense chooser × zone argmax.
  - With the bound test it already runs at about 1 s per step on CPU at the target size, against minutes of
    assignment per iteration, so a GPU would save little.
  - JAX's GPU support on Windows goes through WSL2 (native Windows is CPU only), and XLA would add a large dependency
    and compile times.
  - Not planned. The kernel interface (group rows, chooser keys, offsets) stays narrow so a GPU backend can be added
    if a much larger zone system appears; the keyed hash is integer arithmetic, so a GPU version would draw the same
    errors (log implementations differ, so only near-ties could flip).

## Integration with AequilibraE

- **Inputs:** land use (households, employment by sector, enrolment by level, parking cost and any other column the
  files name), households, persons and stations as Parquet or CSV files named by the settings, and the settings and
  coefficient files (see Parameters). Zone ids are the node ids of the zone centroids in the project's networks.
- **Skims:** road skims go in memory from `TrafficAssignment` into the float32 store, aligned by zone index, with no
  OMX round trip. Transit skims come from OMX files.
- **Outputs:** tours, trips and the household and person choices as Parquet, demand by period as OMX files (car vehicle
  trips and transit person trips), the link flows of each period's last assignment, the convergence measures, and the
  averaged skims and shadow prices.
- **Orchestration:** a model is its project. Its code, in `run/__init__.py` and listed under `run:` in
  `parameters.yml`, calls simpletour, so it runs as `project.run["demand_model"]()`; its files are in `demand_model/`.
- **Feedback loop:** free-flow skims → demand → assignment and skimming of each period → MSA on skims (iteration k
  blends the new skims in with weight 1/k) → demand, until the demand-weighted change in skims and the change in demand
  fall below thresholds, or at the largest number of iterations. Reported link flows are those of the last assignment.
- **Capacity factors:** periods differ in length, so each has a factor in the settings that turns hourly link capacity
  into period capacity for static assignment.

## Package

`simpletour` is a separate package under AequilibraE's licence (MIT with the added clause), at
<https://github.com/pedrocamargo/simpletour>. It depends on AequilibraE 2.0 for projects, matrices, assignment and
skims, supports the same Python versions (3.11–3.14), and inherits pandas ≥ 3 and numpy ≥ 2.4.6. CI tests against
AequilibraE from PyPI with synthetic transit skims.

- **Engine:** C++ kernels with OpenMP and Cython bindings: keyed draws, MNL and nested-logit simulation, destination
  choice with its expected values, stop location, destination logsums and departure-time and mode choice, and skim
  averaging. Trips go into demand matrices with numpy (exact integer counts).
- **Model:** the seven steps, utility definitions, coefficient loading, the feedback loop and calibration.
- **Build:** meson-python; wheels for Windows (MSVC OpenMP), Linux and macOS (libomp) built in CI.
- **Examples:** the package ships a small model of Mount Isa (`simpletour.examples`), which the documentation is built
  on. Tests and benchmarks generate a region of their
  own (`tests/region.py` and `tests/region_files/`), which is not installed.

## Parameters

YAML, like AequilibraE's `parameters.yml`:

- **Settings file:** periods with their hours, purposes, modes, the population vocabulary, the constants of the level
  of service, the candidate counts for park-and-ride and kiss-and-ride, seed, feedback settings and file locations.
  Fewer periods or another mode set is a settings change.
- **One coefficient file per step, values only** (departure time and mode share one). Each step has a fixed vocabulary
  of terms implemented in code (constants, logsums, distance terms, size terms by sector, hourly departure constants,
  duration terms...), so the kernels stay compiled and there is no expression language. Missing terms are zero.
- **Regional variables:** linear terms on any named column of the land-use, household or person tables can be added in
  the files without code changes. New interactions or functional forms are code changes.
- **CSV only for tables that are genuinely large**, referenced by name from the YAML, such as the shifts of the hourly
  departure terms by person type. A table of a few dozen values, like hourly departure constants by purpose, stays in
  YAML.

```yaml
# tour_destination.yml
shopping:
  size: {emp_retail: 1.0, emp_service: 0.2, households: 0.05}
  logsum: 0.65
  distance: {linear: -0.12, log: -0.40}
  intrazonal: 0.8
  zone_columns: {cbd: 0.3}
```

## Data and calibration

- **Population:** PopulationSim (or any synthesiser) writing households with stable ids, home zone, income and cars,
  and persons with stable ids, household, age, sex, worker and student status and industry.
- **Coefficients:** destination and mode coefficients can be transferred from prototype_mtc where variable definitions
  match. The frequency, departure-time and detour models differ in form and need local estimation (hourly for
  departure time).
- **Calibration** runs the application chain on fixed skims, without assignment, and adjusts coefficient values to
  targets: tour rates by purpose and person type, mode shares by purpose, mean tour distances (work and education:
  to the usual location), departure- and return-hour shares, stops per tour on each leg, household car ownership and
  the trips arriving at chosen zones. District-to-district flows, then counts and screenlines through assignment, are
  checked after it. Mode and departure- and return-hour shares are expected values, the sums of the tours'
  probabilities; the other measures are simulated, so on small samples they can stay a few tours from their targets.
- **Calibration skims** are those a converged run saved in its output folder, with its shadow prices and station
  candidates, or a project's free-flow road skims. A run can also warm-start from such a folder: a scenario then
  starts from the base's road skims and shadow prices, so their differences don't include pricing non-convergence.
