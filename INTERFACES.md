# simpletour: interfaces and conventions

The design is in [PLAN.md](PLAN.md). This file records the conventions of the code and the contracts between its
modules.

## Conventions

- **Lean code.** No defensive checks for states that can't occur, no scaffolding, no speculative options, no
  compatibility shims. Validate user inputs (settings, coefficient files, input tables) once, at load time, with clear
  errors. Docstrings only on public functions and classes: a one-line summary plus numpydoc `Parameters`/`Returns`
  where the meaning isn't obvious from names and types. Comments only where the code can't speak for itself.
- **Tests** cover what CI must guarantee: kernel correctness against brute force or analytic probabilities,
  determinism, and each module working on a small synthetic case. No tests of trivial getters or of third-party code.
  `tests/region.py` generates the region that tests and benchmarks run on, with the files in `tests/region_files/` and a
  closed-form supply. The region generator is not installed; the package ships only the Mount Isa example.
- **Style.** Python 3.11+, type hints on public functions, `ruff` (line length 120) and `ty` clean. C++17; Cython 3
  with `language_level=3`, typed memoryviews (no numpy C API), `boundscheck=False, wraparound=False` in kernels.
- **Build and test (Windows):** `scripts\setup_dev.bat` once (creates `.venv` and installs the package in editable
  mode; the extension modules rebuild on import), then `scripts\dev.bat python -m pytest -q`. From Git Bash:
  `cmd //c "scripts\\dev.bat python -m pytest -q"`.

## Public API

`simpletour` exports `DemandModel` (`_model.py`), its skim store `SkimStore` (`_data/skims.py`), the fixed `MODES` and
`PERSON_TYPES` (`_terms.py`) and `read_person_types`; `simpletour.examples.create_example` unpacks the example. Every
other module is private.

```python
class DemandModel:
    def __init__(self, settings_path: str | Path)  # settings, coefficients, land use, households, persons, centroids
    settings: Settings
    zone_ids: np.ndarray        # int64[Z]
    centroid_ids: np.ndarray    # int64[N]: the zone ids, then the other centroids in table order
    transit_access_ids: np.ndarray  # int64[S]: the pnr and knr centroids, which transit skims cover besides the zones
    skims: SkimStore
    landuse: pd.DataFrame       # the numeric land use columns, by zone id
    coefficients: dict[str, dict]  # the coefficient files by name as YAML data, with the current values
    logsums: np.ndarray         # float32 (origin, purpose, segment, destination), read only, from compute_logsums
    def run(self) -> None       # compute_logsums, long_term_decisions unless loaded, short_term_decisions
    def compute_logsums(self) -> None      # and the shopping accessibility
    def long_term_decisions(self) -> None  # work from home, work and school zones, car ownership
    def load_long_term_decisions(self, households, persons) -> None  # files of write_outputs, which run then keeps
    def short_term_decisions(self) -> None  # the five methods below, in order
    def choose_tour_frequency(self) -> None
    def choose_tour_destinations(self) -> None
    def choose_departure_and_mode(self) -> None
    def choose_stops(self) -> None
    def build_trips(self) -> None
    tours, trips, households, persons: pd.DataFrame  # with ids, and clock hours where relevant
    def trip_matrices(self, period, transit=True) -> dict[str, np.ndarray]  # "car" vehicle, "transit" person trips
    def write_outputs(self, folder, suffix="") -> None  # the four tables as Parquet, the suffix in their names
    def save_state(self, folder) -> None             # seed, skims, shadow prices, station candidates
    def load_state(self, folder, warm_start=False) -> None  # warm_start: only road skims and shadow prices
    def calibrate(self, targets_path, max_iterations=10, tolerance=0.01) -> pd.DataFrame  # on the current skims;
        # short-term steps only where the long-term decisions were loaded
    def write_coefficients(self, folder) -> None

class SkimStore:  # every array (N, N) over centroid_ids, not finite where unavailable; periods by name
    def set_road(self, period, *, time, distance, toll=None, weight=1.0, demand=None) -> float
    def set_transit(self, transit_period, *, ivt, wait, walk, boardings, weight=1.0) -> None
    def set_active(self, *, walk_distance, bike_distance) -> None

def read_person_types(settings_path, households_path, persons_path, zone_ids) -> pd.Series  # by person_id
def choice_tree(settings_path, purpose) -> str  # Mermaid flowchart of the departure time and mode nested logit
```

## Numbering, keys and dtypes

- Zones: `LandUse.zone_ids` (int64, ascending) defines zone indices 0..Z-1. Centroids: `DemandModel.centroid_ids`
  holds the zones, then the other centroids in table order; trip matrices and skim arrays use this space, of size N.
  Stations are the centroids with `pnr` or `knr`, in table order, station indices 0..S-1; `Stations.index` is each
  one's centroid index.
- Purposes: index = position in `Settings.purposes`; draw keys use `keys.PURPOSES[name]` (the code). Tables store the
  index. Modes: index = position in `terms.MODES` (fixed); draw keys use `keys.MODES[name]`. (`keys` and `terms` are the
  modules `_keys.py` and `_terms.py`, imported under those names.)
- Hours: hour index 0..23 counted from `Settings.day_start`. Periods cover contiguous hour ranges; period pairs are
  (outbound p, return q) with p <= q, ordered p-major: (0,0), (0,1), ..., (P-1,P-1).
- dtypes: zone and station indices int32; ids int64; keys uint64; utilities float64; skims and logsums float32;
  small categorical codes int8. Unavailable alternatives have utility `-inf`.
- **Keyed draws** (`rng.hpp`): `chooser_key(seed, step, a, b, c, d)`, `alt_key(id)`, `uniform(chooser, alt)`,
  `gumbel(chooser, alt)`. Step ids are in `_keys.py`. Chooser key parts:

  | Step | a, b, c, d | Alternative ids |
  | --- | --- | --- |
  | WORK_FROM_HOME, WORK_LOCATION, SCHOOL_LOCATION | person_id | 0/1; zone_id |
  | CAR_OWNERSHIP | household_id | cars 0..3 |
  | TOUR_FREQUENCY | person_id, purpose code, instance | 0/1 |
  | TOUR_DESTINATION | person_id, purpose code, instance | zone_id |
  | DEPARTURE_MODE, DEPARTURE_HOURS | person_id, purpose code, instance | `10000 * mode code + 100 * p + q`, tree nodes `keys.NODE_BASE + code`; `h1 * 24 + h2` |
  | PNR_LOT, KNR_STATION_OUT | person_id, purpose code, instance, then mixed with the key of the (mode, pair) leaf | centroid_id; the outbound and return centroid_ids; the pair's node `keys.NODE_BASE` |
  | STOP_FREQUENCY | person_id, purpose code, instance | 0..3 |
  | STOP_PURPOSE, STOP_LOCATION | person_id, purpose code, instance, leg + 1 | purpose code; zone_id |

## Settings and coefficients — `simpletour/_data/settings.py`

The files are `settings.yml` and `coefficients/*.yml`, one per step. The schema is specified in the Model files section
of the documentation (<https://pedrocamargo.github.io/simpletour/>). Section merging: where a coefficient section has
`all` and purpose entries, a purpose's entry replaces values of `all` key by key, one level deep (a dict value such as
`distance` merges by key; scalars and lists replace). Unknown keys, unknown purposes, modes, person types, sectors,
levels or land-use columns are errors at load time.

```python
@dataclass(frozen=True)
class Period:
    name: str
    start: int            # hour of day
    capacity_factor: float
    transit_period: int   # index into Settings.transit_periods

@dataclass(frozen=True)
class FareTable:                      # the fares between fare zones that the settings give
    where: str                        # the table's file or key, for errors; not compared
    fares: dict[tuple[int, int], float]  # by (from, to) fare zone

@dataclass(frozen=True)
class ZoneFares:                      # the fares between the model's fare zones, indices in the order of their codes
    fare: np.ndarray                  # float64[F, N, N], by fare class, from and to fare zone; 0 without a table
    zone: np.ndarray                  # int32[Z], fare zone index of every zone
    station: np.ndarray               # int32[S], of every station

@dataclass(frozen=True)
class Settings:
    folder: Path                      # folder of settings.yml; relative paths resolve from it
    seed: int
    threads: int                      # 0 = all cores
    landuse_path: Path
    households_path: Path
    persons_path: Path
    centroids_path: Path | None
    coefficients_folder: Path
    long_term_paths: tuple[Path, Path] | None  # households and persons of fixed long-term decisions
    day_start: int
    periods: tuple[Period, ...]
    transit_periods: tuple[str, ...]
    purposes: tuple[str, ...]
    max_tours: np.ndarray             # int8 per purpose
    purpose_codes: np.ndarray         # int64 per purpose, keys.PURPOSES
    modes_enabled: np.ndarray         # uint8[7], terms.MODES order; `modes` names the enabled ones
    driving_age: int
    sectors: tuple[str, ...]
    school_levels: tuple[str, ...]
    reference_period: int
    intrazonal_ratio: float
    los_params: np.ndarray            # float64, terms.LOS_PARAMS order
    fares: np.ndarray                 # float64[F, 3], the distinct fares in terms.FARE_PARAMS order; the general one first
    fare_class: np.ndarray            # int8[8], row of `fares` of each person type
    fare_tables: tuple[FareTable | None, ...]  # of each row of `fares`; None: no fare zones
    parking_cost_column: str
    pnr_candidates: int
    knr_candidates: int
    hour_period: np.ndarray           # int8[24], period of each hour index
    pairs: np.ndarray                 # int8[n_pairs, 2], (p, q) p-major
    transit_period_of: np.ndarray     # int32[P]

def load_settings(path: str | Path) -> Settings
# None where no row of fares has a table; reads `fare_zone` of the zones and stations, and needs every pair of theirs
def load_zone_fares(settings: Settings, landuse: LandUse, stations: Stations) -> ZoneFares | None

@dataclass
class DepartureModeCoefficients:      # dense, NP = number of purposes
    mode_terms: np.ndarray    # float64[NP, len(terms.MODE_TERMS)]
    asc: np.ndarray           # float64[NP, 3, 7]  (purpose, car sufficiency, mode)
    nest_scale: np.ndarray    # float64[NP, 3]     (car, transit, active)
    time_scale: np.ndarray    # float64[NP]
    lot_scale: np.ndarray     # float64[NP]
    out_hour: np.ndarray      # float64[NP, 24]    purpose level (destination logsums)
    ret_hour: np.ndarray
    duration: np.ndarray
    out_hour_pt: np.ndarray   # float64[NP, 8, 24] purpose + person-type shifts (tour level)
    ret_hour_pt: np.ndarray
    duration_pt: np.ndarray
    person_columns: dict[str, dict[str, float]]   # mode -> {person or household column: coefficient}
    shadow_pricing: dict[str, float]   # of the lots: max_iterations (passes of the step) and tolerance

@dataclass
class Coefficients:
    departure_mode: DepartureModeCoefficients
    work_location: dict       # validated YAML
    school_location: dict
    car_ownership: dict
    tour_frequency: dict      # {purpose: merged section}
    tour_destination: dict    # {purpose: merged section}, purposes without a usual location only
    detours: dict             # frequency merged per tour purpose: {"frequency": {purpose: ...}, "purpose": ..., "location": ...}

def load_coefficients(settings: Settings, landuse: LandUse) -> Coefficients
```

Scale checks at load: `time_scale <= min(nest_scale)`, `lot_scale <= time_scale`, all scales in (0, 1].

## Data — `simpletour/_data/`

Input tables (Parquet or CSV by extension):
- **landuse:** `zone_id` plus numeric columns named by the files (`households`, `emp_<sector>`, `enrol_<level>`,
  `parking_cost`, `density`, ...), and `fare_zone` with zone fares.
- **households:** `household_id`, `home_zone` (zone id), `income`, `cars`, any other columns.
- **persons:** `person_id`, `household_id`, `age`, `sex`, `worker` (0 none, 1 full time, 2 part time), `student`
  (0 none, 1..L = school level index + 1), `industry` (sector index, -1 none), any other columns.
- **centroids** (optional): one row per centroid beyond the zones: `centroid_id` (unlike any zone id), `pnr` and `knr`
  (0/1, default 0), where `pnr` = 1 `capacity` (park-and-ride spaces) and `daily_cost`, and with zone fares
  `fare_zone` where `pnr` or `knr` = 1. Other columns are ignored.

```python
class LandUse:
    zone_ids: np.ndarray                       # int64[Z], ascending
    columns: dict[str, np.ndarray]             # float64[Z] each
    @classmethod
    def read(cls, path: Path) -> LandUse
    def column(self, name: str) -> np.ndarray
    def index(self, zone_ids: np.ndarray) -> np.ndarray     # int32; unknown ids are an error
    def size(self, weights: dict[str, float]) -> np.ndarray # float64[Z], sum of coefficient * column

@dataclass
class Population:
    household_id: np.ndarray    # int64[H], ascending
    home_zone: np.ndarray       # int32[H], zone index
    hh_size: np.ndarray         # int16[H]
    adults: np.ndarray          # int16[H], aged 18+
    children: np.ndarray        # int16[H], under 18
    workers: np.ndarray         # int16[H]
    income: np.ndarray          # float64[H]
    cars_synthetic: np.ndarray  # int8[H], capped at 3
    hh_columns: dict[str, np.ndarray]
    person_id: np.ndarray       # int64[N], sorted by household then person_id
    household_index: np.ndarray # int32[N]
    age: np.ndarray             # int16[N]
    sex: np.ndarray             # int8[N]
    worker: np.ndarray          # int8[N]
    student: np.ndarray         # int8[N]
    industry: np.ndarray        # int8[N]
    person_type: np.ndarray     # int8[N], index into terms.PERSON_TYPES
    person_columns: dict[str, np.ndarray]
    @classmethod
    def read(cls, households: Path, persons: Path, landuse: LandUse, settings: Settings) -> Population
    def car_sufficiency(self, cars: np.ndarray) -> np.ndarray   # int8[H]: 0 no car, 1 cars < adults, 2 otherwise
    def column(self, name: str, persons: np.ndarray) -> np.ndarray   # a person column, or else a household one
```

Person type, first rule that applies: age < 6 preschool; < 16 school_child; < 18 driving_age_student; worker == 1
full_time_worker; student == tertiary level university_student; worker == 2 part_time_worker; age >= 65 retired;
otherwise non_worker. (The tertiary level is the level named `tertiary` in `Settings.school_levels`.)

```python
@dataclass
class Stations:                  # centroids.py: the park-and-ride and kiss-and-ride centroids
    centroid_id: np.ndarray      # int64[S]
    index: np.ndarray            # int32[S], position among the centroids
    capacity: np.ndarray         # float64[S]
    daily_cost: np.ndarray       # float64[S]
    pnr: np.ndarray              # bool[S]
    knr: np.ndarray              # bool[S]
    shadow_price: np.ndarray     # float64[S], utility, <= 0, lot capacity
    pnr_candidates: np.ndarray | None  # int32[Z, k_pnr], station indices, -1 padding; None until there are skims
    knr_candidates: np.ndarray | None  # int32[Z, k_knr]
    fare_zone: np.ndarray | None # float64[S], the centroids' column, NaN where it has no number
    def set_candidates(self, car_time_zs: np.ndarray, k_pnr: int, k_knr: int) -> None
        # car_time_zs float32[Z, S] free-flow zone -> station car time; nearest finite stations serving each mode
    @classmethod
    def empty(cls, n_zones: int) -> Stations      # S = 0, candidate arrays with zero columns

def read_centroids(path: Path | None, zone_ids: np.ndarray) -> tuple[np.ndarray, Stations]  # centroid ids, stations
```

A region without stations uses `Stations.empty(Z)`; kernels then see S = 0 and zero candidate columns.

Containers (`containers.py`), one numpy array per field, `to_parquet(path)`, `Tours.from_parquet(path)`, `len()`:

```python
@dataclass
class Tours:            # -1 = not set
    tour_id: np.ndarray          # int64, person_id * 100 + purpose code * 10 + instance
    person_index: np.ndarray     # int32
    household_index: np.ndarray  # int32
    purpose: np.ndarray          # int8, purpose index
    instance: np.ndarray         # int8, 1..
    origin: np.ndarray           # int32, home zone index
    destination: np.ndarray      # int32, zone index
    mode: np.ndarray             # int8, terms.MODES index
    out_period: np.ndarray       # int8
    ret_period: np.ndarray       # int8
    out_hour: np.ndarray         # int8, hour index
    ret_hour: np.ndarray         # int8
    pnr_lot: np.ndarray          # int32, station index
    knr_out_station: np.ndarray  # int32
    knr_ret_station: np.ndarray  # int32
    stop_out_purpose: np.ndarray # int8, purpose index, -1 no stop
    stop_out_zone: np.ndarray    # int32
    stop_ret_purpose: np.ndarray # int8
    stop_ret_zone: np.ndarray    # int32
    @classmethod
    def empty(cls, n: int) -> Tours
    def take(self, index: np.ndarray) -> Tours

@dataclass
class Trips:
    trip_id: np.ndarray          # int64, tour_id * 10 + sequence within the tour
    tour_index: np.ndarray       # int32
    leg: np.ndarray              # int8, 0 outbound, 1 return
    origin: np.ndarray           # int32, centroid index in N
    destination: np.ndarray      # int32
    period: np.ndarray           # int8
    hour: np.ndarray             # int8
    mode: np.ndarray             # int8, tour mode
    purpose: np.ndarray          # int8, tour purpose index
    dest_purpose: np.ndarray     # int8, purpose index at the trip's destination, -1 home
    assign_class: np.ndarray     # int8, terms.NOT_ASSIGNED / CAR_CLASS / TRANSIT_CLASS
    @classmethod
    def empty(cls, n: int) -> Trips
```

## Skims — `simpletour/_data/skims.py`, `_engine/_skims.pyx`

```python
class SkimStore:
    road: np.ndarray  # float32[P, 3, Z, Z]   terms.ROAD_FIELDS; car unavailable: time = inf
    transit: np.ndarray  # float32[PT, 4, Z, Z]  terms.TRANSIT_FIELDS; unavailable: boardings = 0, other fields 0
    active: np.ndarray  # float32[2, Z, Z]      terms.ACTIVE_FIELDS
    road_zs: np.ndarray  # float32[P, 3, Z, S]   zone -> station
    road_sz: np.ndarray  # float32[P, 3, S, Z]   station -> zone
    transit_zs: np.ndarray  # float32[PT, 4, Z, S]
    transit_sz: np.ndarray  # float32[PT, 4, S, Z]
    transit_period_of: np.ndarray  # int32[P]
```

- The setters take float arrays (N, N) over the centroids. The store converts and keeps the zone and station blocks;
  the rest is dropped.
- MSA with weight 1/k (weight 1 replaces): both finite → `S + (new - S) / k`; only new finite → new; new not finite →
  unavailable. Transit availability is per pair: boardings > 0 and every field finite; intrazonal transit is always
  unavailable. Road and active intrazonal values become `intrazonal_ratio` times the smallest off-diagonal value of the
  row, per field, before blending.
- `set_road` returns, when `demand` (N, N) is given, the demand-weighted mean relative change of zone and station car
  time: sum(demand * |new - old|) / sum(demand * old) over finite pairs, before blending.
- Blending runs in `_skims.pyx` kernels, in place, parallel, with no full-size temporaries.

Units: minutes, km, currency, boardings. Transit `walk` is access + egress + transfer walking.

## Engine — `simpletour/_engine/` (Cython modules over C++ headers)

All kernels release the GIL, parallelise with OpenMP and return identical results for any thread count (fixed-order
reductions: partial sums per fixed-size block, combined in block order). MSVC supports only OpenMP 2.0: signed loop
indices, no `collapse`, no tasks. Every choice is the argmax of utility plus keyed errors; `-1` when nothing is
available.

**`_rng`**
```python
def set_num_threads(n: int) -> None          # 0 = all cores
def get_num_threads() -> int
def chooser_keys(seed: int, step: int, a, b=None, c=None, d=None) -> np.ndarray   # int64 arrays -> uint64[n]
def alt_keys(alt_ids: np.ndarray) -> np.ndarray                                   # uint64[m]
def uniforms(chooser_keys: np.ndarray, alt_keys: np.ndarray) -> np.ndarray        # float64[n, m]
def gumbels(chooser_keys: np.ndarray, alt_keys: np.ndarray) -> np.ndarray         # float64[n, m]
```

**`_choice`** — small choice sets
```python
def mnl_choose(V, chooser_keys, alt_keys, avail=None) -> np.ndarray      # V float64[n, J] -> int32[n]
def nl_choose(V, chooser_keys, leaf_keys, parent, scale, node_keys, avail=None) -> np.ndarray
    # tree as in tree.hpp: parent int32[L + M], scale float64[M] (relative to the root), node_keys uint64[M]
```

**`_destination`** — grouped destination choice over all zones (bound test, PLAN.md Performance)
```python
def group_choosers(origin: np.ndarray, group_type: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    # -> order (int64[n], choosers sorted by (origin, type)), group_origin int32[G], group_type int32[G], offsets int64[G + 1]
def destination_choice(group_origin, group_type, group_ls_row, offsets, chooser_keys,
                       base, logsums, ls_coef, od_terms, od_coef, intrazonal, alt_keys,
                       choose=True, expected_row_of_type=None, n_expected_rows=0)
    -> tuple[np.ndarray | None, np.ndarray, np.ndarray | None]   # choices int32[n], group logsums float64[G], expected float64[E, Z]
```
- `V[g, j] = base[t, j] + ls_coef[t] * logsums[r, j] + sum_k od_coef[t, k] * od_terms[k, o, j] + intrazonal[t] * (j == o)`
  with `t = group_type[g]`, `o = group_origin[g]`, `r = group_ls_row[g]` (r = -1: no logsum term).
- `base` float64[T, Z] (ln size + shadow price + zone terms; -inf unavailable), `logsums` float32[R, Z] (rows of
  `ModelContext.logsums.reshape(-1, Z)`, row = (origin * NP + purpose) * 5F + logsum segment), `od_terms`
  float32[K, Z, Z].
- `chooser_keys` are in group order (`offsets`); choices come back in the same order.
- Group logsum: ln sum_j exp(V[g, j]). Expected: `expected[expected_row_of_type[t], j] += n_g * P_g(j)`.

**`_detour`** — stop location over all zones with factorised weights
```python
def choose_stops(chooser_keys, origin, destination, factor_row, size_row, factors, factors_t, size, alt_keys) -> np.ndarray
    # factors, factors_t float32[F, Z, Z] (X = exp(beta * impedance), 0 = unavailable, and transposes);
    # size float64[Q, Z] (not logs, 0 = unavailable); W_j = size[q, j] * X[f, o, j] * XT[f, d, j] in double;
    # choice = argmax ln W_j + gumbel, by the bound test -> int32[n]
def transpose(a, out) -> None      # writes the transpose of float32[Z, Z] `a` to `out`
```

**`_skims`** — MSA blending of skim blocks into the store (`skims.hpp`): `blend_road`, `blend_transit`.

**`_departure_mode`** — level of service, destination logsums and tour simulation (`los.hpp`, `departure_mode.hpp`)
```python
def destination_logsums(skims, coefficients, stations, settings, parking_cost, out, zone_fares=None) -> None
    # fills out float32 (Z, NP, 5F, Z): the five logsum segments for every fare class
def simulate_tours(skims, coefficients, stations, settings, parking_cost, person_id, purpose, instance, origin,
                   destination, person_type, segment, can_drive, person_terms=None, expected=False,
                   zone_fares=None) -> dict
    # arrays by name: the tours' mode, periods, hours, lot and stations, expected_lot_use and, with `expected`,
    # expected_mode, expected_pair, expected_out_hour and expected_ret_hour
```
`skims`, `coefficients`, `stations` and `settings` are a `SkimStore`, `DepartureModeCoefficients`, `Stations` and
`Settings`; the kernels are called through `_steps/logsums.py` and `_steps/departure_mode.py`. Utility definitions (per
purpose; `c[...]` = `mode_terms`, `L[...]` = `los_params`, `f[...]` = the row of `fares` of the person's type):

- Leg utilities in period p (outbound O→D in p; return D→O in q), with the transit period `tp = transit_period_of[p]`:
  - car driver: `c.car_time * time + c.cost * (L.operating_cost_per_km * distance + toll)`
  - car passenger: `c.car_passenger_time * time + c.cost * c.passenger_cost_share * (L.operating_cost_per_km * distance + toll)`
  - walk-transit: `c.transit_ivt * ivt + c.transit_wait * wait + c.transit_walk * walk + c.transit_boarding * (boardings - 1) + c.cost * fare`,
    `fare = f.base + zone_fares.fare[fare class, from, to] + f.per_extra_boarding * (boardings - 1) + f.per_km * road
    distance`, from and to the fare zones of the leg's ends (0 without `zone_fares`); available when boardings > 0
  - walk: `c.walk_time * 60 * walk_distance / L.walk_speed_kmh`, available when walk_distance <= L.max_walk_km;
    bike likewise
  - park-and-ride via lot l: outbound car O→l (`c.access_car_time * time + c.cost * (op cost + toll)`) + transit
    l→D; return transit D→l + car l→O; plus `c.cost * daily_cost[l] + shadow_price[l]` once per tour. The same lot
    serves both legs; candidates `pnr_candidates[O]`.
  - kiss-and-ride: each leg chooses its station from `knr_candidates[O]` independently: car O→s
    (`c.access_car_time * time`) + transit s→D outbound, transit D→s + car s→O on return.
- Tour-level terms: `asc[purpose, segment, mode]`; car driver adds `c.cost * c.parking_share * parking_cost[D]`;
  `person_columns` terms (tour level only).
- Availability: segment 0 has no car driver or park-and-ride, nor have logsum segments 3 and 4 (segments 1 and 2 of
  persons under `driving_age`, from `ModelContext.person_segment(segment, persons)`, which adds 5 times the fare
  class of the person's type); at tour level persons under
  `driving_age` neither;
  disabled modes never; car needs finite times on both legs.
- Leaf (mode m, pair (p, q)): `V = asc + tour terms + D[p, q] + leg_out(m, p) + leg_ret(m, q)`. Park-and-ride:
  `lot_scale * ln sum_l exp((out(l, p) + ret(l, q) + lot(l)) / lot_scale)`; kiss-and-ride: per leg
  `lot_scale * ln sum_s exp(leg(s) / lot_scale)`, summed over the legs.
- Departure term `D[p, q] = t * ln sum over feasible h1 in p, h2 in q, h2 >= h1 of exp(X[h1, h2] / t)`, with
  `X[h1, h2] = out_hour[h1] + ret_hour[h2] + duration[h2 - h1]` and `t = time_scale`: the hour pairs are leaves of the
  mode node. Purpose-level arrays in destination logsums, person-type arrays and the person's time window at tour level.
- Tree: root → nests (car, transit, active; `nest_scale`) → modes (`time_scale`) → pair leaves. Destination logsum
  = the tree's root logsum per (origin, purpose, logsum segment, destination) for all modes and pairs, computed by the
  decomposition in PLAN.md (per mode, sums over pairs from per-period leg exponentials; no 252-leaf loop per zone).
- Tour simulation: tours sorted by person, then scheduling order (settings purpose order, then instance); persons in
  parallel, a person's tours in order. A tour with hours `[h1, h2]` fits beside a placed tour `[a, b]` only when
  `h2 <= a` or `h1 >= b`. Tree draw (McFadden construction, `tree.hpp`), with the lots or (outbound, return)
  station pairs as the leaves of a nest of scale `lot_scale` under each pair → hour pair within (p, q) (MNL over
  feasible pairs on the person-type `X / time_scale`). A tour with no available alternative gets mode -1.
- Expected outputs are sums of the tours' probabilities: of parking at each station (lot use, always: it prices the
  lots) and, on request for calibration, by (purpose, mode), (purpose, pair), (purpose, outbound hour) and (purpose,
  return hour), hours counted from `day_start` as in `tours.out_hour` and `tours.ret_hour`. They include the time
  windows that the person's earlier tours leave.

## Steps — `simpletour/_steps/`

Each step is `run(ctx: ModelContext) -> None` and writes its fields of `ModelContext` (`_context.py`), which a
`DemandModel` holds; `_steps/departure_mode.py` also takes `expected: bool = False`:

| Module | Reads | Writes |
| --- | --- | --- |
| `_steps/logsums.py` | skims, departure_mode and tour_destination coefficients, stations, landuse | `ctx.logsums` float32 (Z, NP, 5F, Z), `ctx.shopping_accessibility` float64 (zones, logsum segments) |
| `_steps/location.py` | logsums, `ctx.location_segment()`, work/school coefficients, landuse | `ctx.work_zone`, `ctx.school_zone`, `ctx.shadow_prices["work"]`, `["school"]` |
| `_steps/cars.py` | logsums, work_zone, `ctx.shopping_accessibility`, car_ownership coefficients | `ctx.cars`, `ctx.segment` |
| `_steps/frequency.py` | logsums, segment, work/school zones, `ctx.shopping_accessibility`, tour_frequency and tour_destination coefficients | `ctx.tours` (ids, person, household, purpose, instance, origin) |
| `_steps/destination.py` | logsums, segment, work/school zones, tour_destination coefficients | `ctx.tours.destination`; drops tours without one |
| `_steps/departure_mode.py` | skims, departure_mode coefficients, stations | tours' mode, periods, hours, lot, stations; drops tours with mode -1; `ctx.stations.shadow_price`, repeating the kernel pass until the lots are within capacity; with `expected`, `ctx.expected_departure`: "mode" float64 (purposes, modes), "out_hour" and "ret_hour" float64 (purposes, 24) |
| `_steps/detours.py` | skims, detours coefficients, tour_destination zone constants | tours' stop fields |
| `_trips.py` | tours | `build(ctx) -> Trips`; `demand(ctx, period, transit=True) -> dict[str, np.ndarray]` with float64 (N, N) "car" vehicle trips and, if `transit`, "transit" person trips |
| `_calibration.py` | targets file, skims | `calibrate(ctx, targets_path, max_iterations, tolerance) -> pd.DataFrame`; `write_coefficients(ctx, folder)` |

`_steps/common.py` holds helpers shared by steps: `od_terms(ctx) -> float32[2, Z, Z]` (road distance of the reference
period and ln(1 + distance); non-finite distances become 10,000 km), `ln_size(landuse, weights) -> float64[Z]` (-inf
where the size is 0), `zone_constants(landuse, section)` and the shadow-price update. `_steps/destination.py` has the
grouped destination choice that location, logsums and frequency also use.
