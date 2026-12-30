// The choices of simpletour with fixed formulas, for one example traveller. The data is what explore.py's `_simulator`
// returns. The leg utilities follow the table in docs/files/departure-mode.qmd, and so the kernels in
// src/simpletour/_engine: a change there needs one here.

const ln = Math.log;

// ln of the sum of exp(x / scale), times scale; -Infinity where every x is
export function logsum(values, scale = 1) {
  const top = Math.max(...values);
  if (top === -Infinity) return -Infinity;
  return top + scale * ln(values.reduce((sum, x) => sum + Math.exp((x - top) / scale), 0));
}

export function softmax(u, scale = 1) {
  const all = logsum(u, scale);
  return u.map((x) => (x === -Infinity ? 0 : Math.exp((x - all) / scale)));
}

// Functional forms -----------------------------------------------------------------------------------------------------

// What the `by` terms tell apart in the example traveller, by name of `by`; set by each choice before its terms
let traveller = {};

function travels(data, v) {
  const band = v.band ?? (v.income === undefined ? undefined : data.incomeBands.filter((limit) => limit <= v.income).length);
  traveller = { ...v, ...v.columns, income_band: band, person_type: v.type, car_sufficiency: v.sufficiency };
}

// A term's utility at x, as `evaluate` of src/simpletour/_forms.py gives it; `a` picks the alternative where the
// coefficients are lists
export function evaluate(term, x, a) {
  const of = (coefficient) => (a === undefined ? coefficient : coefficient[a]);
  switch (term.form) {
    case "by": {
      // the term of the traveller's code, else the own term, also where the traveller has no such value
      const i = term.codes.indexOf(traveller[term.by]);
      return evaluate(i < 0 ? term.term : term.values[i], x, a);
    }
    case "linear":
      return of(term.value) * x;
    case "log":
      return of(term.value) * ln(x + term.shift);
    case "linear_log":
      return of(term.linear) * x + of(term.log) * Math.log1p(x);
    case "box_cox": {
      const shifted = x + term.shift;
      return of(term.value) * (term.power === 0 ? ln(shifted) : (shifted ** term.power - 1) / term.power);
    }
    case "spline": {
      const { knots, values } = term;
      let u = of(values[0]) * Math.min(x, knots[0]) + of(values[knots.length]) * Math.max(x - knots.at(-1), 0);
      for (let i = 1; i < knots.length; i++) u += of(values[i]) * Math.min(Math.max(x - knots[i - 1], 0), knots[i] - knots[i - 1]);
      return u;
    }
    case "bands":
      return of(term.values[term.edges.filter((edge) => x >= edge).length]);
    default: // categories, keyed by the number as text
      return Object.entries(term.values).reduce((u, [category, value]) => u + (Number(category) === x ? of(value) : 0), 0);
  }
}

// Whether every coefficient of a term is 0
export const isZero = (term) =>
  term.form === "by" ? [term.term, ...term.values].every(isZero) : ![term.value, term.linear, term.log, ...Object.values(term.values ?? {})].flat().some(Boolean);

// The sum of the terms of columns, {column: term}, at their values
const columnTerms = (terms, values, a) => Object.entries(terms).reduce((u, [name, term]) => u + evaluate(term, values[name] ?? 0, a), 0);

// The columns of a traveller or household: those set, and those that follow from its income and car sufficiency
const columnsOf = (v) => ({ income: v.income, car_sufficiency: v.sufficiency, ...v.columns });

// Departure time and mode ----------------------------------------------------------------------------------------------

const ACCESS = ["park_and_ride", "kiss_and_ride", "bike_and_ride"];
const DRIVES = ["car_driver", "park_and_ride"];

export const fare = (data, type, group, km, boardings) => {
  const [base, extra, perKm] = data.fares[data.fareClass[type]][group];
  return base + extra * Math.max(boardings - 1, 0) + perKm * km;
};

// The tour with what follows from its distance, but for the values in `held`
export function settle(data, tour, held) {
  const t = { ...tour };
  const follow = (name, value) => held.has(name) || (t[name] = value);
  follow("drives", data.drives[t.type]);
  follow("car_time", (60 * t.distance) / t.car_speed);
  follow("transit_ivt", (60 * t.distance) / t.transit_speed);
  data.transitGroups.forEach((_, g) => follow(`fare_${g}`, fare(data, t.type, g, t.distance, t.boardings)));
  return t;
}

// The utility of paying x once: cost * x, or with the purpose's forms of cost (a log of the payment, an elasticity to
// household income, damping by the distance of the tour)
function payment(data, t) {
  const c = data.departure.terms[t.purpose];
  const bands = data.departure.cost[t.purpose];
  const cost = bands[bands.length > 1 ? t.band : 0];
  const income = c.cost_income_elasticity
    ? (c.income_reference / Math.max(t.income, 0.1 * c.income_reference)) ** c.cost_income_elasticity
    : 1;
  const damping = c.cost_distance_elasticity
    ? (Math.max(t.distance, c.cost_distance_minimum) / c.cost_distance_reference) ** -c.cost_distance_elasticity
    : 1;
  return (x) => income * damping * (cost * x + c.log_cost * Math.log1p(x));
}

// What a mode's utility is made of, out and back, but for the departure terms; null where the tour can't take it
function utilityTerms(data, t, m, pay) {
  const mode = data.modes[m];
  const c = data.departure.terms[t.purpose];
  const kind = mode.kind;
  if (DRIVES.includes(kind) && (!t.sufficiency || !t.drives)) return null;
  const terms = { Constant: data.departure.asc[t.purpose][t.sufficiency][m] };
  const add = (name, value) => (terms[name] = (terms[name] ?? 0) + value);
  const station = ACCESS.includes(kind);
  // A car leg's operating cost and toll are one payment, which matters to a log of cost
  const drive = (share) => {
    const [running, toll] = [share * t.operating_cost * t.distance, share * t.toll];
    if (c.log_cost) return add("Operating cost and tolls", 2 * pay(running + toll));
    add("Operating cost", 2 * pay(running));
    add("Tolls", 2 * pay(toll));
  };

  if (kind === "car_driver") {
    add("Car time", 2 * c.car_time * t.car_time);
    drive(1);
    add("Parking per tour", pay(c.parking_share * t.parking));
  } else if (kind === "car_passenger") {
    add("Passenger time", 2 * c.car_passenger_time * t.car_time);
    drive(c.passenger_cost_share);
  } else if (kind === "walk" || kind === "bike") {
    if (t.distance > mode.maxKm) return null;
    const perKm = (60 / mode.speed) * (kind === "walk" ? c.walk_time : c.bike_time);
    add(kind === "walk" ? "Walk time" : "Bike time", 2 * perKm * t.distance);
  }
  if (kind === "transit" || station) {
    if (!t.boardings) return null;
    const km = station ? Math.max(t.distance - t.access_km, 0) : t.distance;
    const ivt = station ? (60 * km) / t.transit_speed : t.transit_ivt;
    const paid = station ? fare(data, t.type, mode.group, km, t.boardings) : t[`fare_${mode.group}`];
    add("In-vehicle time", 2 * c.transit_ivt * ivt);
    add("Waiting", 2 * c.transit_wait * t.wait);
    add("Walking to and from stops", 2 * c.transit_walk * t.walk);
    add("Transfers", 2 * c.transit_boarding * (t.boardings - 1));
    add("Fare", 2 * pay(paid));
  }
  if (kind === "park_and_ride" || kind === "kiss_and_ride") {
    add("Car time to the station", (2 * c.access_car_time * 60 * t.access_km) / t.car_speed);
  }
  if (kind === "park_and_ride") add("Operating cost", 2 * pay(t.operating_cost * t.access_km));
  if (kind === "bike_and_ride") {
    if (t.access_km > mode.maxKm) return null;
    add("Bike time", (2 * c.bike_time * 60 * t.access_km) / mode.speed);
  }
  if (kind === "park_and_ride" || kind === "bike_and_ride") add("Station lot cost", pay(t.lot_cost));
  if (data.departure.distance[mode.name]) add("Distance", 2 * evaluate(data.departure.distance[mode.name], t.distance));
  for (const [columns, values] of [[data.departure.columns, columnsOf(t)], [data.departure.zoneColumns, t.dest]]) {
    for (const [column, term] of Object.entries(columns[mode.name] ?? {})) add(column, evaluate(term, values[column] ?? 0));
  }
  return terms;
}

// The utility of every pair of hours h1 <= h2 from day_start: a matrix, -Infinity where h2 < h1
function hourPairs(out, ret, duration, charge = () => 0) {
  return out.map((o, h1) => ret.map((r, h2) => (h2 < h1 ? -Infinity : o + r + duration[h2 - h1] + charge(h2 - h1))));
}

// The departure terms of a pair of hours, combined: their logsum at the time scale, and their shares
function departure(pairs, scale) {
  const flat = pairs.flat();
  const value = logsum(flat, scale);
  return { value, shares: flat.map((x) => Math.exp((x - value) / scale)) };
}

// Shares of the hour pairs from the departure terms of a purpose alone, without person type or mode shifts
export function termShares(data, purpose) {
  const d = data.departure;
  return departure(hourPairs(d.outAll[purpose], d.retAll[purpose], d.durationAll[purpose]), d.timeScale[purpose]).shares;
}

// The shares of a nested logit with absolute scales: the root's is 1, and a child of a node of scale s has the utility
// divided by s
export function nested(data, purpose, u) {
  const scales = data.departure.nestScale[purpose];
  const children = (parent) => [
    ...data.modes.flatMap((mode, m) => (mode.nest === parent ? [{ m }] : [])),
    ...data.nests.flatMap((nest, n) => (nest.parent === parent ? [{ n }] : [])),
  ];
  const scale = (n) => (n < 0 ? 1 : scales[n]);
  const value = (child) =>
    "m" in child ? u[child.m] : logsum(children(child.n).map(value), scale(child.n));
  const modes = data.modes.map(() => 0);
  const nests = data.nests.map(() => 0);
  const spread = (parent, share) => {
    const below = children(parent);
    const parts = softmax(below.map(value), scale(parent));
    below.forEach((child, i) => {
      const part = share ? share * parts[i] : 0;
      if ("m" in child) modes[child.m] = part;
      else {
        nests[child.n] = part;
        spread(child.n, part);
      }
    });
  };
  spread(-1, 1);
  return { modes, nests };
}

// Every mode's utility and share, the nests' shares and the shares of the hour pairs, for a settled tour
export function departureMode(data, t) {
  const d = data.departure;
  const p = t.purpose;
  const pay = payment(data, t);
  const scale = d.timeScale[p];
  travels(data, t);
  // The person type's hour terms plus segment_departure's shifts of the traveller's segment, row 0 being no shift
  const segment = { income_band: traveller.income_band + 1, car_sufficiency: t.sufficiency }[d.segmentBy] ?? t.columns[d.segmentBy];
  const row = d.segmentValues.indexOf(segment) + 1;
  const [out, ret, duration] = [
    [d.out, d.outSeg],
    [d.ret, d.retSeg],
    [d.duration, d.durationSeg],
  ].map(([own, shifts]) => own[p][t.type].map((x, h) => x + shifts[p][row][h]));
  const hourly = t.parking_rate
    ? (n) => pay(d.terms[p].parking_share * Math.min(t.parking_rate * Math.max(n, 1), t.parking_cap || Infinity))
    : undefined;
  const plain = departure(hourPairs(out, ret, duration), scale);
  const parked = hourly ? departure(hourPairs(out, ret, duration, hourly), scale) : plain;
  // A mode's hour terms are the person type's plus the mode's shifts
  const hoursOf = (mode, m) => {
    const shifts = [d.outMode[p][m], d.retMode[p][m], d.durationMode[p][m]];
    const parks = mode.kind === "car_driver";
    if (!shifts.some((shift) => shift.some(Boolean))) return parks ? parked : plain;
    const [o, r, n] = [out, ret, duration].map((terms, i) => terms.map((x, h) => x + shifts[i][h]));
    return departure(hourPairs(o, r, n, parks ? hourly : undefined), scale);
  };

  const modes = data.modes.map((mode, m) => {
    const terms = utilityTerms(data, t, m, pay);
    const hours = hoursOf(mode, m);
    if (!terms) return { terms: null, hours, u: -Infinity };
    terms["Departure and return times"] = hours.value;
    return { terms, hours, u: Object.values(terms).reduce((a, b) => a + b, 0) };
  });
  const { modes: shares, nests } = nested(data, p, modes.map((mode) => mode.u));
  const hours = plain.shares.map((_, h) => modes.reduce((sum, mode, m) => sum + shares[m] * mode.hours.shares[h], 0));
  return { modes, shares, nests, hours: shares.some((s) => s > 0) ? hours : plain.shares };
}

// The other choices ----------------------------------------------------------------------------------------------------

const logIncome = (income) => ln(Math.max(income, 1000) / 10_000);

// Shares of 0, 1, 2 and 3+ cars. v.columns holds the household columns, v.zone the home zone's
export function carOwnership(data, v) {
  const { terms, household_columns, zone_columns } = data.car;
  travels(data, v);
  const values = { adults: v.adults, workers: v.workers, children: v.children };
  values.log_income = logIncome(v.income);
  values.income = Math.max(v.income, 0);
  values.work_accessibility = v.work_accessibility;
  values.shopping_accessibility = v.shopping_accessibility;
  const u = [0, 1, 2, 3].map((cars) => {
    let x = terms.constant[cars];
    for (const [name, term] of Object.entries(terms)) if (name !== "constant") x += evaluate(term, values[name], cars);
    return x + columnTerms(household_columns, columnsOf(v), cars) + columnTerms(zone_columns, v.zone, cars);
  });
  return softmax(u);
}

// Shares of commuting and of each tier of work from home
export function workFromHome(data, v) {
  travels(data, v);
  const tiers = Object.values(data.workFromHome).map((tier) => {
    let x = tier.constant + tier.part_time * v.part_time + evaluate(tier.income_100k, v.income / 100_000);
    x += tier.sector[data.sectors[v.sector]] + evaluate(tier.commute_logsum, v.commute_logsum);
    return x + columnTerms(tier.person_columns, columnsOf(v)) + columnTerms(tier.zone_columns, v.zone);
  });
  return softmax([0, ...tiers]);
}

// The probability of 0, 1, …, max_tours tours of a purpose: a chain of binary logits
export function tourFrequency(data, purpose, v) {
  const f = data.frequency[purpose];
  travels(data, v);
  let value = f.person_type[data.personTypes[v.type]] + evaluate(f.tours_so_far, v.tours_so_far);
  value += f.log_income * logIncome(v.income) + evaluate(f.income, Math.max(v.income, 0));
  if (!isZero(f.accessibility)) value += evaluate(f.accessibility, v.accessibility);
  value += columnTerms(f.person_columns, columnsOf(v)) + columnTerms(f.household_columns, columnsOf(v));
  value += columnTerms(f.zone_columns, v.zone);
  const shares = [];
  let made = 1;
  for (let k = 0; k < data.maxTours[purpose]; k++) {
    const u = value + f.constant[Math.min(k, f.constant.length - 1)];
    const p = 1 / (1 + Math.exp(-u));
    shares.push(made * (1 - p));
    made *= p;
  }
  return [...shares, made];
}

// The logit shares of the alternatives of a stop section: frequency or number
function stopShares(data, f, v, mode, returning = 0) {
  travels(data, v);
  const u = f.constant.map((constant, a) => {
    let x = constant + (mode === 1 ? f.transit[a] : 0) + (mode === 2 ? f.active[a] : 0);
    x += evaluate(f.duration, v.hours, a) + evaluate(f.return_hour, v.return_hour ?? 0, a);
    x += evaluate(f.distance, v.distance ?? 0, a);
    x += columnTerms(f.person_columns, columnsOf(v), a) + columnTerms(f.household_columns, columnsOf(v), a);
    return x + columnTerms(f.zone_columns, v.zone, a) + (returning ? f.return_leg[a] : 0);
  });
  return softmax(u);
}

// Shares of no stop, a stop outbound, on the return and both. mode: 0 car, 1 transit, 2 walk or bike
export function stopNumber(data, purpose, v, mode) {
  return stopShares(data, data.stops[purpose], v, mode);
}

// Shares of 0, 1, …, maxStops stops on a leg, 0 outbound and 1 return
export function stopsOnLeg(data, purpose, v, mode, leg) {
  const [, out, back, both] = stopNumber(data, purpose, v, mode);
  const made = (leg ? back : out) + both;
  const numbers = stopShares(data, data.stopNumbers[purpose], v, mode, leg);
  return [1 - made, ...numbers.map((share) => made * share)];
}

// Out-of-home tours ------------------------------------------------------------------------------------------------------

// Shares of 0, 1, …, max_per_tour tours during the stay of an anchor tour of purpose `anchor`, made by mode v.mode
export function outOfHomeNumber(data, anchor, v) {
  const own = data.outOfHome;
  const section = own.number[anchor];
  if (v.stay < 1) return [1, ...Array(own.max).fill(0)];
  travels(data, v);
  const u = section.constant.map((constant, a) => {
    let x = constant + (section.by_mode[data.modes[v.mode].name]?.[a] ?? 0) + evaluate(section.stay_hours, v.stay, a);
    return x + columnTerms(section.person_columns, columnsOf(v), a) + columnTerms(section.zone_columns, v.zone, a);
  });
  return softmax([0, ...u]);
}

// Shares of the hour of leaving (hours from day_start) and the 0 to 3 hours away of the first out-of-home tour, 24 x 4
// row by row, between the hour `first` and the hour `last` that the anchor tour leaves for home
export function outOfHomeHours(data, anchor, first, last) {
  const { departure, duration } = data.outOfHome;
  const u = Array.from({ length: 96 }, (_, i) => {
    const [h, away] = [Math.floor(i / 4), i % 4];
    return h < first || h + away > last ? -Infinity : departure[anchor][(data.dayStart + h) % 24] + duration[anchor][away];
  });
  return u.every((x) => x === -Infinity) ? u.map(() => 0) : softmax(u);
}

// The mode shares of an out-of-home tour of `purpose` from an anchor tour by mode v.mode, to a destination v.distance km
// away, by the time and money of both legs
export function outOfHomeModes(data, purpose, v) {
  const own = data.outOfHome;
  const c = data.departure.terms[purpose];
  const u = data.modes.map((mode, m) => {
    const { kind, maxKm, speed, group } = mode;
    if (!own.allowed[v.mode][m]) return -Infinity;
    let minutes, money = 0;
    if (kind === "car_driver" || kind === "car_passenger") {
      minutes = (120 * v.distance) / v.car_speed;
      money = 2 * (data.operatingCost * v.distance + v.toll);
      if (kind === "car_passenger") money *= c.passenger_cost_share;
      else {
        if (!v.drives) return -Infinity;
        const hourly = Math.min(v.parking_rate * Math.max(v.away, 1), v.parking_cap || Infinity);
        money += c.parking_share * (v.parking + hourly);
      }
    } else if (kind === "transit") {
      if (!v.boardings) return -Infinity;
      minutes = 2 * ((60 * v.distance) / v.transit_speed + v.wait + v.walk);
      money = 2 * fare(data, v.type, group, v.distance, v.boardings);
    } else {
      if (v.distance > maxKm) return -Infinity;
      minutes = (120 * v.distance) / speed;
    }
    return own.constant[purpose][m] + own.time * minutes + own.cost * money;
  });
  return u.every((x) => x === -Infinity) ? u.map(() => 0) : softmax(u);
}
