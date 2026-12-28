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

// What a mode's utility is made of, out and back, but for the departure terms; null where the tour can't take it
function utilityTerms(data, t, m, cost) {
  const mode = data.modes[m];
  const c = data.departure.terms[t.purpose];
  const kind = mode.kind;
  if (DRIVES.includes(kind) && (!t.sufficiency || !t.drives)) return null;
  const terms = { Constant: data.departure.asc[t.purpose][t.sufficiency][m] };
  const add = (name, value) => (terms[name] = (terms[name] ?? 0) + value);
  const station = ACCESS.includes(kind);

  if (kind === "car_driver") {
    add("Car time", 2 * c.car_time * t.car_time);
    add("Operating cost", 2 * cost * t.operating_cost * t.distance);
    add("Tolls", 2 * cost * t.toll);
    add("Parking per tour", cost * c.parking_share * t.parking);
  } else if (kind === "car_passenger") {
    add("Passenger time", 2 * c.car_passenger_time * t.car_time);
    add("Operating cost", 2 * cost * c.passenger_cost_share * t.operating_cost * t.distance);
    add("Tolls", 2 * cost * c.passenger_cost_share * t.toll);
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
    add("Fare", 2 * cost * paid);
  }
  if (kind === "park_and_ride" || kind === "kiss_and_ride") {
    add("Car time to the station", (2 * c.access_car_time * 60 * t.access_km) / t.car_speed);
  }
  if (kind === "park_and_ride") add("Operating cost", 2 * cost * t.operating_cost * t.access_km);
  if (kind === "bike_and_ride") {
    if (t.access_km > mode.maxKm) return null;
    add("Bike time", (2 * c.bike_time * 60 * t.access_km) / mode.speed);
  }
  if (kind === "park_and_ride" || kind === "bike_and_ride") add("Station lot cost", cost * t.lot_cost);
  for (const [column, beta] of Object.entries(data.departure.columns[mode.name] ?? {})) {
    add(column, beta * (t.columns[column] ?? 0));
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

// Shares of the hour pairs from the departure terms of a purpose alone, without person type shifts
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
  const cost = d.cost[p][d.cost[p].length > 1 ? t.band : 0];
  const scale = d.timeScale[p];
  const [out, ret, duration] = [d.out[p][t.type], d.ret[p][t.type], d.duration[p][t.type]];
  const hourly = t.parking_rate
    ? (n) => cost * d.terms[p].parking_share * Math.min(t.parking_rate * Math.max(n, 1), t.parking_cap || Infinity)
    : undefined;
  const plain = departure(hourPairs(out, ret, duration), scale);
  const parked = hourly ? departure(hourPairs(out, ret, duration, hourly), scale) : plain;

  const modes = data.modes.map((mode, m) => {
    const terms = utilityTerms(data, t, m, cost);
    const hours = mode.kind === "car_driver" ? parked : plain;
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
  const values = { constant: 1, adults: v.adults, workers: v.workers, children: v.children };
  values.log_income = logIncome(v.income);
  values.income = Math.max(v.income, 0);
  values.work_accessibility = v.work_accessibility;
  values.shopping_accessibility = v.shopping_accessibility;
  const u = [0, 1, 2, 3].map((cars) => {
    let x = 0;
    for (const [name, beta] of Object.entries(terms)) x += beta[cars] * values[name];
    for (const [name, beta] of Object.entries(household_columns)) x += beta[cars] * (v.columns[name] ?? 0);
    for (const [name, beta] of Object.entries(zone_columns)) x += beta[cars] * (v.zone[name] ?? 0);
    return x;
  });
  return softmax(u);
}

// Shares of commuting and of each tier of work from home
export function workFromHome(data, v) {
  const tiers = Object.values(data.workFromHome).map((tier) => {
    let x = tier.constant + tier.part_time * v.part_time + (tier.income_100k * v.income) / 100_000;
    x += tier.sector[data.sectors[v.sector]] + tier.commute_logsum * v.commute_logsum;
    for (const [name, beta] of Object.entries(tier.person_columns)) x += beta * (v.columns[name] ?? 0);
    return x;
  });
  return softmax([0, ...tiers]);
}

// The probability of 0, 1, …, max_tours tours of a purpose: a chain of binary logits
export function tourFrequency(data, purpose, v) {
  const f = data.frequency[purpose];
  let value = f.person_type[data.personTypes[v.type]] + f.tours_so_far * v.tours_so_far;
  value += f.log_income * logIncome(v.income) + f.accessibility * v.accessibility;
  value += f.income * Math.max(v.income, 0);
  for (const [name, beta] of Object.entries(f.person_columns)) value += beta * (v.columns[name] ?? 0);
  for (const [name, beta] of Object.entries(f.household_columns)) value += beta * (v.columns[name] ?? 0);
  for (const [name, beta] of Object.entries(f.zone_columns)) value += beta * (v.zone[name] ?? 0);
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

// Shares of no stop, a stop outbound, on the return and both. mode: 0 car, 1 transit, 2 walk or bike
export function stopNumber(data, purpose, hours, mode) {
  const f = data.stops[purpose];
  return softmax(f.constant.map((c, i) => c + f.duration[i] * hours + (mode === 1 ? f.transit[i] : 0) + (mode === 2 ? f.active[i] : 0)));
}
