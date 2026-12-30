// The example traveller of a step: the controls that describe it, and what it chooses

import * as charts from "./charts.js";
import * as engine from "./engine.js";

const { escape, percent, format } = charts;

const words = (name) => name.replaceAll("_", " ");
const COLUMN_STARTS = { licence: 1, hh_size: 2, adults: 2, workers: 1, age: 40 }; // of columns; 0 for the others
const CARS = ["0 cars", "1 car", "2 cars", "3+ cars"];
const CLASSES = ["car", "transit", "walk or bike"];
const SUFFICIENCY = ["none", "fewer than adults", "one per adult"]; // the car sufficiencies 0, 1 and 2

const number = (name, label, start, min, max, step = 1, group) => ({ name, label, kind: "number", start, min, max, step, group });
const option = (name, label, start, options, group) => ({ name, label, kind: "option", start, options, group });
const flag = (name, label, start, group) => ({ name, label, kind: "flag", start, group });
const list = (labels) => labels.map((label, i) => [i, words(String(label))]);

// The knots, edges or categories of a term, which a column's slider reaches past
const points = (term) =>
  term.form === "by"
    ? [term.term, ...term.values].flatMap(points)
    : (term.knots ?? term.edges ?? (term.form === "categories" ? Object.keys(term.values).map(Number) : []));

// The columns of the persons or households that a file names, as [name, term], held in `values.columns`, but for
// those in `own`, which follow from other inputs of the traveller
function columnInputs(entries, group = "Columns", own = []) {
  const names = [...new Set(entries.map(([name]) => name))].filter((name) => !own.includes(name));
  return names.map((name) => {
    const reached = entries.filter(([other]) => other === name).flatMap(([, term]) => points(term).map((x) => Math.ceil(1.2 * x)));
    const start = COLUMN_STARTS[name] ?? 0;
    return number(`columns.${name}`, name, start, 0, Math.max(10, start, ...reached), 1, group);
  });
}

// {"columns.x": 1} as {columns: {x: 1}}
function nest(values) {
  const v = { columns: {}, zone: {}, dest: {} };
  for (const [name, value] of Object.entries(values)) {
    const [head, tail] = name.split(".");
    if (tail === undefined) v[name] = value;
    else v[head][tail] = value;
  }
  return v;
}

const card = (id, title, note = "") =>
  `<section class="sim-card" data-card="${id}"><h3>${title}</h3>${note ? `<p class="note">${note}</p>` : ""}<div></div></section>`;

// The inputs of a zone's columns, the home's or the destination's: they follow the zone picked until set. Those of
// accessibility measures are numbers to set
function zoneInputs(data, names, pick = "home", head = "zone") {
  const columns = names.filter((name) => !data.measures.includes(name));
  const measures = names
    .filter((name) => data.measures.includes(name))
    .map((name) => number(`${head}.${name}`, name, 0, 0, 0, "any", "Accessibility measures, from the model's skims"));
  if (!columns.length) return measures;
  const ids = data.zones.ids.map((id, i) => [i, `zone ${id}`]);
  const group = `${pick[0].toUpperCase()}${pick.slice(1)} zone`;
  return [
    option(pick, `${pick} zone`, 0, ids, group),
    ...columns.map((name) => ({ ...number(`${head}.${name}`, name, 0, 0, 0, "any", group), follows: true })),
    ...measures,
  ];
}
const followZone = (data, values, held, pick = "home", head = "zone") => {
  for (const [name, column] of Object.entries(data.zones.columns)) {
    if (`${head}.${name}` in values && !held.has(`${head}.${name}`)) values[`${head}.${name}`] = column[values[pick]];
  }
  return values;
};

// The width to draw a chart at, so that its text stays readable in a narrow card
const chartWidth = (element) => Math.max(340, element.clientWidth);

// Departure time and mode ----------------------------------------------------------------------------------------------

function departureMode(data, model) {
  const kinds = new Set(data.modes.map((mode) => mode.kind));
  const station = ["park_and_ride", "kiss_and_ride", "bike_and_ride"].some((kind) => kinds.has(kind));
  const transit = station || kinds.has("transit");
  const bands = data.departure.cost[0].length;
  const elastic = data.departure.terms.some((c) => c.cost_income_elasticity); // the income itself scales costs
  const columnTerms = (byMode) => Object.values(byMode).flatMap(Object.entries);
  const { columns, zoneColumns, segmentBy, segmentValues } = data.departure;
  // Whether a departure term or segment_departure tells income bands apart
  const banded = segmentBy === "income_band" || [...columnTerms(columns), ...columnTerms(zoneColumns)].some(([, term]) => term.by === "income_band");
  const segmentColumn = [null, "income_band", "car_sufficiency"].includes(segmentBy) ? [] : [[segmentBy, { knots: segmentValues }]];
  const type = Math.max(0, data.personTypes.indexOf("full_time_worker"));
  const incomes = elastic || columnTerms(data.departure.columns).some(([name]) => name === "income");
  const limits = data.incomeBands;
  const thousands = (limit) => `${format(limit / 1000)}k`;
  const bandNames = [`up to ${thousands(limits[0])}`, ...limits.slice(1).map((limit, i) => `${thousands(limits[i])} to ${thousands(limit)}`), `over ${thousands(limits.at(-1))}`];
  const groups = transit ? data.transitGroups : [];
  const fareName = (name) => (groups.length > 1 ? `fare, ${words(name)}` : "fare");
  const inputs = () => [
    number("distance", "distance (km)", 5, 0, 30, 0.5, "Tour"),
    option("sufficiency", "household cars", 2, list(SUFFICIENCY), "Tour"),
    option("type", "person type", type, list(data.personTypes), "Tour"),
    { ...flag("drives", "can drive", true, "Tour"), follows: true },
    ...((bands > 1 || banded) && !incomes ? [option("band", "household income", 1, list(bandNames), "Tour")] : []),
    ...(incomes ? [number("income", "household income", 80000, 0, 250000, 1000, "Tour")] : []),
    ...columnInputs([...columnTerms(columns), ...segmentColumn], "Tour", ["income"]),
    ...zoneInputs(data, [...new Set(columnTerms(data.departure.zoneColumns).map(([name]) => name))], "destination", "dest"),
    { ...number("car_time", "car time (min)", 0, 0, 90, 0.5, "Each way, from the distance"), follows: true },
    ...(kinds.has("transit") ? [{ ...number("transit_ivt", "in-vehicle time (min)", 0, 0, 120, 0.5, "Each way, from the distance"), follows: true }] : []),
    ...groups.map((name, g) => ({ ...number(`fare_${g}`, fareName(name), 0, 0, 20, 0.05, "Each way, from the distance"), follows: true })),
    number("car_speed", "car speed (km/h)", 35, 5, 100, 1, "Assumed level of service"),
    number("operating_cost", "car cost per km", data.operatingCost, 0, 1, 0.005, "Assumed level of service"),
    number("toll", "toll each way", 0, 0, 20, 0.5, "Assumed level of service"),
    ...(transit
      ? [
          number("transit_speed", "transit speed (km/h)", 20, 5, 80, 1, "Assumed level of service"),
          number("wait", "transit wait (min)", 10, 0, 40, 0.5, "Assumed level of service"),
          number("walk", "walk to stops (min)", 10, 0, 40, 0.5, "Assumed level of service"),
          number("boardings", "boardings (0: no transit)", 1, 0, 4, 1, "Assumed level of service"),
        ]
      : []),
    ...(station ? [number("access_km", "distance to the station (km)", 3, 0, 20, 0.5, "Assumed level of service")] : []),
    ...(kinds.has("park_and_ride") || kinds.has("bike_and_ride") ? [number("lot_cost", "station lot, a day", 0, 0, 30, 0.5, "Assumed level of service")] : []),
    number("parking", "parking per tour", 0, 0, Math.max(20, data.parking.cost), 0.5, "Parking at the destination"),
    number("parking_rate", "parking per hour", 0, 0, Math.max(10, data.parking.rate), 0.25, "Parking at the destination"),
    number("parking_cap", "hourly cap (0: none)", 0, 0, Math.max(50, data.parking.cap), 1, "Parking at the destination"),
  ];

  const solve = (values, held, purpose) => {
    const band = incomes ? data.incomeBands.filter((limit) => limit <= values.income).length : (values.band ?? 0);
    const settled = engine.settle(data, { ...nest(followZone(data, { ...values }, held, "destination", "dest")), purpose, band }, held);
    return { settled, ...engine.departureMode(data, settled) };
  };
  const clock = (h) => `${String((data.dayStart + h) % 24).padStart(2, "0")}:00`;
  // Shares by hour of leaving and of returning, of the 24 x 24 shares
  const margins = (hours) => [0, 1].map((side) => Array.from({ length: 24 }, (_, h) => hours.reduce((sum, x, i) => sum + ((side ? i % 24 : Math.floor(i / 24)) === h ? x : 0), 0)));

  const charges = [["cost", "a tour"], ["rate", "an hour"]].flatMap(([key, unit]) => (data.parking[key] ? [`${format(data.parking[key])} ${unit}`] : []));
  const parking = charges.length ? ` The land use charges up to ${charges.join(" and ")} for parking.` : "";
  return {
    purposes: true,
    inputs,
    // Education tours start as a school child's
    start: (purpose) => (data.purposes[purpose] === "education" && data.personTypes.includes("school_child") ? { type: data.personTypes.indexOf("school_child") } : {}),
    settle: (values, held, purpose) => {
      const t = solve(values, held, purpose).settled;
      const followed = { drives: t.drives, car_time: t.car_time, transit_ivt: t.transit_ivt };
      groups.forEach((_, g) => (followed[`fare_${g}`] = t[`fare_${g}`]));
      const known = Object.entries(followed).filter(([name]) => name in values);
      return followZone(data, { ...values, ...Object.fromEntries(known) }, held, "destination", "dest");
    },
    note: `An example, not a forecast. The model's skims aren't read: times, fares and parking are the assumptions below, the same all day, and fare zones cost nothing. The shares are those of a person's first tour of the day.${parking}`,
    cards: [
      card("tree", "Choice tree and shares", "λ is the scale of a nest, relative to the root's 1"),
      card("response", "How the shares respond"),
      card("why", "Why one mode and not another", "What each term adds to the utility of the first over the second"),
      card("hours", "When this traveller goes", "Shares of the hours of leaving and returning, the darker the larger"),
    ],
    targets: (purpose) => (model.hourTargets.departure?.[data.purposes[purpose]] || model.hourTargets.return?.[data.purposes[purpose]] ? card("targets", "Surveyed hours against the departure terms", "The terms of the purpose alone, without person type or mode shifts, level of service or this traveller") : ""),
    draw(part, values, state) {
      const { held, purpose } = state;
      const result = solve(values, held, purpose);
      const modeColor = (m) => charts.color(m);
      const tree = (nestAt, name, share) => ({
        name,
        share,
        color: nestAt < 0 ? "var(--ink)" : "var(--ink-muted)",
        scale: nestAt < 0 ? 1 : data.departure.nestScale[purpose][nestAt],
        alternatives: [
          ...data.modes.flatMap((mode, m) => (mode.nest === nestAt ? [{ name: mode.name, share: result.shares[m], color: modeColor(m) }] : [])),
          ...data.nests.flatMap((child, n) => (child.parent === nestAt ? [tree(n, child.name, result.nests[n])] : [])),
        ],
      });
      part("tree").innerHTML =
        (result.shares.some((s) => s > 0) ? "" : '<p class="warning">No mode is available to this traveller.</p>') +
        charts.choiceTree(tree(-1, "root", 1), chartWidth(part("tree")));

      const variables = inputs().filter((v) => v.kind === "number" && !/^(columns|dest)\./.test(v.name));
      const variable = variables.find((v) => v.name === state.x) ?? variables[0];
      const xs = Array.from({ length: 61 }, (_, i) => variable.min + (i * (variable.max - variable.min)) / 60);
      const swept = xs.map((x) => solve({ ...values, [variable.name]: x }, new Set([...held, variable.name]), purpose).shares);
      const fixed = variable.name === "distance" ? ["car_time", "transit_ivt", ...groups.map((_, g) => `fare_${g}`)].filter((name) => held.has(name)) : [];
      part("response").innerHTML = `<label class="picker">Mode shares against <select data-choose="x">${variables.map((v) => `<option value="${v.name}"${v === variable ? " selected" : ""}>${escape(v.label)}</option>`).join("")}</select></label>
        ${fixed.length ? `<p class="note">${fixed.length === 1 ? "One value you set stays" : "Values you set stay"} the same at every distance.</p>` : ""}
        ${charts.lines({ x: xs, width: chartWidth(part("response")), label: variable.label, mark: values[variable.name], valueText: percent, series: data.modes.map((mode, m) => ({ name: mode.name, color: modeColor(m), values: swept.map((s) => s[m]) })) })}`;

      const open = data.modes.map((_, m) => m).filter((m) => result.modes[m].terms);
      const ranked = [...open].sort((a, b) => result.shares[b] - result.shares[a]);
      const one = open.includes(state.one) ? state.one : ranked[0];
      const other = open.includes(state.other) ? state.other : ranked.find((m) => m !== one);
      if (other === undefined) part("why").innerHTML = '<p class="note">Fewer than two modes are available.</p>';
      else {
        const [a, b] = [result.modes[one].terms, result.modes[other].terms];
        const items = [...new Set([...Object.keys(a), ...Object.keys(b)])]
          .map((name) => ({ name, value: (a[name] ?? 0) - (b[name] ?? 0), tip: `${name}\n${data.modes[one].name}: ${format(a[name] ?? 0)}\n${data.modes[other].name}: ${format(b[name] ?? 0)}` }))
          .filter((item) => Math.abs(item.value) > 1e-9)
          .sort((x, y) => Math.abs(y.value) - Math.abs(x.value));
        const total = items.reduce((sum, item) => sum + item.value, 0);
        const pick = (id, chosen) => `<select data-choose="${id}" aria-label="Mode">${open.map((m) => `<option value="${m}"${m === chosen ? " selected" : ""}>${escape(data.modes[m].name)}</option>`).join("")}</select>`;
        part("why").innerHTML = `<div class="picker">${pick("one", one)} against ${pick("other", other)}</div>${charts.effects([...items, { name: "All the terms", value: total, total: true }])}`;
      }

      const hours = Array.from({ length: 24 }, (_, h) => h);
      const hourLines = (series, label) => charts.lines({ x: hours, width: chartWidth(part("hours")), label, tickAt: hours.filter((h) => h % (chartWidth(part("hours")) < 450 ? 6 : 3) === 0), tickText: clock, valueText: percent, series });
      const [leave, back] = margins(result.hours);
      part("hours").innerHTML = `${charts.hourGrid(result.hours, clock)}${hourLines(
        [
          { name: "leave", color: charts.color(0), values: leave },
          { name: "return", color: charts.color(1), values: back },
        ],
        "hour",
      )}`;

      const target = part("targets");
      if (!target) return;
      const terms = margins(engine.termShares(data, purpose));
      const surveyed = (side) => {
        const found = model.hourTargets[side]?.[data.purposes[purpose]];
        return found && hours.map((h) => found[(data.dayStart + h) % 24] ?? 0);
      };
      target.innerHTML = ["departure", "return"]
        .flatMap((side, i) => {
          const values = surveyed(side);
          if (!values) return [];
          return [
            hourLines(
              [
                { name: "terms alone", color: charts.color(i), values: terms[i] },
                { name: "surveyed", color: "var(--ink)", values, dash: true },
              ],
              i ? "hour of return" : "hour of leaving",
            ),
          ];
        })
        .join("");
    },
  };
}

// The other choices ----------------------------------------------------------------------------------------------------

// A choice whose shares follow from the values alone: its bars, its response to each variable and, with `rows`, its
// shares for each of a set of travellers
function simple({ purposes = false, inputs, settle = (values) => values, note, alternatives, shares, x, rows, after }) {
  return {
    purposes,
    inputs,
    settle,
    note: `An example, not a forecast. ${note ?? ""}`,
    cards: [card("shares", "Shares"), card("response", "How the shares respond"), ...(rows ? [card("rows", rows.title)] : [])],
    draw(part, values, state) {
      const names = alternatives(state.purpose);
      const of = (v) => shares(nest(v), state.purpose);
      const now = of(values);
      part("shares").innerHTML = charts.bars(names, now) + (after ? `<p class="note">${after(now)}</p>` : "");
      const variables = inputs(state.purpose).filter((v) => v.kind === "number" && v.max > v.min);
      // Until one is picked, the preferred variable, or the first that moves the shares
      const moves = (v) => {
        const [low, high] = [v.min, v.max].map((value) => of(settle({ ...values, [v.name]: value }, state.held, state.purpose)));
        return low.some((share, i) => Math.abs(share - high[i]) > 0.001);
      };
      const variable = variables.find((v) => v.name === state.x) ?? [...variables].sort((a, b) => (b.name === x) - (a.name === x)).find(moves) ?? variables[0];
      if (variable) {
        const points = Math.min(61, Math.round((variable.max - variable.min) / variable.step) + 1);
        const xs = Array.from({ length: points }, (_, i) => variable.min + (i * (variable.max - variable.min)) / (points - 1));
        const swept = xs.map((value) => of(settle({ ...values, [variable.name]: value }, state.held, state.purpose)));
        part("response").innerHTML = `<label class="picker">Against <select data-choose="x">${variables.map((v) => `<option value="${v.name}"${v === variable ? " selected" : ""}>${escape(v.label)}</option>`).join("")}</select></label>
          ${charts.lines({ x: xs, width: chartWidth(part("response")), label: variable.label, mark: values[variable.name], valueText: percent, series: names.map((name, i) => ({ name, color: charts.color(i), values: swept.map((s) => s[i]) })) })}`;
      }
      if (rows) {
        const table = rows.labels.map((_, r) => of(settle({ ...values, [rows.name]: r }, state.held, state.purpose)));
        part("rows").innerHTML = charts.stacked(rows.labels.map(words), names.map((name, i) => ({ name, color: charts.color(i), values: table.map((s) => s[i]) })), values[rows.name]);
      }
    },
  };
}

function carOwnership(data) {
  const { terms, household_columns, zone_columns } = data.car;
  const used = (name) => !engine.isZero(terms[name]);
  return simple({
    inputs: () => [
      number("adults", "adults", 2, 0, 6, 1, "Household"),
      number("workers", "workers", 1, 0, 6, 1, "Household"),
      number("children", "children", 0, 0, 6, 1, "Household"),
      number("income", "household income", 80000, 0, 250000, 1000, "Household"),
      ...["work_accessibility", "shopping_accessibility"].filter(used).map((name) => number(name, words(name), 0, -5, 20, 0.1, "Accessibility")),
      ...columnInputs(Object.entries(household_columns), "Household", ["income"]),
      ...zoneInputs(data, Object.keys(zone_columns)),
    ],
    settle: (values, held) => followZone(data, { ...values }, held),
    note: ["work_accessibility", "shopping_accessibility"].some(used)
      ? "The accessibility terms need the model's skims: set them below, taken as the same whatever the cars."
      : "",
    alternatives: () => CARS,
    shares: (v) => engine.carOwnership(data, { work_accessibility: 0, shopping_accessibility: 0, ...v }),
    x: "income",
  });
}

function workFromHome(data) {
  const tiers = Object.entries(data.workFromHome);
  const logsum = tiers.some(([, tier]) => !engine.isZero(tier.commute_logsum));
  return simple({
    inputs: () => [
      option("sector", "sector", 0, list(data.sectors), "Worker"),
      flag("part_time", "works part time", false, "Worker"),
      number("income", "household income", 80000, 0, 250000, 1000, "Worker"),
      ...columnInputs(tiers.flatMap(([, tier]) => Object.entries(tier.person_columns)), "Worker", ["income"]),
      ...(logsum ? [number("commute_logsum", "commute logsum", 0, -10, 20, 0.1, "Accessibility")] : []),
      ...zoneInputs(data, [...new Set(tiers.flatMap(([, tier]) => Object.keys(tier.zone_columns)))]),
    ],
    settle: (values, held) => followZone(data, { ...values }, held),
    note: logsum ? "The commute logsum needs the model's skims: set it below." : "",
    alternatives: () => ["commutes", ...tiers.map(([name]) => (name === "home" ? "from home" : words(name)))],
    shares: (v) => engine.workFromHome(data, { ...v, part_time: v.part_time ? 1 : 0, commute_logsum: v.commute_logsum ?? 0 }),
    after: (shares) => `At home on a given day: ${percent(tiers.reduce((sum, [, tier], i) => sum + shares[i + 1] * (1 - (tier.commute_probability ?? 0)), 0))} of such workers.`,
    x: "income",
    rows: { title: "By sector", name: "sector", labels: data.sectors },
  });
}

function tourFrequency(data) {
  const type = Math.max(0, data.personTypes.indexOf("full_time_worker"));
  const columns = (purpose, section) => Object.entries(data.frequency[purpose][section]);
  const uses = (purpose, name) => !engine.isZero(data.frequency[purpose][name]);
  return simple({
    purposes: true,
    inputs: (purpose) => [
      option("type", "person type", type, list(data.personTypes), "Person"),
      number("tours_so_far", "tours of earlier purposes", 0, 0, 6, 1, "Person"),
      number("income", "household income", 80000, 0, 250000, 1000, "Person"),
      ...(columns(purpose, "household_columns").some(([name]) => name === "car_sufficiency")
        ? [option("sufficiency", "household cars", 2, list(SUFFICIENCY), "Person")]
        : []),
      ...(uses(purpose, "accessibility") ? [number("accessibility", "accessibility (logsum)", 0, -5, 20, 0.1, "Person")] : []),
      ...columnInputs([...columns(purpose, "person_columns"), ...columns(purpose, "household_columns")], "Person", ["income", "car_sufficiency"]),
      ...zoneInputs(data, Object.keys(data.frequency[purpose].zone_columns)),
    ],
    settle: (values, held) => followZone(data, { ...values }, held),
    note: "Accessibility, where the purpose uses it, needs the model's skims: set it below.",
    alternatives: (purpose) => Array.from({ length: data.maxTours[purpose] + 1 }, (_, k) => `${k} tour${k === 1 ? "" : "s"}`),
    shares: (v, purpose) => engine.tourFrequency(data, purpose, { accessibility: 0, ...v }),
    after: (shares) => `${format(shares.reduce((sum, s, k) => sum + s * k, 0))} tours a day on average.`,
    x: "tours_so_far",
    rows: { title: "By person type", name: "type", labels: data.personTypes },
  });
}

function stopNumber(data) {
  const transit = data.modes.some((mode) => mode.kind === "transit");
  const labels = transit ? CLASSES : [CLASSES[0], CLASSES[2]];
  const modeClass = (v) => (transit ? v.mode : 2 * v.mode);
  const more = data.maxStops > 1;  // then the numbers of stops on one leg
  const sections = (purpose) => [data.stops[purpose], ...(more ? [data.stopNumbers[purpose]] : [])];
  const columns = (purpose, section) => sections(purpose).flatMap((f) => Object.entries(f[section]));
  const uses = (purpose, name) => sections(purpose).some((f) => !engine.isZero(f[name]));
  return simple({
    purposes: true,
    inputs: (purpose) => [
      number("hours", "hours away", 8, 0, 23, 1, "Tour"),
      ...(uses(purpose, "return_hour") ? [number("return_hour", "hour of return", 17, 0, 23, 1, "Tour")] : []),
      ...(uses(purpose, "distance") ? [number("distance", "distance (km)", 5, 0, 30, 0.5, "Tour")] : []),
      option("mode", "mode", 0, list(labels), "Tour"),
      ...(more ? [option("leg", "leg", 0, list(["outbound", "return"]), "Tour")] : []),
      ...columnInputs([...columns(purpose, "person_columns"), ...columns(purpose, "household_columns")], "Tour"),
      ...zoneInputs(data, [...new Set(columns(purpose, "zone_columns").map(([name]) => name))]),
    ],
    settle: (values, held) => followZone(data, { ...values }, held),
    alternatives: () => (more
      ? ["no stop", ...Array.from({ length: data.maxStops }, (_, k) => `${k + 1} stop${k ? "s" : ""}`)]
      : ["no stop", "outbound", "return", "both"]),
    shares: (v, purpose) => (more
      ? engine.stopsOnLeg(data, purpose, v, modeClass(v), v.leg)
      : engine.stopNumber(data, purpose, v, modeClass(v))),
    x: "hours",
    rows: { title: "By mode", name: "mode", labels },
  });
}

function outOfHome(data) {
  const own = data.outOfHome;
  const transit = data.modes.some((mode) => mode.kind === "transit");
  const clock = (h) => `${String((data.dayStart + h) % 24).padStart(2, "0")}:00`;
  const hours = Array.from({ length: 24 }, (_, h) => h);
  const at = (hour) => (hour - data.dayStart + 24) % 24; // the hour from day_start of a clock hour
  const made = own.anchors.map((a) => own.number[a]);
  const columns = (section) => made.flatMap((n) => Object.entries(n[section]));
  const purposes = Object.keys(own.destination).map(Number);
  const type = Math.max(0, data.personTypes.indexOf("full_time_worker"));
  const driver = Math.max(0, data.modes.findIndex((mode) => mode.kind === "car_driver"));
  const inputs = () => [
    option("tour", "anchor tour's purpose", 0, list(own.anchors.map((a) => data.purposes[a])), "Anchor tour"),
    option("mode", "anchor tour's mode", driver, list(data.modes.map((mode) => mode.name)), "Anchor tour"),
    option("arrival", "arrives", at(8), hours.map((h) => [h, clock(h)]), "Anchor tour"),
    option("leaves", "leaves for home", at(17), hours.map((h) => [h, clock(h)]), "Anchor tour"),
    option("type", "person type", type, list(data.personTypes), "Person"),
    flag("drives", "can drive", true, "Person"),
    ...columnInputs(columns("person_columns"), "Person"),
    ...zoneInputs(data, [...new Set(columns("zone_columns").map(([name]) => name))], "anchor"),
    option("purpose", "its purpose", 0, list(purposes.map((p) => data.purposes[p])), "Out-of-home tour"),
    number("distance", "distance (km)", 1, 0, 15, 0.1, "Out-of-home tour"),
    number("away", "hours away", 1, 0, 3, 1, "Out-of-home tour"),
    number("car_speed", "car speed (km/h)", 30, 5, 100, 1, "Assumed level of service"),
    number("toll", "toll each way", 0, 0, 20, 0.5, "Assumed level of service"),
    ...(transit
      ? [
          number("transit_speed", "transit speed (km/h)", 20, 5, 80, 1, "Assumed level of service"),
          number("wait", "transit wait (min)", 10, 0, 40, 0.5, "Assumed level of service"),
          number("walk", "walk to stops (min)", 5, 0, 40, 0.5, "Assumed level of service"),
          number("boardings", "boardings (0: no transit)", 1, 0, 4, 1, "Assumed level of service"),
        ]
      : []),
    number("parking", "parking per visit", 0, 0, Math.max(20, data.parking.cost), 0.5, "Parking at the destination"),
    number("parking_rate", "parking per hour", 0, 0, Math.max(10, data.parking.rate), 0.25, "Parking at the destination"),
    number("parking_cap", "hourly cap (0: none)", 0, 0, Math.max(50, data.parking.cap), 1, "Parking at the destination"),
  ];
  return {
    inputs,
    settle: (values, held) => followZone(data, { ...values }, held, "anchor"),
    note: "An example, not a forecast. The model's skims aren't read: the distance, speeds and fares are the assumptions below, and fare zones cost nothing. The hours are those of the first out-of-home tour of the anchor tour.",
    cards: [
      card("number", "Tours during the stay", "Against hours from arriving to leaving for home"),
      card("purpose", "Purpose"),
      card("hours", "When it leaves, and how long it is away"),
      card("modes", "Mode", "Against the distance to the destination"),
      card("distance", "Destination", "The factor of distance alone on a zone's odds, against a zone 1 km away"),
    ],
    draw(part, values) {
      const v = nest(values);
      const anchor = own.anchors[v.tour];
      const purpose = purposes[v.purpose];
      const stay = Math.max(v.leaves - v.arrival, 0);
      const names = Array.from({ length: own.max + 1 }, (_, k) => `${k} tour${k === 1 ? "" : "s"}`);
      const series = (labels, shares) => labels.map((name, i) => ({ name: words(name), color: charts.color(i), values: shares.map((s) => s[i]) }));

      const stays = Array.from({ length: 17 }, (_, h) => h);
      const byStay = stays.map((h) => engine.outOfHomeNumber(data, anchor, { ...v, stay: h }));
      part("number").innerHTML = charts.bars(names, engine.outOfHomeNumber(data, anchor, { ...v, stay })) +
        charts.lines({ x: stays, width: chartWidth(part("number")), label: "hours of the stay", mark: stay, valueText: percent, series: series(names, byStay) });

      const weights = own.purpose[anchor];
      const given = weights.map((w, p) => p).filter((p) => weights[p] > 0);
      part("purpose").innerHTML = charts.bars(given.map((p) => words(data.purposes[p])), given.map((p) => weights[p]));

      const pairs = engine.outOfHomeHours(data, anchor, v.arrival + 1, v.leaves);
      const leaving = hours.map((h) => pairs.slice(4 * h, 4 * h + 4).reduce((a, b) => a + b, 0));
      const away = [0, 1, 2, 3].map((d) => pairs.reduce((sum, x, i) => sum + (i % 4 === d ? x : 0), 0));
      part("hours").innerHTML = stay < 1
        ? '<p class="note">A stay under an hour has no out-of-home tours.</p>'
        : charts.lines({ x: hours, width: chartWidth(part("hours")), label: "hour of leaving", tickText: clock, tickAt: hours.filter((h) => h % 3 === 0), valueText: percent, series: [{ name: "leave", color: charts.color(0), values: leaving }] }) +
          charts.bars(["0 hours", "1 hour", "2 hours", "3 hours or more"], away);

      const km = Array.from({ length: 61 }, (_, i) => i / 4);
      const modeNames = data.modes.map((mode) => mode.name);
      part("modes").innerHTML = charts.bars(modeNames.map(words), engine.outOfHomeModes(data, purpose, v)) +
        charts.lines({ x: km, width: chartWidth(part("modes")), label: "distance (km)", mark: v.distance, valueText: percent, series: series(modeNames, km.map((distance) => engine.outOfHomeModes(data, purpose, { ...v, distance }))) });

      const term = own.destination[purpose].distance;
      const factor = km.map((x) => Math.exp(engine.evaluate(term, x) - engine.evaluate(term, 1)));
      part("distance").innerHTML = charts.lines({ x: km, width: chartWidth(part("distance")), label: "distance (km)", mark: v.distance, series: [{ name: words(data.purposes[purpose]), color: charts.color(0), values: factor }] });
    },
  };
}

const SIMULATORS = {
  departure_mode: departureMode,
  car_ownership: carOwnership,
  work_location: workFromHome,
  tour_frequency: tourFrequency,
  stops: stopNumber,
  out_of_home: outOfHome,
};

function control(v, value, held) {
  const inputs = {
    number: () => `${v.max > v.min ? `<input type="range" min="${v.min}" max="${v.max}" step="${v.step}" value="${value}" aria-label="${escape(v.label)}">` : "<span></span>"}<input type="number" step="any" value="${+(+value).toPrecision(4)}" aria-label="${escape(v.label)}">`,
    flag: () => `<input type="checkbox" class="form-check-input"${value ? " checked" : ""} aria-label="${escape(v.label)}">`,
    option: () => `<select class="form-select form-select-sm" aria-label="${escape(v.label)}">${v.options.map(([o, label]) => `<option value="${o}"${o === value ? " selected" : ""}>${escape(label)}</option>`).join("")}</select>`,
  };
  return `<div class="variable ${v.kind}${v.follows ? " follows" : ""}${held ? " is-held" : ""}" data-name="${escape(v.name)}"><span title="${escape(v.label)}">${escape(words(v.label))}</span>${inputs[v.kind]()}</div>`;
}

// Draws the simulator of a node into `root`, keeping what was set in `saved`; false where the node has none
export function simulate(root, node, model, saved) {
  const data = model.simulator;
  const sim = SIMULATORS[node]?.(data, model);
  if (!sim) return false;
  if (!saved.has(node)) saved.set(node, { values: {}, held: new Set(), purpose: 0 });
  const state = saved.get(node);
  let inputs;

  // The values of the inputs: those set, and the others at their start or following from them
  const values = () => {
    const start = sim.start?.(state.purpose) ?? {};
    for (const v of inputs) if (!state.held.has(v.name)) state.values[v.name] = start[v.name] ?? v.start;
    return sim.settle(state.values, state.held, state.purpose);
  };

  function build() {
    inputs = sim.inputs(state.purpose);
    const now = values();
    Object.assign(state.values, now);
    const groups = Map.groupBy(inputs, (v) => v.group);
    const segments = sim.purposes
      ? `<div class="segments" role="group" aria-label="Purpose">${data.purposes.map((name, p) => `<button type="button" data-purpose="${p}" aria-pressed="${p === state.purpose}">${escape(words(name))}</button>`).join("")}</div>`
      : "";
    root.innerHTML = `${segments}<p class="note">${sim.note}</p><div class="step-grid">
      <div class="step-main">${sim.cards.join("")}${sim.targets?.(state.purpose) ?? ""}</div>
      <div class="traveller"><h3>Traveller</h3>${[...groups]
        .map(([group, list]) => `<fieldset><legend>${group}</legend>${list.map((v) => control(v, now[v.name], state.held.has(v.name))).join("")}</fieldset>`)
        .join("")}<button type="button" class="btn btn-sm btn-outline-secondary" data-reset>Reset</button></div>
    </div>`;
    draw();
  }

  const part = (id) => root.querySelector(`[data-card="${id}"] > div`);
  const draw = () => sim.draw(part, values(), state);

  let waiting = false;
  root.oninput = ({ target }) => {
    const row = target.closest(".variable");
    if (!row) return;
    const v = inputs.find((input) => input.name === row.dataset.name);
    if (v.kind === "number" && target.value === "") return;
    state.values[v.name] = v.kind === "flag" ? target.checked : +target.value;
    state.held.add(v.name);
    row.classList.add("is-held");
    for (const other of row.querySelectorAll("input")) if (other !== target && v.kind === "number") other.value = target.value;
    // What follows from the variable moves with it
    const now = values();
    for (const other of root.querySelectorAll(".variable.follows:not(.is-held)")) {
      for (const input of other.querySelectorAll("input")) {
        if (input.type === "checkbox") input.checked = now[other.dataset.name];
        else input.value = +(+now[other.dataset.name]).toPrecision(4);
      }
    }
    if (!waiting) requestAnimationFrame(() => ((waiting = false), draw()));
    waiting = true;
  };
  root.onchange = ({ target }) => {
    const choose = target.dataset.choose;
    if (!choose) return;
    state[choose] = choose === "x" ? target.value : +target.value;
    draw();
  };
  root.onclick = ({ target }) => {
    if (target.dataset.purpose !== undefined) state.purpose = +target.dataset.purpose;
    else if (target.dataset.reset !== undefined) {
      state.held.clear();
      state.values = {};
    } else return;
    build();
  };
  build();
  return true;
}
