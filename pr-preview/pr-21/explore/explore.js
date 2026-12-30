// The Explore page: loads Pyodide on the first click, writes the model's files into its file system and shows what
// explore.py returns, the steps in a list beside the open one. The files never leave the browser.

import { escape, format, startTooltips } from "./charts.js";
import { simulate } from "./simulate.js";

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
const SKIPPED = new Set([".git", ".venv", "node_modules", "path_files"]); // folders of a dropped folder not to walk

const element = (id) => document.getElementById(id);
const folder = element("explore-folder");
const example = element("explore-example");
const status = element("explore-status");
const error = element("explore-error");
const intro = element("explore-intro");
const app = element("explore-app");
const search = element("explore-search");
const list = element("explore-list");
const detail = element("explore-detail");

let runtime; // the promise of Pyodide and the explore module
let model; // what open_model returned of the model open
let explore; // the module, once a model is open
let map; // the SVG of the model's steps
const panels = new Map(); // the HTML of each node's figures
const saved = new Map(); // the traveller of each step
const units = { unit: "coefficient", band: 0, share: false }; // how the tables show their values
let focus; // the warning to scroll to
const closed = new Set(); // the warning boxes closed, by node

// Lets the browser show a message before Python blocks the page
const paint = () => new Promise((resolve) => setTimeout(resolve, 50));

async function fetchBytes(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return response.arrayBuffer();
}

async function start() {
  status.textContent = "Downloading Python…";
  const { loadPyodide } = await import(`${PYODIDE}pyodide.mjs`);
  const pyodide = await loadPyodide();
  status.textContent = "Downloading numpy, pandas, PyYAML and matplotlib…";
  await pyodide.loadPackage(["numpy", "pandas", "pyyaml", "matplotlib"]);
  status.textContent = "Starting Python…";
  pyodide.unpackArchive(await fetchBytes("simpletour_views.zip"), "zip", { extractDir: "/views" });
  pyodide.runPython("import sys; sys.path.insert(0, '/views')");
  await paint();
  const explore = pyodide.pyimport("explore");
  status.textContent = ""; // the folder dialog may be cancelled
  return { pyodide, explore };
}

function load() {
  runtime ??= start().catch((failure) => {
    runtime = undefined; // the next click tries again
    throw failure;
  });
  return runtime;
}

// pandas needs pyarrow to read a Parquet table
async function loadPyarrow(python, paths) {
  if (!paths.some((path) => path.endsWith(".parquet"))) return;
  status.textContent = "Downloading pyarrow, for the Parquet tables…";
  await python.pyodide.loadPackage("pyarrow");
  python.explore.find_pyarrow();
}

// Opens the model that `provide` writes into the file system, returning the paths of its settings and of its
// calibration targets
async function openModel(provide) {
  model = explore = undefined;
  panels.clear();
  saved.clear();
  closed.clear();
  search.value = "";
  document.body.classList.remove("explore-loaded");
  error.hidden = app.hidden = true;
  intro.hidden = false;
  history.replaceState(null, "", location.pathname);
  try {
    const python = await load();
    status.textContent = "Reading the model…";
    python.pyodide.runPython("import shutil; shutil.rmtree('/model', ignore_errors=True)");
    const { settings, targets } = await provide(python);
    const needed = JSON.parse(python.explore.model_files(settings));
    await loadPyarrow(python, needed?.tables ?? []);
    status.textContent = "Checking the model…";
    await paint();
    const result = JSON.parse(python.explore.open_model(settings, targets ?? ""));
    if (result.error) {
      fail("A file of the model needs fixing.", result.error);
      return;
    }
    map = (await mermaid.render("explore-diagram", result.diagram)).svg;
    [model, explore] = [result, python.explore];
    status.textContent = "";
    intro.hidden = true;
    app.hidden = false;
    document.body.classList.add("explore-loaded"); // the page's header goes, for room
    show();
  } catch (failure) {
    fail("The model could not be opened.", failure.message);
  }
}

function fail(title, message) {
  status.textContent = "";
  error.replaceChildren(Object.assign(document.createElement("strong"), { textContent: title }));
  error.append(Object.assign(document.createElement("pre"), { textContent: message, className: "mb-0 mt-2" }));
  error.hidden = false;
}

async function write(pyodide, path, file) {
  pyodide.FS.mkdirTree(path.slice(0, path.lastIndexOf("/")));
  pyodide.FS.writeFile(path, new Uint8Array(await file.arrayBuffer()));
}

// Writes the settings and the files that the views read, and no others: a model folder can hold gigabytes
function openFolder(files) {
  const depth = (path) => path.split("/").length;
  const shallowest = (name, preferred = () => false) =>
    [...files.keys()]
      .filter((path) => path.endsWith(`/${name}`))
      .sort((a, b) => preferred(b) - preferred(a) || depth(a) - depth(b))[0];
  const settings = shallowest("settings.yml", (path) => path.endsWith("/demand_model/settings.yml"));
  const targets = shallowest("calibration_targets.yml");
  openModel(async (python) => {
    if (!settings) throw new Error("The folder has no settings.yml.");
    await write(python.pyodide, settings, files.get(settings));
    if (targets) await write(python.pyodide, targets, files.get(targets));
    const fares = JSON.parse(python.explore.fare_tables(settings));
    for (const path of fares) {
      if (files.has(path)) await write(python.pyodide, path, files.get(path));
    }
    await loadPyarrow(python, fares); // model_files loads the settings, which read the fare tables
    const needed = JSON.parse(python.explore.model_files(settings));
    const top = settings.split("/").slice(0, 3).join("/"); // the folder opened
    const outside = [...fares, ...(needed?.tables ?? []), ...(needed?.databases ?? [])].filter((path) => !path.startsWith(`${top}/`));
    if (outside.length) {
      const base = settings.split("/").slice(0, -1);
      const relative = (parts, i = 0) => {
        while (base[i] === parts[i]) i++;
        return [...base.slice(i).map(() => ".."), ...parts.slice(i)].join("/");
      };
      const names = outside.map((path) => relative(path.split("/"))).join("\n");
      const advice = "Open the folder that holds them too: for a model in an AequilibraE project, the project folder.";
      throw new Error(`The settings read files outside the folder opened:\n${names}\n${advice}`);
    }
    if (needed) {
      const coefficients = [...files.keys()].filter((path) => path.startsWith(`${needed.folder}/`));
      for (const path of [...needed.tables, ...needed.databases, ...coefficients]) {
        if (files.has(path)) await write(python.pyodide, path, files.get(path));
      }
    }
    return { settings, targets };
  });
}

// The files of a dropped folder by the path that the folder dialog would give them
async function droppedFiles(entries) {
  const files = new Map();
  const walk = async (entry) => {
    if (entry.isFile) {
      files.set(`/model${entry.fullPath}`, await new Promise((resolve, reject) => entry.file(resolve, reject)));
    } else if (!SKIPPED.has(entry.name)) {
      const reader = entry.createReader();
      const read = () => new Promise((resolve, reject) => reader.readEntries(resolve, reject));
      for (let batch = await read(); batch.length; batch = await read()) {
        for (const child of batch) await walk(child);
      }
    }
  };
  for (const entry of entries) await walk(entry);
  return files;
}

// The list of steps -----------------------------------------------------------------------------------------------------

const here = () => (model.titles[location.hash.slice(1)] ? location.hash.slice(1) : "overview");
const query = () => search.value.trim().toLowerCase();
const warningsOf = (node) => model.warnings.filter((w) => w.node === node);

// The columns of the persons, households or land use, or the accessibility measures, that a node's page lists
const columnsOf = (node) => {
  const kinds = { settings: ["accessibility measure"], landuse: ["land use"], persons: ["person", "person or household"], households: ["household", "person or household"] }[node];
  return kinds ? model.columns.filter((c) => kinds.includes(c.kind)) : [];
};

const cellMatches = (key, words) => Boolean(words) && key?.toLowerCase().includes(words);
const rowMatches = (row, words) => Boolean(words) && (`${row.name} ${row.note ?? ""}`.toLowerCase().includes(words) || row.values.some((v, i) => v !== null && v !== 0 && cellMatches(row.keys[i], words)));

// How many rows of a node's tables mention what is searched
function matches(node, words) {
  const rows = (model.tables[node] ?? []).flatMap((table) => table.rows).filter((row) => rowMatches(row, words));
  return rows.length + columnsOf(node).filter((c) => c.name.toLowerCase().includes(words)).length;
}

function drawList() {
  const words = query();
  const node = here();
  const link = (id, title) => {
    const found = words ? matches(id, words) : 0;
    if (words && !found && !title.toLowerCase().includes(words)) return "";
    const count = warningsOf(id).length;
    const badge = count ? `<b class="count" title="${count} warning${count > 1 ? "s" : ""}">${count}</b>` : "";
    return `<a href="#${id}"${id === node ? ' aria-current="page"' : ""}><span>${escape(title)}</span>${found ? `<em>${found}</em>` : ""}${badge}</a>`;
  };
  const groups = Object.entries(model.groups).map(([label, nodes]) => {
    const links = nodes.map((id) => link(id, model.titles[id])).join("");
    return links && `<p>${label}</p>${links}`;
  });
  list.innerHTML = `${words ? "" : link("overview", "Overview")}${groups.join("") || '<p class="note">Nothing in the model matches.</p>'}`;
}

// The open step ---------------------------------------------------------------------------------------------------------

// A box that closes for the rest of the visit; the step list and the cells keep the warnings
function warningList(warnings, node) {
  if (!warnings.length || closed.has(node)) return "";
  const items = warnings.map((w) => {
    const text = `<code>${escape(w.file)}</code> <code>${escape(w.key)}</code> = ${escape(w.value)}: ${escape(w.message)}`;
    return `<li>${w.node ? `<a class="alert-link fw-normal text-decoration-underline" href="#${w.node}" data-warning="${model.warnings.indexOf(w)}">${text}</a>` : text}</li>`;
  });
  return `<div class="alert alert-warning alert-dismissible"><strong>${items.length} warning${items.length > 1 ? "s" : ""}</strong>
    <button type="button" class="btn-close" data-close="${node}" aria-label="Close"></button><ul class="mb-0">${items.join("")}</ul></div>`;
}

// The keys of the cells of a node's tables that warnings are of
function warnedCells(node) {
  const cells = (model.tables[node] ?? []).flatMap((table) => table.rows.flatMap((row) => row.keys.map((key, i) => ({ key, value: row.values[i] }))));
  const warned = new Map();
  for (const w of warningsOf(node)) {
    const under = cells.filter(({ key, value }) => value !== null && (key === w.key || key.startsWith(`${w.key}.`)));
    const same = under.filter(({ value }) => value === w.number);
    for (const { key } of same.length ? same : under) warned.set(key, w);
  }
  return warned;
}

const UNITS = { coefficient: "Coefficient", odds: "Odds ×", minutes: "Car minutes", money: "Money" };

// A value of a table's cell, as the chosen unit gives it, and the utility that shades it
function cellValue(table, row, i) {
  const value = row.values[i];
  if (value === null || typeof value !== "number") return { text: value === null ? "–" : String(value) };
  if (table.kind === "size") {
    if (!units.share) return { text: format(value), shade: 0 };
    const total = row.values.reduce((sum, v, j) => sum + (v ?? 0) * table.totals[j], 0);
    const share = total ? (value * table.totals[i]) / total : 0;
    return { text: `${(100 * share).toFixed(share < 0.0995 ? 1 : 0)}%`, shade: 3 * share };
  }
  if (table.kind !== "utility" || row.plain) return { text: format(value) };
  if (units.unit === "odds") return { text: `×${format(Math.exp(value))}`, shade: value };
  if (units.unit === "coefficient" || !table.purposes) return { text: format(value), shade: value };
  const { purposes, departure } = model.simulator;
  const p = purposes.indexOf(table.purposes[i]);
  const per = units.unit === "minutes" ? departure.terms[p].car_time : departure.cost[p][departure.cost[p].length > 1 ? units.band : 0];
  return { text: per ? format(value / per) : "–", shade: value };
}

// The background of a utility: blue raises it and orange lowers it, the darker the stronger, up to 3
function shade(utility) {
  if (!utility) return "";
  const alpha = (0.06 + 0.36 * Math.sqrt(Math.min(1, Math.abs(utility) / 3))).toFixed(2);
  return ` style="background:rgba(${utility > 0 ? "37,125,224" : "229,91,53"},${alpha})"`;
}

function tableHtml(table, warned, words) {
  const head = table.columns.map((c) => `<th>${escape(c.replaceAll("_", " "))}</th>`).join("");
  const shares = table.kind === "size" && units.share;
  const body = table.rows.filter((row) => !(shares && row.separate)).map((row) => {
    const cells = row.values.map((_, i) => {
      const { text, shade: utility } = cellValue(table, row, i);
      const warning = warned.get(row.keys[i]);
      const marks = [warning ? "warned" : "", cellMatches(row.keys[i], words) && row.values[i] ? "match" : ""].join(" ").trim();
      const tip = warning ? ` data-tip="${escape(`${warning.key} = ${warning.value}: ${warning.message}`)}"` : row.keys[i] ? ` title="${escape(row.keys[i])}"` : "";
      return `<td class="${marks}"${tip}${shade(utility)}>${escape(text)}</td>`;
    });
    const note = row.note ? `<small>${escape(row.note)}</small>` : "";
    return `<tr class="${rowMatches(row, words) ? "match" : ""}"><th>${escape(row.name)}${note}</th>${cells.join("")}</tr>`;
  });
  return table.columns.length
    ? `<div class="table-scroll"><table class="coefficients"><thead><tr><th></th>${head}</tr></thead><tbody>${body.join("")}</tbody></table></div>`
    : "";
}

function section(table, warned, words) {
  const html = tableHtml(table, warned, words);
  // A long table starts closed, unless it has what is looked for
  const open = table.rows.some((row) => rowMatches(row, words) || row.keys.some((key) => warned.has(key)));
  return table.collapsed
    ? `<details${open ? " open" : ""}><summary>${escape(table.title)}</summary>${html}</details>`
    : `<h4>${escape(table.title)}</h4>${html}`;
}

function toolbar(tables) {
  const button = (attribute, value, text, on) => `<button type="button" data-${attribute}="${value}" aria-pressed="${on}">${text}</button>`;
  const group = (label, buttons) => `<div class="segments" role="group" aria-label="${label}">${buttons.join("")}</div>`;
  const parts = [];
  // Minutes and money need the purposes of a table: without them its cells keep their coefficients
  const perPurpose = tables.some((t) => t.purposes);
  const unit = perPurpose || units.unit === "odds" ? units.unit : "coefficient";
  if (tables.some((t) => t.kind === "utility")) {
    const shown = Object.entries(UNITS).filter(([name]) => ["coefficient", "odds"].includes(name) || perPurpose);
    parts.push(group("Unit", shown.map(([name, text]) => button("unit", name, text, name === unit))));
    const costs = model.simulator.departure.cost[0];
    if (unit === "money" && costs.length > 1) {
      parts.push(group("Income band", costs.map((_, b) => button("band", b, `band ${b + 1}`, b === units.band))));
    }
  }
  if (tables.some((t) => t.kind === "size")) {
    parts.push(group("Size terms", [button("share", 0, "Weight", !units.share), button("share", 1, "Share of attraction", units.share)]));
  }
  const formed = model.simulator.departure.terms.some((c) => c.log_cost || c.cost_income_elasticity || c.cost_distance_elasticity);
  const notes = {
    minutes: "Minutes of car time of the same purpose: positive is as bad as that much more driving.",
    money: "Money at the cost coefficient of the same purpose: positive is as bad as paying that much more." + (formed ? " It is the linear cost alone, not the other forms of cost." : ""),
    odds: "exp(coefficient): the factor on the odds.",
  };
  const note = unit !== "coefficient" && tables.some((t) => t.kind === "utility") ? `<span class="note">${notes[unit]}</span>` : "";
  return parts.length ? `<div class="toolbar">${parts.join("")}${note}</div>` : "";
}

function columnTable(node, words) {
  const columns = columnsOf(node);
  if (!columns.length) return "";
  const landuse = node === "landuse";
  const rows = columns.map((c) => {
    const uses = c.uses.map(([step, key]) => `<a href="#${step}" data-search="${escape(c.name)}">${escape(model.titles[step])}: <code>${escape(key)}</code></a>`);
    return `<tr class="${words && c.name.toLowerCase().includes(words) ? "match" : ""}"><th>${escape(c.name)}</th>${landuse ? `<td>${format(c.total)}</td>` : ""}<td class="uses">${uses.join("") || "–"}</td></tr>`;
  });
  const title = node === "settings" ? "Accessibility measures, and what uses each" : landuse ? "Columns, and what uses each" : "Columns that the coefficient files read";
  return `<h4>${title}</h4>
    <div class="table-scroll"><table class="coefficients"><thead><tr><th>${node === "settings" ? "measure" : "column"}</th>${landuse ? "<th>total</th>" : ""}<th class="uses">used by</th></tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
}

function drawTables(node) {
  const holder = detail.querySelector("#explore-tables");
  const words = query();
  const tables = model.tables[node] ?? [];
  const warned = warnedCells(node);
  const targets = model.targets[node] ?? [];
  holder.innerHTML =
    (tables.length ? `<h3>Parameters</h3>${toolbar(tables)}${tables.map((t) => section(t, warned, words)).join("")}` : "") +
    columnTable(node, words) +
    (targets.length
      ? `<h3>Calibration targets</h3><p class="note">From calibration_targets.yml: of the whole population, not of one traveller.</p>${targets.map((t) => section({ ...t, collapsed: t.rows.length > 12 || t.columns.length > 12 }, new Map(), words)).join("")}`
      : "");
}

async function drawFigures(node) {
  const holder = detail.querySelector("#explore-figures");
  if (!panels.has(node)) {
    holder.textContent = "Drawing…";
    await paint();
    if (!model || here() !== node) return; // another node was clicked meanwhile
    try {
      panels.set(node, explore.panel(node));
    } catch (failure) {
      holder.replaceChildren(Object.assign(document.createElement("pre"), { textContent: failure.message }));
      return;
    }
  }
  if (here() === node) detail.querySelector("#explore-figures").innerHTML = panels.get(node);
}

function scrollToWarning() {
  if (!focus) return;
  const cell = [...detail.querySelectorAll("td.warned")].find((td) => td.dataset.tip.startsWith(`${focus.key} = `));
  cell?.closest("details")?.setAttribute("open", "");
  cell?.scrollIntoView({ block: "center" });
  focus = undefined;
}

function show() {
  if (!model) return;
  drawList();
  const node = here();
  detail.oninput = detail.onchange = detail.onclick = null;
  if (node === "overview") {
    detail.innerHTML = `<h2>Overview</h2><p class="note">Click a step or an input, here or in the list.</p><div class="explore-map">${map}</div>
      ${model.warnings.length ? warningList(model.warnings, node) : '<div class="alert alert-success">The checks found no warnings.</div>'}`;
    const drawn = detail.querySelector(".explore-map");
    drawn.scrollLeft = (drawn.scrollWidth - drawn.clientWidth) / 2; // on a phone the map is wider than the page
    return;
  }
  detail.innerHTML = `<header class="step-head"><h2>${escape(model.titles[node])}</h2><a href="${model.about[node]}" target="_blank">About this file</a></header>
    ${warningList(warningsOf(node), node)}<div id="explore-sim"></div><div id="explore-tables"></div><div id="explore-figures"></div>`;
  simulate(detail.querySelector("#explore-sim"), node, model, saved);
  drawTables(node);
  drawFigures(node);
  scrollToWarning();
}

// Events ----------------------------------------------------------------------------------------------------------------

folder.addEventListener("click", () => load().catch(() => {})); // start loading while the folder is picked
folder.addEventListener("change", () => {
  const files = new Map([...folder.files].map((file) => [`/model/${file.webkitRelativePath}`, file]));
  folder.value = ""; // so that choosing the same folder again reads it again
  openFolder(files);
});
example.addEventListener("click", () =>
  openModel(async (python) => {
    python.pyodide.unpackArchive(await fetchBytes("mount_isa.zip"), "zip", { extractDir: "/model" });
    return { settings: "/model/demand_model/settings.yml", targets: "/model/development/calibration_targets.yml" };
  }),
);
addEventListener("dragover", (event) => event.preventDefault());
addEventListener("drop", (event) => {
  event.preventDefault();
  const entries = [...event.dataTransfer.items].map((item) => item.webkitGetAsEntry?.()).filter(Boolean);
  if (entries.some((entry) => entry.isDirectory)) droppedFiles(entries).then(openFolder);
});
addEventListener("hashchange", () => {
  if (!model) return;
  const jumping = focus; // to a warned cell, that show scrolls to
  show();
  // On a narrow window the list is above the step
  const narrow = matchMedia("(max-width: 1000px)").matches;
  if (!jumping && (narrow || app.getBoundingClientRect().top < 0)) (narrow ? detail : app).scrollIntoView();
});
search.addEventListener("input", () => {
  if (!model) return;
  drawList();
  if (here() !== "overview") drawTables(here());
});
app.addEventListener("click", (event) => {
  const close = event.target.closest("[data-close]");
  if (close) {
    closed.add(close.dataset.close);
    close.parentElement.remove();
    return;
  }
  const link = event.target.closest("a[data-warning], a[data-search]");
  if (link?.dataset.warning !== undefined) focus = model.warnings[link.dataset.warning];
  if (link?.dataset.search) search.value = link.dataset.search;
  if (link && link.getAttribute("href") === location.hash) show();
  const button = event.target.closest("#explore-tables button");
  if (!button) return;
  const { unit, band, share } = button.dataset;
  if (unit) units.unit = unit;
  if (band !== undefined) units.band = +band;
  if (share !== undefined) units.share = share === "1";
  drawTables(here());
});

startTooltips();
