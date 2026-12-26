// The Explore page: loads Pyodide on the first click, writes the model's files into its file system and shows what
// explore.py returns. The files never leave the browser.

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";

const element = (id) => document.getElementById(id);
const folder = element("explore-folder");
const example = element("explore-example");
const status = element("explore-status");
const error = element("explore-error");
const warnings = element("explore-warnings");
const map = element("explore-map");
const panel = element("explore-panel");

const panels = new Map(); // the HTML of each panel opened of the model
let runtime; // the promise of Pyodide and the explore module
let explore; // the module, once a model is open
let nodes = [];
let diagrams = 0;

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

// Pyodide leaves Python's sqlite3 out until asked for, which the land use of a database needs
async function loadSqlite(python, needed) {
  if (!needed?.databases.length) return;
  status.textContent = "Downloading sqlite3, for the land use in a database…";
  await python.pyodide.loadPackage("sqlite3");
}

// Opens the model that `provide` writes into the file system, returning the path of its settings
async function openModel(provide) {
  explore = undefined;
  panels.clear();
  error.hidden = true;
  warnings.innerHTML = map.innerHTML = panel.innerHTML = "";
  history.replaceState(null, "", location.pathname);
  try {
    const python = await load();
    status.textContent = "Reading the model…";
    python.pyodide.runPython("import shutil; shutil.rmtree('/model', ignore_errors=True)");
    const settings = await provide(python);
    const needed = JSON.parse(python.explore.model_files(settings));
    await loadPyarrow(python, needed?.tables ?? []);
    await loadSqlite(python, needed);
    status.textContent = "Checking the model…";
    await paint();
    const result = JSON.parse(python.explore.open_model(settings));
    if (result.error) {
      fail("A file of the model needs fixing.", result.error);
      return;
    }
    warnings.innerHTML = result.warnings;
    map.innerHTML = (await mermaid.render("explore-diagram", result.diagram)).svg;
    map.scrollLeft = (map.scrollWidth - map.clientWidth) / 2; // on a phone the map is wider than the page
    explore = python.explore;
    nodes = result.nodes;
    status.textContent = "Click a step or an input of the map to see it below.";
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
  const preferred = (path) => path.endsWith("/demand_model/settings.yml");
  const [settings] = [...files.keys()]
    .filter((path) => path.endsWith("/settings.yml"))
    .sort((a, b) => preferred(b) - preferred(a) || depth(a) - depth(b));
  openModel(async (python) => {
    if (!settings) throw new Error("The folder has no settings.yml.");
    await write(python.pyodide, settings, files.get(settings));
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
    return settings;
  });
}

async function drawTree(purpose) {
  const svg = (await mermaid.render(`explore-tree-${++diagrams}`, explore.tree(purpose))).svg;
  panel.querySelector(".explore-tree").innerHTML = svg;
}

async function show() {
  const node = location.hash.slice(1);
  if (!explore || !nodes.includes(node)) return;
  const key = node === "logsums" ? "departure_mode" : node;
  try {
    if (!panels.has(key)) {
      panel.textContent = "Drawing…";
      panel.scrollIntoView();
      await paint();
      if (location.hash.slice(1) !== node) return; // another node was clicked meanwhile
      panels.set(key, explore.panel(key));
    }
    panel.innerHTML = panels.get(key);
    panel.scrollIntoView();
    const purpose = panel.querySelector("select");
    if (purpose) await drawTree(purpose.value);
  } catch (failure) {
    panel.replaceChildren(Object.assign(document.createElement("pre"), { textContent: failure.message }));
  }
}

folder.addEventListener("click", () => load().catch(() => {})); // start loading while the folder is picked
folder.addEventListener("change", () => {
  const files = new Map([...folder.files].map((file) => [`/model/${file.webkitRelativePath}`, file]));
  folder.value = ""; // so that choosing the same folder again reads it again
  openFolder(files);
});
example.addEventListener("click", () =>
  openModel(async (python) => {
    python.pyodide.unpackArchive(await fetchBytes("mount_isa.zip"), "zip", { extractDir: "/model" });
    return "/model/demand_model/settings.yml";
  }),
);
panel.addEventListener("change", (event) => drawTree(event.target.value));
window.addEventListener("hashchange", show);
// A click on the node already open changes no hash, so it only scrolls to the panel
document.addEventListener("click", (event) => {
  if (event.target.closest("#explore-map a, #explore-warnings a")) panel.scrollIntoView({ behavior: "smooth" });
});
