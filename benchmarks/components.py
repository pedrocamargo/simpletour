"""Benchmarks of each component of simpletour on generated regions of 250,000 to 20 million persons.

    python benchmarks/components.py --grid full     # on an idle machine
    python benchmarks/components.py --grid smoke    # tiny sizes, to test the harness
    python benchmarks/components.py --grid full --resume    # carry on after an interrupted run
    python benchmarks/components.py --grid full --medium-city    # the regions as the design's medium city

Each configuration runs in a fresh process, once other processes use less than 10% of the CPU:

- the chain: loading, initial skims, five feedback iterations and the outputs, the loop of a run module with
  `SyntheticSupply` in place of network assignment; three times at the smaller sizes;
- calibration on the free-flow skims, with up to ten adjustments of the coefficients;
- the chain with fewer threads, two feedback iterations, at one size.

Times and errors of the model come from simpletour's log records. Memory is the process's working set, sampled every
10 ms; 1 GB is 1e9 bytes. The regions are written once and reused. The results go to docs/benchmarks/results.json,
which the documentation's Benchmarks page reads, after every configuration. With `--medium-city`, the regions have the
modes of the design's medium city (bus, light rail and rail, three ways to reach rail stations and an e-bike), and the
results go to docs/benchmarks/results_medium_city.json.
"""

import argparse
import ctypes
import hashlib
import json
import logging
import math
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import yaml

from simpletour import DemandModel

# The generator of the regions and its stand-in supply are the tests', outside the package
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from region import FILES, SyntheticSupply, make_region, set_skims

REPO = Path(__file__).resolve().parents[1]

GRIDS: dict[str, dict[str, Any]] = {
    "full": {
        "regions": [  # persons, zones, stations
            (250_000, 500, 20),
            (500_000, 750, 30),
            (1_000_000, 1_000, 50),
            (2_500_000, 2_000, 100),
            (5_000_000, 3_000, 150),
            (10_000_000, 4_000, 200),
            (20_000_000, 5_000, 250),
        ],
        "repeated": 1_000_000,  # the largest size whose chain runs three times
        "threaded": 2_500_000,  # the size of the thread scaling runs
    },
    "smoke": {
        "regions": [(25_000, 100, 6), (100_000, 250, 12), (250_000, 500, 20)],
        "repeated": 100_000,
        "threaded": 250_000,
    },
}
THREADS = (1, 2, 4, 8, 16, 24)  # of the thread scaling runs, and all of the machine's
ITERATIONS = 5  # feedback iterations of the chain runs
SKIM_CHANGE, DEMAND_CHANGE = 0.01, 0.005  # convergence criteria of the loop, reported: every run does all iterations
CALIBRATION_ITERATIONS = 10  # largest number of adjustments
CALIBRATION_TOLERANCE = 0.01
IDLE_CPU = 10.0  # % of all cores: the machine is busy above this
SAMPLE_SECONDS = 5  # over which the machine's CPU is sampled before a run

# Steps that run once; the others run in every feedback iteration, and these per period too
ONCE = ("load", "initial skims", "outputs")
PER_PERIOD = ("demand", "assignment", "skim averaging")


def cpu_seconds() -> np.ndarray:
    """CPU seconds so far: the machine's busy and total, and this process's"""
    machine, own = psutil.cpu_times(), psutil.Process().cpu_times()
    busy = machine.user + machine.system
    return np.array([busy, busy + machine.idle, own.user + own.system])


def background(since: np.ndarray) -> float:
    """% of all cores used by other processes since `since`"""
    busy, total, own = cpu_seconds() - since
    return max(100 * (busy - own) / max(total, 1e-9), 0.0)


class Recorder(logging.Handler):
    """Collects what simpletour logs during a run, with the peak memory of each part"""

    def __init__(self):
        super().__init__()
        self.process = psutil.Process()
        self.high = self.top = 0
        self.once, self.current = {}, {"seconds": {}, "peak_gb": {}}
        self.iterations, self.shadow_pricing, self.lots, self.calibration = [], [], [], []
        self.mark()
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self) -> None:
        while True:
            self.high = max(self.high, self.process.memory_info().rss)
            time.sleep(0.01)

    def mark(self) -> None:
        """Start the interval that the next iteration closes"""
        self.since, self.start = cpu_seconds(), time.perf_counter()

    def peak(self) -> float:
        """Highest working set since the last call, GB"""
        now = self.process.memory_info().rss
        high, self.high = max(self.high, now), now
        self.top = max(self.top, high)
        return high / 1e9

    def timed(self, name: str, seconds: float) -> None:
        peak = self.peak()
        if name in ONCE:
            self.once[name] = {"seconds": seconds, "peak_gb": peak}
            self.mark()
            return
        name = next((part for part in PER_PERIOD if name.startswith(part)), name)
        self.current["seconds"][name] = self.current["seconds"].get(name, 0.0) + seconds
        self.current["peak_gb"][name] = max(self.current["peak_gb"].get(name, 0.0), peak)

    def time(self, name: str, function: Callable, *args: object, **kwargs: object) -> Any:
        """Call a part of the loop that simpletour doesn't time itself"""
        start = time.perf_counter()
        result = function(*args, **kwargs)
        self.timed(name, time.perf_counter() - start)
        return result

    def iteration(self, car_trips: float, skim_change: float, demand_change: float) -> None:
        """Close a feedback iteration"""
        convergence = {
            "car_trips": car_trips,
            "skim_change": skim_change,
            "demand_change": None if math.isnan(demand_change) else demand_change,
            "background_cpu": background(self.since),
        }
        self.iterations.append(self.current | convergence)
        self.current = {"seconds": {}, "peak_gb": {}}
        self.mark()

    def emit(self, record: logging.LogRecord) -> None:
        message, args = str(record.msg), record.args
        values: Any = args
        iteration = len(self.iterations) + 1
        if record.levelno >= logging.WARNING:
            print(record.getMessage(), flush=True)
        elif message == "%s: %.2f s":
            self.timed(*values)
        elif "shadow pricing iteration %d" in message:
            choice, step, error, seconds = values
            entry_ = {"iteration": iteration, "choice": choice, "step": step, "error": error, "seconds": seconds}
            self.shadow_pricing.append(entry_)
        elif message.startswith("lot pricing"):
            full, lots, excess = values
            self.lots.append({"iteration": iteration, "full": int(full), "lots": lots, "excess_percent": excess})
        elif message.startswith("calibration iteration"):
            number, error, median = values
            self.calibration.append(
                {
                    "iteration": number,
                    "seconds": time.perf_counter() - self.start,
                    "error": error,
                    "median_error": median,
                    "peak_gb": self.peak(),
                    "background_cpu": background(self.since),
                }
            )
            self.mark()


def chain(model: DemandModel, supply: SyntheticSupply, iterations: int, recorder: Recorder, scratch: Path) -> None:
    """The demand and supply loop with successive averages, and the outputs"""
    periods = model.settings.periods
    previous, previous_total = [None] * len(periods), math.nan  # float32 car demand of the iteration before
    recorder.time("initial skims", set_skims, model, supply)
    for k in range(1, iterations + 1):
        model.run()
        skim_change = total = moved = 0.0
        for p, period in enumerate(periods):
            car = recorder.time("demand", model.trip_matrices, period.name)["car"]
            times, distance, toll = recorder.time("assignment", supply.assign_road, p, car)
            road = {"time": times, "distance": distance, "toll": toll, "weight": 1 / k, "demand": car}
            change = recorder.time("skim averaging", model.skims.set_road, period.name, **road)
            skim_change = max(skim_change, change)
            total += float(car.sum())
            demand = car.astype(np.float32)
            if previous[p] is not None:
                moved += float(np.abs(demand - previous[p]).sum(dtype=np.float64))
            previous[p] = demand
        demand_change = moved / max(previous_total, 1.0) if k > 1 else math.nan
        recorder.iteration(total, skim_change, demand_change)
        previous_total = total

    def outputs() -> None:
        model.write_outputs(scratch)
        model.save_state(scratch)

    recorder.time("outputs", outputs)


def measure(kind: str, folder: Path, threads: int, iterations: int, scratch: Path) -> dict:
    """One configuration, in this process"""
    recorder = Recorder()
    logger = logging.getLogger("simpletour")
    logger.addHandler(recorder)
    logger.setLevel(logging.DEBUG)

    # the region's settings with a thread count: their 0, all cores, would override OMP_NUM_THREADS
    settings = yaml.safe_load((folder / "settings.yml").read_text(encoding="utf-8")) | {"threads": threads}
    path = folder / f"settings_{threads}_threads.yml"
    path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")

    since = cpu_seconds()
    model = recorder.time("load", DemandModel, path)
    supply = SyntheticSupply(folder)
    if kind == "calibration":
        recorder.time("initial skims", set_skims, model, supply)
        model.calibrate(folder / "calibration_targets.yml", CALIBRATION_ITERATIONS, CALIBRATION_TOLERANCE)
    else:
        chain(model, supply, iterations, recorder, scratch)

    recorder.peak()
    peak = getattr(psutil.Process().memory_info(), "peak_wset", recorder.top)  # before the tables below
    return {
        "background_cpu": background(since),
        "peak_gb": peak / 1e9,
        "tours": len(model.tours),
        "trips": len(model.trips),
        "once": recorder.once,
        "iterations": recorder.iterations,
        "shadow_pricing": recorder.shadow_pricing,
        "lots": recorder.lots,
        "calibration": recorder.calibration,
    }


def wait_for_idle(max_wait: float) -> tuple[float, int]:
    """Sample the CPU until it is idle or `max_wait` seconds have passed: the last sample and the seconds waited"""
    start, report = time.monotonic(), 0.0
    while True:
        cpu = psutil.cpu_percent(interval=SAMPLE_SECONDS)
        waited = time.monotonic() - start
        if cpu <= IDLE_CPU or waited >= max_wait:
            return cpu, round(waited)
        if waited >= report:
            print(f"the machine is busy ({cpu:.0f}% CPU): waiting", flush=True)
            report = waited + 60


def run(kind: str, folder: Path, threads: int, iterations: int, max_wait: float) -> dict:
    """One configuration, in a fresh process once the machine is idle"""
    cpu, waited = wait_for_idle(max_wait)
    with tempfile.TemporaryDirectory(dir=folder.parent) as scratch:
        child = [sys.executable, __file__, "--child", kind, str(folder), str(threads), str(iterations), scratch]
        subprocess.run(child, env=os.environ | {"OMP_NUM_THREADS": str(threads)}, check=True)
        text = Path(scratch, "result.json").read_text(encoding="utf-8")
    result = json.loads(text, parse_float=lambda value: float(f"{float(value):.5g}"))
    return {"cpu_before": cpu, "waited_s": waited} | result


def region(root: Path, persons: int, zones: int, stations: int, medium_city: bool) -> Path:
    """Folder of a generated region, written on first use; a changed generator or file writes a new one"""
    sources = [FILES.with_name("region.py"), *sorted(FILES.rglob("*.yml"))]
    version = hashlib.sha256(b"".join(source.read_bytes() for source in sources)).hexdigest()[:8]
    folder = root / f"{'medium_city_' if medium_city else ''}{persons}p_{zones}z_{stations}s_{version}"
    if not (folder / "settings.yml").exists():
        print(f"writing the region of {persons:,} persons and {zones:,} zones", flush=True)
        make_region(folder, zones, persons, stations, medium_city=medium_city)
    return folder


def cpu_name() -> str:
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor()


def hybrid_cores() -> dict[str, int]:
    """Performance and efficiency cores of a hybrid processor, as Windows classes them; empty elsewhere"""
    if sys.platform != "win32":
        return {}
    kernel32 = ctypes.windll.kernel32
    length = ctypes.c_ulong()
    kernel32.GetSystemCpuSetInformation(None, 0, ctypes.byref(length), None, 0)
    data = ctypes.create_string_buffer(length.value)
    kernel32.GetSystemCpuSetInformation(data, length, ctypes.byref(length), None, 0)
    classes, offset = {}, 0
    while offset < length.value:  # SYSTEM_CPU_SET_INFORMATION records: group, core index and efficiency class
        classes[data.raw[offset + 12], data.raw[offset + 15]] = data.raw[offset + 18]
        offset += int.from_bytes(data.raw[offset : offset + 4], "little")
    if len(set(classes.values())) < 2:
        return {}
    performance = list(classes.values()).count(max(classes.values()))
    return {"performance_cores": performance, "efficiency_cores": len(classes) - performance}


def environment() -> dict:
    """The machine and the software"""

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()

    changed = git("status", "--porcelain", "src", "benchmarks", "tests/region.py", "tests/region_files", "meson.build")
    return {
        "cpu": cpu_name(),
        "cores": psutil.cpu_count(logical=False),
        "threads": psutil.cpu_count(),
        **hybrid_cores(),
        "ram_gb": round(psutil.virtual_memory().total / 1e9),
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "simpletour": metadata.version("simpletour"),
        "commit": git("rev-parse", "--short", "HEAD") + (" with uncommitted changes" if changed else ""),
    }


def tolerances() -> dict[str, float]:
    """The convergence criteria of the loop, of shadow pricing and of calibration"""
    work = yaml.safe_load((FILES / "coefficients" / "work_location.yml").read_text(encoding="utf-8"))
    return {
        "skim_change": SKIM_CHANGE,
        "demand_change": DEMAND_CHANGE,
        "shadow_pricing": work["shadow_pricing"]["tolerance"],
        "calibration": CALIBRATION_TOLERANCE,
    }


def save(path: Path, header: dict, runs: list[dict]) -> None:
    # One line per run, so that the file stays readable
    lines = ",\n".join("  " + json.dumps(result) for result in runs)
    text = json.dumps(header, indent=1)[:-2] + f',\n "runs": [\n{lines}\n ]\n}}\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")  # so that an interruption never leaves half a file
    temporary.write_text(text, encoding="utf-8", newline="\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--grid", choices=GRIDS)
    what.add_argument("--child", nargs=5, help=argparse.SUPPRESS)
    parser.add_argument(
        "--regions",
        type=Path,
        default=Path(tempfile.gettempdir()) / "simpletour_benchmarks",
        help="folder of the generated regions, kept between runs; default: %(default)s",
    )
    parser.add_argument("--medium-city", action="store_true", help="the regions as the design's medium city")
    parser.add_argument("--output", type=Path, help="default: docs/benchmarks/results[_medium_city].json")
    parser.add_argument(
        "--resume", action="store_true", help="keep the runs of this grid and commit in the output, and do the rest"
    )
    parser.add_argument(
        "--max-wait", type=float, help="seconds to wait for an idle machine; default: no limit (smoke: 0)"
    )
    args = parser.parse_args()

    if args.child:
        kind, folder, threads, iterations, scratch = args.child
        result = measure(kind, Path(folder), int(threads), int(iterations), Path(scratch))
        Path(scratch, "result.json").write_text(json.dumps(result), encoding="utf-8")
        return

    start = time.monotonic()
    if args.output is None:
        args.output = REPO / "docs" / "benchmarks" / f"results{'_medium_city' if args.medium_city else ''}.json"
    grid = GRIDS[args.grid]
    max_wait = args.max_wait if args.max_wait is not None else 0 if args.grid == "smoke" else math.inf
    sizes = {persons: (zones, stations) for persons, zones, stations in grid["regions"]}
    folders = {persons: region(args.regions, persons, *size, args.medium_city) for persons, size in sizes.items()}
    cores = psutil.cpu_count() or 1

    configurations = [
        ("chain", persons, cores, ITERATIONS)
        for persons in sizes
        for _ in range(3 if persons <= grid["repeated"] else 1)
    ]
    configurations += [("calibration", persons, cores, 1) for persons in sizes]
    counts = sorted({cores, *(n for n in THREADS if n < cores)})
    configurations += [("threads", grid["threaded"], n, 2) for n in counts]

    header = {
        "grid": args.grid,
        "date": datetime.now().isoformat(sep=" ", timespec="minutes"),
        "idle_cpu_percent": IDLE_CPU,
        "tolerances": tolerances(),
        "environment": environment(),
        "configurations": len(configurations),
        "minutes": 0.0,
    }
    runs = []
    if args.resume and args.output.exists():
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        if (previous["grid"], previous["environment"]["commit"]) == (args.grid, header["environment"]["commit"]):
            runs = previous["runs"]
            header["date"], header["minutes"] = previous["date"], previous["minutes"]
            start -= 60 * previous["minutes"]
        else:
            print(f"{args.output} holds another grid or commit: doing every configuration")
    done = Counter((result["kind"], result["persons"], result["threads"]) for result in runs)
    for number, (kind, persons, threads, iterations) in enumerate(configurations, start=1):
        if done[kind, persons, threads]:
            done[kind, persons, threads] -= 1
            continue
        zones, stations = sizes[persons]
        label = f"[{number}/{len(configurations)}] {kind}, {persons:,} persons, {threads} threads"
        print(label, flush=True)
        begun = time.monotonic()
        result = run(kind, folders[persons], threads, iterations, max_wait)
        setup = {"kind": kind, "persons": persons, "zones": zones, "stations": stations, "threads": threads}
        runs.append(setup | result)
        header["minutes"] = round((time.monotonic() - start) / 60, 1)
        save(args.output, header, runs)
        print(
            f"    {time.monotonic() - begun:.0f} s, peak {result['peak_gb']:.1f} GB, "
            f"{result['background_cpu']:.0f}% of the CPU used by other processes",
            flush=True,
        )
    print(f"{args.output} holds {len(runs)} runs, after {header['minutes']} minutes")


if __name__ == "__main__":
    main()
