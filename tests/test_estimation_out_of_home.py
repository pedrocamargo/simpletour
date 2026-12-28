import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from region import SyntheticSupply, set_skims, write_survey

from simpletour import DemandModel, estimation
from simpletour import _terms as terms
from simpletour._steps.common import zone_constants

# The generating values
NUMBER = {"constant": [-1.6, -3.4], "stay_hours": [0.12, 0.2], "car_driver": [0.7, 0.9]}
SIZE = {"emp_retail": 1.0}
SLOPE, SAME_ZONE = -0.35, 1.2
MODE = {"time": -0.08, "cost": -0.4, "car_driver": 0.8}
ALLOWED = {"car_driver": ["car_driver", "walk"], "other": ["walk", "bike", "car_passenger"]}
FILE = {
    "anchors": ["work", "education"],
    "max_per_tour": 2,
    "number": {"all": {"constant": [-2.0, -4.0]}},
    "purpose": {"all": {"shopping": 1.0}},
    "destination": {"all": {"size": SIZE}},
    "mode": {"allowed": ALLOWED},
}


@pytest.fixture(scope="module")
def model(region, tmp_path_factory):
    folder = shutil.copytree(region.parent, tmp_path_factory.mktemp("out") / "region")
    (folder / "coefficients" / "out_of_home.yml").write_text(yaml.safe_dump(FILE, sort_keys=False))
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    model.run()
    return model


@pytest.fixture(scope="module")
def tables(model, tmp_path_factory):
    households, persons, tours = write_survey(model, tmp_path_factory.mktemp("survey"), n_households=10_000)
    return pd.read_parquet(households), pd.read_parquet(persons), pd.read_parquet(tours)


def trip(person, zone, purpose, mode, hour):
    return {
        "person_id": person,
        "destination_id": zone,
        "dest_purpose": purpose,
        "mode": mode,
        "hour": hour,
    }


def test_identification(model, tables):
    households, persons, _ = tables
    zones = model.zone_ids
    first, second, third = persons.person_id.iloc[:3].tolist()
    anchor, other, far = zones[[3, 7, 11]].tolist()
    tour = {"purpose": "work", "mode": "car_driver", "destination_id": anchor, "out_hour": 8, "ret_hour": 17}
    shop = tour | {"purpose": "shopping", "destination_id": other}
    tours = pd.DataFrame([tour | {"person_id": p} for p in (first, second, third)] + [shop | {"person_id": third}])
    trips = [
        # A stop on the way, then lunch and shopping in one out-of-home tour, a business trip and one in the same zone
        trip(first, other, "shopping", "car_driver", 7),
        trip(first, anchor, "work", "car_driver", 8),
        trip(first, other, "social", "walk", 11),
        trip(first, far, "shopping", "walk", 12),
        trip(first, anchor, "work", "walk", 13),
        trip(first, far, "work", "car_driver", 14),
        trip(first, anchor, "work", "car_driver", 15),
        trip(first, anchor, "shopping", "walk", 16),
        trip(first, anchor, "work", "walk", 16),
        trip(first, other, "shopping", "car_driver", 17),
        trip(first, None, "home", "car_driver", 18),
        # Home from a place other than the anchor, and a trip that only returns: none
        trip(second, anchor, "work", "car_driver", 8),
        trip(second, anchor, "work", "walk", 10),
        trip(second, other, "shopping", "walk", 12),
        trip(second, None, "home", "walk", 17),
        # From a tour of a purpose that is no anchor: none
        trip(third, other, "shopping", "car_driver", 9),
        trip(third, far, "social", "walk", 10),
        trip(third, other, "shopping", "walk", 11),
        trip(third, None, "home", "car_driver", 12),
    ]
    survey = estimation.Survey(model, households, persons, tours, pd.DataFrame(trips))
    found = survey.out_of_home_tours
    assert found.person_id.tolist() == [first] * 3
    assert found.anchor_purpose.tolist() == ["work"] * 3
    assert found.anchor_zone_id.tolist() == [anchor] * 3
    assert found.purpose.tolist() == ["shopping", "work", "shopping"]  # of the settings' first purpose
    assert found.destination_id.tolist() == [far, far, anchor]
    assert found["mode"].tolist() == ["walk", "car_driver", "walk"]
    assert found.out_hour.tolist() == [11, 14, 16]
    assert found.ret_hour.tolist() == [13, 15, 16]
    assert found.duration.tolist() == [2, 1, 0]

    targets = estimation.out_of_home_targets(survey)
    assert targets["out_of_home_rates"] == {"work": pytest.approx(2 / 3, abs=1e-5)}  # at most 2 of the 3
    assert targets["out_of_home_purposes"] == {"work": {"work": 0.333333, "shopping": 0.666667}}
    assert targets["out_of_home_mode_shares"] == {"all": {"car_driver": 0.333333, "walk": 0.666667}}
    assert targets["out_of_home_hours"] == {"work": {11: 0.333333, 14: 0.333333, 16: 0.333333}}
    assert targets["out_of_home_distances"]["all"] > 0

    with pytest.raises(ValueError, match="`trips`"):
        _ = estimation.Survey(model, households, persons, tours).out_of_home_tours


def draw_mode(ctx, driven, drives, origin, destination, period, purpose, hours, rng):
    """A mode of an out-of-home tour with the generating values, its level of service computed here"""
    settings, skims, table = ctx.settings, ctx.skims, ctx.settings._mode_table
    mode_terms = ctx.coefficients.departure_mode.mode_terms[settings.purposes.index(purpose)]
    road = skims._road[period]  # time, distance and toll
    time, km, toll = (road[f, origin, destination] + road[f, destination, origin] for f in range(3))
    car = 0.15 * km + toll  # the region's operating cost per km
    assert settings._los_params[0] == 0.15
    parking = ctx.landuse.column(settings.parking_cost_column)[destination]
    names, values = [], []
    for name in ALLOWED["car_driver" if driven else "other"]:
        m = table.names.index(name)
        cost = 0.0
        if name == "car_driver":
            if not drives:
                continue
            minutes, cost = time, car + mode_terms[terms.MODE_TERMS.index("parking_share")] * parking
        elif name == "car_passenger":
            minutes, cost = time, car * mode_terms[terms.MODE_TERMS.index("passenger_cost_share")]
        else:
            there = skims._active[("walk", "bike").index(name)]
            legs = there[origin, destination], there[destination, origin]
            if max(legs) > table.max_km[m]:
                continue
            minutes = sum(legs) / table.speed_kmh[m] * 60
        names.append(name)
        values.append(MODE.get(name, 0.0) + MODE["time"] * minutes + MODE["cost"] * cost)
    return names[np.argmax(values + rng.gumbel(size=len(values)))] if names else None


def simulate(model, tables, rng):
    """A survey of the run whose trips hold out-of-home tours drawn with the generating values"""
    survey = estimation.Survey(model, *tables)
    ctx = survey._context()
    settings, zones = ctx.settings, model.zone_ids
    population = ctx.population
    person_row = {person: i for i, person in enumerate(population.person_id.tolist())}
    clock = estimation._out_of_home._anchor_tours(survey, ctx)
    table = survey.tours.assign(arrive=clock["arrive"], leave=clock["leave"])
    road = ctx.skims._road[settings._reference_index, 1].astype(float)
    constants = zone_constants(ctx.landuse, ctx.coefficients.tour_destination.get("shopping"))
    size = ctx.landuse.size(SIZE) * np.exp(constants)

    def clock_hour(h):
        return (settings.day_start + h) % 24

    trips = []
    for person, own in table.groupby("person_id", sort=False):
        i = person_row[person]
        drives = ctx.segment[population.household_index[i]] > 0 and population.age[i] >= settings.driving_age
        for tour in (SimpleNamespace(**row) for row in own.sort_values("arrive").to_dict("records")):
            if tour.purpose not in ("work", "education"):
                continue
            anchor = int(tour.destination_id)
            a = list(zones).index(anchor)
            trips.append(trip(person, anchor, tour.purpose, tour.mode, tour.out_hour))
            stay = tour.leave - tour.arrive
            if stay >= 1:
                car = tour.mode == "car_driver"
                v = [0.0] + [
                    NUMBER["constant"][k] + NUMBER["stay_hours"][k] * stay + NUMBER["car_driver"][k] * car
                    for k in range(2)
                ]
                hour = tour.arrive + 1
                for _ in range(int(np.argmax(v + rng.gumbel(size=3)))):
                    if hour > tour.leave:
                        break
                    with np.errstate(divide="ignore"):
                        v = np.log(size) + SLOPE * road[a] + SAME_ZONE * (np.arange(len(zones)) == a)
                    d = int(np.argmax(v + rng.gumbel(size=len(zones))))
                    back = min(hour + int(rng.integers(0, 2)), tour.leave)
                    purpose = "shopping" if rng.random() < 0.7 else "social"
                    period = settings._hour_period[hour]
                    mode = draw_mode(ctx, car, drives, a, d, period, purpose, back - hour, rng)
                    trips.append(trip(person, int(zones[d]), purpose, mode, clock_hour(hour)))
                    trips.append(trip(person, anchor, tour.purpose, mode, clock_hour(back)))
                    hour = back + 1
            trips.append(trip(person, None, "home", tour.mode, tour.ret_hour))
    return pd.DataFrame(trips)


def assert_recovers(data, spec, truth):
    result = estimation.estimate(data, spec)
    assert result.converged
    estimates = result.estimates.loc[list(truth)]
    error = np.abs(estimates["value"] - list(truth.values()))
    assert (error <= 3 * estimates["robust_std_err"]).all(), estimates
    return result


@pytest.mark.parametrize(
    "partial",
    [{"destination": {"work": {"size": SIZE}}}, {"number": {"all": {"constant": [-2.0, -4.0]}}}],
)
def test_writing_from_a_partial_file(region, tables, tmp_path, caplog, partial):
    folder = shutil.copytree(region.parent, tmp_path / "region", ignore=shutil.ignore_patterns("output"))
    path = folder / "coefficients" / "out_of_home.yml"
    path.unlink()
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    path.write_text(yaml.safe_dump(partial))

    # Out-of-home tours of work tours only: shopping, and a business trip where the file has its size
    households, persons, _ = tables
    anchor, other = model.zone_ids[[3, 7]].tolist()
    purposes = ["shopping", "work"] if "destination" in partial else ["shopping"]
    tour = {"purpose": "work", "mode": "car_driver", "destination_id": anchor, "out_hour": 8, "ret_hour": 17}
    study = tour | {"purpose": "education"}
    people = persons.person_id.iloc[: len(purposes) + 1].tolist()
    tours = pd.DataFrame([tour | {"person_id": p} for p in people[:-1]] + [study | {"person_id": people[-1]}])
    trips = []
    for person, purpose in zip(people, purposes, strict=False):
        trips += [
            trip(person, anchor, "work", "car_driver", 8),
            trip(person, other, purpose, "walk", 12),
            trip(person, anchor, "work", "walk", 13),
        ]
    survey = estimation.Survey(model, households, persons, tours, pd.DataFrame(trips))

    if "destination" in partial:
        table = estimation.out_of_home_destination(survey).table
        assert table[f"open.{list(model.zone_ids).index(anchor)}"].tolist() == [1, 0]
    estimation.out_of_home_purposes(survey).write(tmp_path / "estimated")
    assert "left out bike, car_driver, car_passenger" in caplog.text  # modes that no surveyed tour takes
    written = yaml.safe_load((tmp_path / "estimated" / "out_of_home.yml").read_text())
    assert written["max_per_tour"] == 2 and written["anchors"] == ["work", "education"]
    assert written["mode"]["allowed"] == {"car_driver": ["walk"], "other": ["walk"]}
    assert set(written["purpose"]["work"]) == set(purposes)
    assert written["purpose"]["education"] == {"shopping": 1.0}  # not work's business trips
    assert all(len(written["number"][p]["constant"]) == 2 for p in written["number"])
    assert model.settings.coefficients_folder == tmp_path / "estimated"


def test_estimation_and_writing(model, tables, tmp_path):
    pytest.importorskip("biogeme")
    rng = np.random.default_rng(3)
    trips = simulate(model, tables, rng)
    survey = estimation.Survey(model, *tables, trips)
    assert len(survey.out_of_home_tours) > 300

    number = estimation.out_of_home_number(survey)
    assert estimation.check_likelihood(number) < 1e-4
    spec = estimation.Spec(number)
    spec.free("number.all.constant", "number.all.stay_hours", "number.all.by_mode.car_driver", start=0.0)
    truth = {f"number.all.{key}[{k}]": NUMBER[key][k] for key in ("constant", "stay_hours") for k in range(2)}
    truth |= {f"number.all.by_mode.car_driver[{k}]": NUMBER["car_driver"][k] for k in range(2)}
    result = assert_recovers(number, spec, truth)
    folder = tmp_path / "estimated"
    result.write(folder)

    purposes = estimation.out_of_home_purposes(survey)
    assert purposes.values["purpose.work.shopping"] == pytest.approx(0.7, abs=0.08)
    purposes.write(folder)

    destination = estimation.out_of_home_destination(survey, alternatives=20)
    assert estimation.check_likelihood(destination) < 1e-4
    spec = estimation.Spec(destination)
    spec.free("destination.all.distance", "destination.all.same_zone", start=0.0)
    truth = {"destination.all.distance": SLOPE, "destination.all.same_zone": SAME_ZONE}
    assert_recovers(destination, spec, truth).write(folder)

    departure = estimation.out_of_home_departure(survey)
    assert estimation.check_likelihood(departure) < 1e-4
    spec = estimation.Spec(departure)
    spec.free(*(f"duration.all[{d}]" for d in (1, 2)))
    estimation.estimate(departure, spec).write(folder)

    mode = estimation.out_of_home_mode(survey)
    assert estimation.check_likelihood(mode) < 1e-4
    spec = estimation.Spec(mode)
    spec.free("mode.time", "mode.cost", "mode.constant.car_driver.all")
    truth = {"mode.time": MODE["time"], "mode.cost": MODE["cost"], "mode.constant.car_driver.all": MODE["car_driver"]}
    assert_recovers(mode, spec, truth).write(folder)

    written = yaml.safe_load((folder / "out_of_home.yml").read_text())
    assert written["anchors"] == ["work", "education"] and written["max_per_tour"] == 2
    assert list(written["number"]) == ["all"]
    assert len(written["number"]["all"]["constant"]) == 2
    assert list(written["number"]["all"]["by_mode"]) == ["car_driver"]
    assert set(written["purpose"]["work"]) == {"shopping", "social"}
    assert written["destination"]["all"]["size"] == SIZE
    assert written["destination"]["all"]["distance"] < 0 < written["destination"]["all"]["same_zone"]
    assert len(written["duration"]["work"]) == 4
    assert written["mode"]["allowed"] == ALLOWED and written["mode"]["time"] < 0
    assert written["mode"]["constant"]["car_driver"]["all"] > 0
    assert model.settings.coefficients_folder == folder
