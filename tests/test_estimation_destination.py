import shutil
from functools import partial

import numpy as np
import pytest
import yaml
from region import SyntheticSupply, estimate_both_ways, make_region, set_skims, write_survey

from simpletour import DemandModel, _forms, estimation
from simpletour._steps import destination, logsums
from simpletour._steps.common import road_matrix

pytest.importorskip("biogeme")


def edit(path, change):
    data = yaml.safe_load(path.read_text())
    change(data)
    path.write_text(yaml.safe_dump(data, sort_keys=False))


@pytest.fixture
def survey(region, tmp_path) -> estimation.Survey:
    """Every household of a run of the region, with a fare class, VoT bands, a zone column and a zone constant"""
    folder = shutil.copytree(region.parent, tmp_path / "region")
    free = {"base": 0.0, "per_extra_boarding": 0.0, "per_km": 0.0}
    edit(folder / region.name, lambda s: s["skims"]["fare"].update(person_type={"retired": free}))
    edit(folder / region.name, lambda s: s["population"].update(income_bands=[40_000, 90_000]))
    files = folder / "coefficients"
    edit(files / "departure_mode.yml", lambda c: c["utility"]["all"].update(cost=[-0.35, -0.25, -0.15]))
    edit(files / "tour_destination.yml", lambda c: c["all"].update(zone_columns={"parking_cost": -0.05}))
    edit(files / "tour_destination.yml", lambda c: c["shopping"].update(zone_constants={1: 0.5}))
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    model.run()
    model._context.stations.shadow_price[:] = 0  # the run chose its destinations at these lot prices
    return estimation.Survey(model, *write_survey(model, tmp_path, n_households=10_000))


def perturb(section, place):
    """Move the shared coefficients of a section, and return their generating values by place"""
    truth = {
        f"{place}.logsum": section["logsum"],
        f"{place}.distance.linear": section["distance"]["linear"],
        f"{place}.distance.log": section["distance"]["log"],
        f"{place}.intrazonal": section["intrazonal"],
    }
    section["logsum"] *= 0.5
    old = section["distance"]
    section["distance"] = old | {"linear": old["linear"] * 1.5, "log": old["log"] * 0.5}
    section["intrazonal"] = 0.0
    return truth


def assert_recovers(data, spec, truth, estimate=estimation.estimate):
    result = estimate(data, spec)
    assert result.converged
    estimates = result.estimates.loc[list(truth)]
    error = np.abs(estimates["value"] - list(truth.values()))
    assert (error <= 3 * estimates["robust_std_err"]).all(), estimates
    return result


def simulate(survey, purpose):
    """Replace the observed destinations of the purpose with draws from the utility of the model's coefficients, with
    its segments"""
    ctx = survey._context()
    entry = ctx.coefficients.tour_destination[purpose]
    index = ctx.settings.purposes.index(purpose)
    rows = np.flatnonzero(survey._tours.purpose == index)
    person = survey._tours.person_index[rows]
    household = ctx.population.household_index[person]
    origin = ctx.population.home_zone[household]
    road = {field: road_matrix(ctx, field)[origin] for field in ("distance", "time")}
    impedance = {field: _forms.evaluate(entry[field], values) for field, values in road.items()}
    by = entry["segments"]["by"]
    for code, own in entry["segments"]["values"].items():
        if by == "income_band":
            mine = ctx.population.income_band[household] + 1 == code
        elif by == "person_type":
            mine = ctx.population.person_type[person] == ctx.settings.person_types.index(code)
        elif by == "car_sufficiency":
            mine = ctx.segment[household] == code
        else:
            mine = ctx.population.column(by, person) == code
        for field, term in own.items():
            impedance[field][mine] = _forms.evaluate(term, road[field][mine])
    position = logsums.need(ctx, index)
    v = destination.zone_utility(ctx, entry) + impedance["distance"] + impedance["time"]
    v += entry["logsum"] * ctx.logsums[origin, position, ctx.person_segment(ctx.segment, person)]
    v += entry["intrazonal"] * (np.arange(v.shape[1]) == origin[:, None])
    survey._tours.destination[rows] = np.argmax(v + np.random.default_rng(100).gumbel(size=v.shape), axis=1)


def set_shopping(survey, entry="shopping", **terms):
    folder = survey.model.settings.coefficients_folder
    edit(folder / "tour_destination.yml", lambda c: c[entry].update(terms))
    survey.model.load_coefficients(folder)
    simulate(survey, "shopping")
    return estimation.tour_destination(survey, "shopping")


def six(value):
    return float(f"{value:.6g}")


def test_spline_distance_recovery(survey, tmp_path):
    slopes = [-0.6, -0.1, -0.4]
    data = set_shopping(survey, distance={"form": "spline", "knots": [3, 7], "values": slopes})
    assert estimation.check_likelihood(data) < 1e-4
    truth = {f"shopping.distance.values.{i}": slope for i, slope in enumerate(slopes)}
    spec = estimation.Spec(data)
    spec.free(*truth, start=0.0)
    spec.free("shopping.logsum", "shopping.intrazonal")
    result = assert_recovers(data, spec, truth)

    result.write(tmp_path / "estimated")
    loaded = survey.model._context.coefficients.tour_destination["shopping"]["distance"]
    assert loaded["knots"] == [3.0, 7.0]
    assert loaded["values"] == [six(result.values[place]) for place in truth]


@pytest.mark.parametrize(
    ("by", "slopes"),
    [
        ("income_band", {1: -0.5, 3: -0.05}),
        ("sex", {1: -0.6}),
        ("person_type", {"retired": -0.6}),
        ("car_sufficiency", {0: -0.5, 2: -0.05}),
    ],
)
def test_segment_distance_recovery(survey, tmp_path, by, slopes):
    segments = {"by": by, "values": {code: {"distance": slope} for code, slope in slopes.items()}}
    data = set_shopping(survey, "all", distance=-0.25, time=-0.02, segments=segments)  # shopping has none of its own
    assert estimation.check_likelihood(data) < 1e-4
    truth = {"shopping.distance": -0.25}
    truth |= {f"shopping.segments.{code}.distance": slope for code, slope in slopes.items()}
    spec = estimation.Spec(data)
    spec.free(*truth, start=0.0)
    spec.free("shopping.logsum", "shopping.intrazonal")
    result = assert_recovers(data, spec, truth)

    result.write(tmp_path / "estimated")
    loaded = survey.model._context.coefficients.tour_destination["shopping"]
    values = [loaded["distance"], *(loaded["segments"]["values"][code]["distance"] for code in slopes)]
    assert [term["value"] for term in values] == [six(result.values[place]) for place in truth]
    assert loaded["time"]["value"] == -0.02
    assert survey.model._context.coefficients.tour_destination["social"]["distance"]["value"] == -0.25  # of `all`


def test_zone_column_form_recovery(survey, tmp_path):
    bands = {"form": "bands", "edges": [3], "values": [0.0, -0.8]}
    data = set_shopping(survey, zone_columns={"parking_cost": bands})
    assert estimation.check_likelihood(data) < 1e-4
    truth = {"shopping.zone_columns.parking_cost.values.1": -0.8}
    spec = estimation.Spec(data)
    spec.free(*truth, start=0.0)
    spec.free("shopping.logsum", "shopping.intrazonal")
    result = assert_recovers(data, spec, truth)

    result.write(tmp_path / "estimated")
    loaded = survey.model._context.coefficients.tour_destination["shopping"]["zone_columns"]["parking_cost"]
    assert loaded == bands | {"values": [0.0, six(result.values[next(iter(truth))])]}


@pytest.mark.parametrize(
    ("terms", "truth"),
    [
        ({"size_scale": 0.6}, {"shopping.size_scale": 0.6}),
        (
            {"size_form": "separate", "size": {"emp_retail": 0.7, "emp_service": 0.3}},
            {"shopping.size.emp_retail": 0.7, "shopping.size.emp_service": 0.3},
        ),
    ],
)
def test_size_form_recovery(survey, tmp_path, terms, truth):
    data = set_shopping(survey, **terms)
    assert estimation.check_likelihood(data) < 1e-4
    spec = estimation.Spec(data)
    spec.free(*truth, start=1.0)
    spec.free("shopping.logsum", "shopping.intrazonal")
    result = assert_recovers(data, spec, truth)

    result.write(tmp_path / "estimated")
    loaded = survey.model._context.coefficients.tour_destination["shopping"]
    for place, value in result.values.items():
        if place in truth:
            entry, key = loaded, place.split(".")[1:]
            for part in key:
                entry = entry[part]
            assert entry == six(value)


def test_forms_and_segments_are_the_engines(survey):
    """The utility of a linear_log term with no log, as a spline and as segments by car sufficiency"""
    commute = survey.model._context.coefficients.work_location["commute"]
    commute["distance"] = {"form": "linear_log", "linear": -0.1, "log": 0.0}
    data = estimation.work_location(survey)
    expected = survey._context(expected_usual=True).usual_logsum["work"]

    spline = {"form": "spline", "knots": [3.0, 7.0], "values": [-0.1] * 3}
    linear = {"form": "linear", "value": -0.1}
    segments = {0: {"distance": linear}, 2: {"distance": spline}}
    commute["distance"], commute["segments"] = spline, {"by": "car_sufficiency", "values": segments}
    forms = estimation.work_location(survey)
    np.testing.assert_allclose(forms.log_probability, data.log_probability, rtol=0, atol=1e-6)
    assert estimation.check_likelihood(forms) < 1e-4
    np.testing.assert_allclose(survey._context(expected_usual=True).usual_logsum["work"], expected, rtol=1e-6)

    segments[2]["distance"] = spline | {"values": [-0.3] * 3}  # other slopes than the entry's
    assert estimation.check_likelihood(estimation.work_location(survey)) < 1e-4


def test_the_likelihood_is_the_engines(survey):
    for data in (
        estimation.tour_destination(survey, "shopping"),
        estimation.tour_destination(survey, "shopping", alternatives=20),
        estimation.work_location(survey),
        estimation.work_location(survey, alternatives=20),
        estimation.school_location(survey, "primary"),
        estimation.school_location(survey, "secondary", alternatives=20),
    ):
        assert estimation.check_likelihood(data) < 1e-4, data.name

    # The usual locations take the run's shadow prices as an offset, as in application
    prices = survey.model._context.shadow_prices["work"]
    data = estimation.work_location(survey)
    assert prices.any()
    np.testing.assert_array_equal(data.table["offset.0"], prices[data.table["kind"], 0])


def test_tour_destination_recovery_with_sampled_alternatives(survey):
    section = survey.model._context.coefficients.tour_destination["shopping"]
    truth = perturb(section, "shopping")
    truth["shopping.size.emp_service"] = section["size"]["emp_service"]
    section["size"] = section["size"] | {"emp_service": 0.5}
    data = estimation.tour_destination(survey, "shopping", alternatives=20)
    spec = estimation.Spec(data)
    spec.free("shopping.logsum", "shopping.distance.linear", "shopping.distance.log", "shopping.intrazonal")
    spec.free("shopping.size.emp_service", lower=0.0)
    assert_recovers(data, spec, truth, partial(estimate_both_ways, rows_at_a_time=1000))


def test_work_location_recovery(survey, tmp_path):
    truth = perturb(survey.model._context.coefficients.work_location["commute"], "commute")
    data = estimation.work_location(survey, alternatives=30)
    spec = estimation.Spec(data)
    spec.free(*truth)
    result = assert_recovers(data, spec, truth)

    survey.model.load_coefficients(survey.model.settings.coefficients_folder)  # without the values moved in memory
    result.write(tmp_path)
    distance = survey.model._context.coefficients.work_location["commute"]["distance"]
    assert distance["linear"] == six(result.values["commute.distance.linear"])
    assert distance["log"] == six(result.values["commute.distance.log"])


def test_school_location_recovery(survey):
    level = survey.model._context.coefficients.school_location["levels"]["primary"]
    truth = perturb(level, "levels.primary")
    level["zone_columns"] = {"parking_cost": {"form": "linear", "value": 0.0}}  # in the utility, and held there
    data = estimation.school_location(survey, "primary")
    assert data.values["levels.primary.zone_columns.parking_cost"] == 0.0
    spec = estimation.Spec(data)
    spec.free(*truth)
    assert_recovers(data, spec, truth)

    level["zone_columns"] = {"parking_cost": {"form": "bands", "edges": [3.0], "values": [0.0, -0.8]}}
    assert estimation.check_likelihood(estimation.school_location(survey, "primary")) < 1e-4


def test_usual_location_profile_recovery(tmp_path):
    settings = make_region(tmp_path, n_zones=30, n_persons=12_000, n_stations=4, seed=7)
    model = DemandModel(settings)
    set_skims(model, SyntheticSupply(tmp_path))
    commute = model._context.coefficients.work_location["commute"]
    own = {"distance": {"form": "linear", "value": -0.3}}
    commute["segments"] = {"by": "car_sufficiency", "values": {2: own}}
    model.run()
    survey = estimation.Survey(model, *write_survey(model, tmp_path, n_households=12_000))
    truth = perturb(commute, "commute")
    truth["commute.segments.2.distance"] = own["distance"]["value"]
    own["distance"] = {"form": "linear", "value": -0.1}
    model.run_long_term()  # the shadow prices of the wrong coefficients

    data = estimation.work_location(survey)
    spec = estimation.Spec(data)
    spec.free(*truth)
    with pytest.raises(ValueError, match="without `districts`"):
        estimation.estimate_usual_location(estimation.work_location(survey, districts="households"), spec)
    result = estimation.estimate_usual_location(data, spec)
    assert result.converged
    estimates = result.estimates.loc[list(truth)]
    error = np.abs(estimates["value"] - list(truth.values()))
    assert (error <= 3 * estimates["robust_std_err"]).all(), estimates
    assert set(result.values) == set(truth)
