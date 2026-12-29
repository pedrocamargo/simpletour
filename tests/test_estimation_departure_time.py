import shutil

import numpy as np
import pytest
import yaml
from region import SyntheticSupply, estimate_both_ways, price_parking, set_skims, write_survey

from simpletour import DemandModel, estimation
from simpletour._data.settings import load_coefficients
from simpletour.estimation import _spec

pytest.importorskip("biogeme")


# Bases of the work tours' hour terms, with knots at clock hours, and the hours away from 0
BASES = {
    "out_hour": estimation.piecewise_linear([5, 7, 9, 13]),
    "ret_hour": estimation.piecewise_linear([12, 16, 20]),
    "duration": estimation.piecewise_linear([4, 9, 14]),
}
DAY_START = 3  # of the region


def bases() -> dict[str, np.ndarray]:
    """float64 (24, columns) of each term, by the hours of the terms: from day_start, and the hours away"""
    return {term: basis.values(0 if term == "duration" else DAY_START) for term, basis in BASES.items()}


# The generating values of their columns, in units of time_scale
TRUTH = {"out_hour": [-2.0, 0.0, -1.0, -2.5], "ret_hour": [-1.5, 0.0, -1.2], "duration": [-2.0, 0.0, -1.5]}
SHIFTS = "purpose,person_type,term,hour,value\n" + "".join(
    f"work,part_time_worker,out_hour,{hour},0.6\n" for hour in range(5, 10)
)


CAR_SHIFTS = {"out_hour": [1.0, 0.0, -0.5, 0.0], "ret_hour": [0.0, 0.8, 0.0]}  # of the car driver, likewise


# The car driver's shifts of work tours in the files are `share` of the generating values on the bases, times time_scale
def set_mode_shifts(folder, share: float) -> None:
    entries = yaml.safe_load((folder / "coefficients" / "departure_mode.yml").read_text())
    scale = share * entries["nesting"]["all"]["time_scale"]
    rows = "".join(
        f"work,car_driver,{term},{hour},{value}\n"
        for term, values in CAR_SHIFTS.items()
        for hour, value in enumerate((scale * bases()[term] @ values).tolist())
    )
    (folder / "coefficients" / "modes.csv").write_text("purpose,mode,term,hour,value\n" + rows)


# The work tours' hour terms of the files are `share` of the generating values on the bases, times time_scale
def set_hour_terms(folder, share: float) -> None:
    path = folder / "coefficients" / "departure_mode.yml"
    entries = yaml.safe_load(path.read_text())
    scale = share * entries["nesting"]["all"]["time_scale"]
    for (term, values), basis in zip(TRUTH.items(), bases().values(), strict=True):
        entries["departure"]["work"][term] = (scale * basis @ values).tolist()
    path.write_text(yaml.safe_dump(entries, sort_keys=False))


@pytest.fixture(scope="module")
def survey(region, tmp_path_factory):
    """A survey of a run of the region with transit fare classes, VoT bands, hour shifts by person type, by household
    size and by mode, and parking by the hour, free for some workers, whose files have since moved away from the
    generating hour terms"""
    folder = shutil.copytree(region.parent, tmp_path_factory.mktemp("hours") / "region")
    price_parking(folder)
    settings = yaml.safe_load((folder / region.name).read_text())
    settings["population"]["income_bands"] = [30_000, 60_000]
    fares = {"part_time_worker": {"base": 1.0}, "school_child": {"base": 0.5}}
    settings["skims"]["fare"]["person_type"] = fares
    (folder / region.name).write_text(yaml.safe_dump(settings, sort_keys=False))
    coefficients = folder / "coefficients"
    entries = yaml.safe_load((coefficients / "departure_mode.yml").read_text())
    entries["utility"]["all"]["cost"] = [-0.35, -0.25, -0.15]
    entries["utility"]["work"]["cost"] = [-0.25, -0.18, -0.1]
    entries["person_type_departure"] = "shifts.csv"
    entries["mode_departure"] = "modes.csv"
    entries["segment_departure"] = {"by": "hh_size", "file": "segments.csv"}
    segments = "purpose,segment,term,hour,value\nwork,1,out_hour,4,0.5\nwork,2,duration,9,-0.5\n"
    (coefficients / "segments.csv").write_text(segments)
    (coefficients / "shifts.csv").write_text(SHIFTS)
    set_mode_shifts(folder, 1.0)
    (coefficients / "departure_mode.yml").write_text(yaml.safe_dump(entries, sort_keys=False))
    set_hour_terms(folder, 1.0)

    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    model.run()
    survey = estimation.Survey(model, *write_survey(model, folder))
    set_hour_terms(folder, 0.5)
    model.load_coefficients(coefficients)
    return survey


def test_the_data_has_the_engines_likelihood(survey):
    data = estimation.departure_time(survey, "work")
    assert estimation.check_likelihood(data) < 1e-4
    assert estimation.check_likelihood(estimation.mode_choice(survey)) < 1e-4  # with the modes' shifts


def test_estimation_recovers_the_hour_terms(survey):
    data = estimation.departure_time(survey, "work")
    spec = estimation.Spec(data)
    assert survey.model.settings.day_start == DAY_START
    spec.hours("work", **BASES)
    result = estimate_both_ways(data, spec, rows_at_a_time=300)
    # The generating values of the columns that the hour pairs identify, which Spec.hours kept: the same utility of
    # every hour pair, up to a constant
    h1, h2 = np.triu_indices(24)
    rows, columns = {"out_hour": h1, "ret_hour": h2, "duration": h2 - h1}, bases()
    utility = sum(columns[term][rows[term]] @ values for term, values in TRUTH.items())
    kept = [name.split(".")[2:] for name in result.estimates.index]
    x = np.column_stack([np.ones(len(h1)), *(columns[term][rows[term], int(k)] for term, k in kept)])
    truth = np.linalg.lstsq(x, utility, rcond=None)[0][1:]
    assert np.allclose(x[:, 1:] @ truth - utility, (x[:, 1:] @ truth - utility).mean())  # within their span
    error = (result.estimates["value"] - truth) / result.estimates["robust_std_err"]
    assert result.converged and error.abs().max() < 3


def test_estimation_recovers_the_shifts_of_a_mode(survey, tmp_path, monkeypatch):
    data = estimation.departure_time(survey, "work")
    spec = estimation.Spec(data)
    spec.hours("work", **BASES)
    spec.mode_hours("work", "car_driver", **BASES)
    result = estimation.estimate(data, spec)
    assert result.converged
    # The generating values of the car driver's columns, up to a constant
    h1, h2 = np.triu_indices(24)
    rows, columns = {"out_hour": h1, "ret_hour": h2, "duration": h2 - h1}, bases()
    utility = sum(columns[term][rows[term]] @ values for term, values in CAR_SHIFTS.items())
    estimates = result.estimates[result.estimates.index.str.startswith("mode_departure.work.car_driver.")]
    kept = [name.split(".")[3:] for name in estimates.index]
    x = np.column_stack([np.ones(len(h1)), *(columns[term][rows[term], int(k)] for term, k in kept)])
    truth = np.linalg.lstsq(x, utility, rcond=None)[0][1:]
    error = (estimates["value"] - truth) / estimates["robust_std_err"]
    assert error.abs().max() < 3, estimates.assign(truth=truth)

    model = survey.model
    folder = model.settings.coefficients_folder
    try:
        result.write(tmp_path / "written")
        written = model._context.coefficients.departure_mode
        work, car = model.settings.purposes.index("work"), model.settings._mode_table.names.index("car_driver")
        np.testing.assert_allclose(
            written.out_hour_mode[work, car], result.values["mode_departure.work.car_driver.out_hour"], rtol=1e-5
        )
        assert estimation.check_likelihood(estimation.departure_time(survey, "work")) < 1e-4

        # A file without `mode_departure` gets mode_departure.csv, which a failed check removes
        plain = shutil.copytree(folder, tmp_path / "plain")
        entries = yaml.safe_load((plain / "departure_mode.yml").read_text())
        del entries["mode_departure"]
        (plain / "departure_mode.yml").write_text(yaml.safe_dump(entries, sort_keys=False))

        def fail_the_check(settings, landuse, **kwargs):
            if not kwargs:  # the reload of what was written
                raise ValueError("a failed check")
            return load_coefficients(settings, landuse, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(_spec, "load_coefficients", fail_the_check)
            with pytest.raises(ValueError, match="a failed check"):
                result.write(plain)
        assert not (plain / "mode_departure.csv").exists()
        result.write(plain)
        written = model._context.coefficients.departure_mode
        np.testing.assert_allclose(
            written.out_hour_mode[work, car], result.values["mode_departure.work.car_driver.out_hour"], rtol=1e-5
        )

        written.out_hour_mode[work, car] += 0.1  # as calibration leaves them
        with pytest.raises(ValueError, match="calibrated coefficients differ .* in mode_departure"):
            result.write(tmp_path / "refused")
    finally:
        model.load_coefficients(folder)
