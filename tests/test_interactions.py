"""Terms with `by`: parsed, evaluated by each chooser's code, and recovered by estimation on a run made with them."""

import shutil
from typing import Any

import numpy as np
import pytest
import yaml
from region import SyntheticSupply, four_periods, set_skims

from simpletour import DemandModel, _forms, estimation

DISTANCE: dict[str, Any] = {"value": -0.15, "by": "income_band", "values": {1: -0.45, 3: -0.05}}
AGE: dict[str, Any] = {"value": 0.01, "by": "income_band", "values": {3: -0.02}}
WALK: dict[str, Any] = {"value": 0.0, "by": "person_type", "values": {"full_time_worker": -0.01}}


def test_a_by_term_has_the_term_of_each_code():
    term = _forms.Term(by={"income_band": {1: 0, 2: 1}}).parse(
        {"by": "income_band", "values": {2: {"form": "log", "value": 3.0}}, "term": {"form": "bands", "edges": [1]}},
        "file.yml: x",
    )
    _forms.set_coefficient(term, 1, 2.0)
    x, band = np.array([0.0, 2.0, 2.0]), np.array([0, 0, 1])
    np.testing.assert_allclose(_forms.evaluate(term, x, band), [0.0, 2.0, 3.0 * np.log(3.0)])
    assert _forms.places("x", term) == ["x.values.0", "x.values.1", "x.by.2.value"]
    assert _forms.Term(by={"income_band": {1: 0, 2: 1}}).parse(_forms.plain(term), "file.yml: x") == term
    with pytest.raises(ValueError, match="takes no `by`"):
        _forms.Term().parse(DISTANCE, "file.yml: x")


@pytest.fixture
def demand_model(region, tmp_path) -> DemandModel:
    """The region with three income bands and `by` terms in shopping and mode choice, which `survey` is a run of"""
    folder = shutil.copytree(region.parent, tmp_path / "model", ignore=shutil.ignore_patterns("output"))

    def change(path, edit):
        content = yaml.safe_load((folder / path).read_text(encoding="utf-8"))
        edit(content)
        (folder / path).write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")

    four_periods(folder / region.name)
    change(region.name, lambda c: c["population"].update(income_bands=[35_000, 60_000]))
    change("coefficients/tour_destination.yml", lambda c: c["shopping"].update(distance=DISTANCE))
    change("coefficients/tour_frequency.yml", lambda c: c["shopping"].update(person_columns={"age": AGE}))
    change("coefficients/departure_mode.yml", lambda c: c.update(person_columns={"walk": {"age": WALK}}))
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    return model


@pytest.mark.parametrize(
    "name, places, generating",
    [
        (
            "tour_destination",
            ["shopping.distance.value", "shopping.distance.by.1", "shopping.distance.by.3"],
            [-0.15, -0.45, -0.05],
        ),
        ("tour_frequency", ["shopping.person_columns.age.value", "shopping.person_columns.age.by.3"], [0.01, -0.02]),
        ("mode_choice", ["person_columns.walk.age.by.full_time_worker"], [-0.01]),
    ],
)
def test_estimation_recovers_the_terms_of_each_code(survey, tmp_path, name, places, generating):
    pytest.importorskip("biogeme")
    make = getattr(estimation, name)
    data = make(survey) if name == "mode_choice" else make(survey, "shopping")
    assert estimation.check_likelihood(data) < 1e-4
    spec = estimation.Spec(data)
    spec.free(*places, start=0.0)
    if name == "tour_frequency":
        spec.free("shopping.constant[0]")
    result = estimation.estimate(data, spec)
    assert result.converged
    estimates = result.estimates.loc[places]
    errors = (estimates["value"] - generating) / estimates["robust_std_err"]
    assert (errors.abs() < 3).all(), errors

    result.write(tmp_path / "estimated")
    again = make(survey) if name == "mode_choice" else make(survey, "shopping")
    np.testing.assert_allclose([again.values[place] for place in places], estimates["value"], rtol=1e-5)


def test_a_by_term_checks_the_domain_of_the_codes_it_is_for():
    value = {"value": 0.0, "by": "employed", "values": {1: {"form": "log", "value": 0.3, "shift": 0}}}
    term = _forms.Term(by={}).parse(value, "file.yml: x")
    hours, employed = np.array([0.0, 8.0]), np.array([0, 1])
    np.testing.assert_allclose(_forms.evaluate(term, hours, employed), [0.0, 0.3 * np.log(8.0)])
    with pytest.raises(ValueError, match="x.values.1: x \\+ shift must be positive"):
        _forms.evaluate(term, hours, employed[::-1])
