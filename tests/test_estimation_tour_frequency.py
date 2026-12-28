import copy

import pytest
from test_welfare import copy_of

from simpletour import DemandModel, estimation

# The freed places of shopping: a reference type and the other types stay at their 0
FREE = ["constant[0]", "constant[1]", "constant[2]", "accessibility", "tours_so_far", "log_income"]
FREE += ["person_type.non_worker", "person_type.retired", "person_type.school_child"]


@pytest.fixture
def demand_model(region, tmp_path) -> DemandModel:
    """The region with VoT bands and fare classes besides its stations, for the `survey` fixture"""

    def change(settings):
        settings["population"]["income_bands"] = [40_000, 70_000]
        settings["skims"]["fare"]["person_type"] = {"retired": {"base": 1.0}, "school_child": {"base": 0.5}}

    return copy_of(region, tmp_path / "model", change, {"cost": [-0.5, -0.25, -0.1]})


def test_tour_frequency_recovers_the_generating_coefficients(survey):
    pytest.importorskip("biogeme")
    for purpose in ("work", "education"):  # the logsum at the usual zone
        assert estimation.check_likelihood(estimation.tour_frequency(survey, purpose)) < 1e-4

    frequency = survey.model._context.coefficients.tour_frequency
    section = copy.deepcopy(frequency["shopping"])
    generating = []
    for place in FREE:  # perturb what is to be recovered
        name, _, key = place.partition(".")
        holder = section
        if name.startswith("constant["):
            holder, key = section["constant"], int(name[9:-1])
        elif key:
            holder = section[name]
        else:
            key = name
        if isinstance(holder[key], dict):  # a linear term
            holder, key = holder[key], "value"
        generating.append(holder[key])
        holder[key] = 0.05 if place == "accessibility" else holder[key] + 0.3
    frequency["shopping"] = section

    data = estimation.tour_frequency(survey, "shopping")
    assert estimation.check_likelihood(data) < 1e-4
    places = [f"shopping.{place}" for place in FREE]
    spec = estimation.Spec(data)
    spec.free(*places)
    result = estimation.estimate(data, spec)
    assert result.converged
    estimates = result.estimates.loc[places]
    errors = (estimates["value"] - generating) / estimates["robust_std_err"]
    assert (errors.abs() < 3).all(), errors
