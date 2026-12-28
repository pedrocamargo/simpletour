import pytest
import yaml
from region import SyntheticSupply, set_skims

from simpletour import DemandModel, estimation

# The freed coefficients of 1, 2 and 3+ cars against none; the work accessibility of 2 and 3+ cars share theirs
FREE = {
    "constant": ["constant_1", "constant_2", "constant_3"],
    "log_income": ["log_income_1", "log_income_2", "log_income_3"],
    "work_accessibility": ["work_1", "work_2", "work_2"],
}
PERTURBATION = {"constant": 0.3, "log_income": -0.3, "work_accessibility": -0.04}


@pytest.fixture
def demand_model(region, tmp_path) -> DemandModel:
    """The region with VoT bands and fare classes besides its stations, for the `survey` fixture"""
    settings = yaml.safe_load(region.read_text(encoding="utf-8"))
    for name, file in settings["inputs"].items():  # read where the region is
        settings["inputs"][name] = str(region.parent / file)
    settings["coefficients"] = str(region.parent / "coefficients")
    settings["population"]["income_bands"] = [40_000, 70_000]
    settings["skims"]["fare"]["person_type"] = {"retired": {"base": 1.0}, "school_child": {"base": 0.5}}
    path = tmp_path / "settings.yml"
    path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    model = DemandModel(path)
    set_skims(model, SyntheticSupply(region.parent))
    return model


def test_car_ownership_recovers_the_generating_coefficients(survey):
    pytest.importorskip("biogeme")
    term = survey.model._context.coefficients.car_ownership["terms"]
    generating = {}
    for name, betas in FREE.items():  # perturb what is to be recovered
        values = term[name] if name == "constant" else term[name]["value"]
        generating |= dict(zip(betas, values[1:], strict=True))
        values[1:] = [value + PERTURBATION[name] for value in values[1:]]

    data = estimation.car_ownership(survey)
    assert estimation.check_likelihood(data) < 1e-4
    spec = estimation.Spec(data)
    for name, betas in FREE.items():
        start = dict(zip(betas, (term[name] if name == "constant" else term[name]["value"])[1:], strict=True))
        free = {beta: spec.beta(beta, value) for beta, value in start.items()}
        spec.set(f"terms.{name}", [0.0] + [free[beta] for beta in betas])
    result = estimation.estimate(data, spec)
    assert result.converged
    estimates = result.estimates.loc[list(generating)]
    errors = (estimates["value"] - list(generating.values())) / estimates["robust_std_err"]
    assert (errors.abs() < 3).all(), errors
