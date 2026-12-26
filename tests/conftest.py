import pytest
from region import SyntheticSupply, make_region, set_skims, write_survey

from simpletour import DemandModel, estimation
from simpletour._context import ModelContext


@pytest.fixture(scope="session")
def region(tmp_path_factory):
    """Settings path of a small generated region shared by the tests"""
    return make_region(tmp_path_factory.mktemp("region"), n_zones=60, n_persons=6_000, n_stations=4, seed=7)


@pytest.fixture
def demand_model(region) -> DemandModel:
    """A model of the small generated region, with free-flow skims"""
    model = DemandModel(region)
    set_skims(model, SyntheticSupply(region.parent))
    return model


@pytest.fixture
def ctx(demand_model) -> ModelContext:
    """The context of that model for the steps, with station candidates"""
    demand_model._prepare()
    return demand_model._context


@pytest.fixture
def survey(demand_model, tmp_path) -> estimation.Survey:
    """A sample of a run of `demand_model` as a survey of it"""
    demand_model.run()
    return estimation.Survey(demand_model, *write_survey(demand_model, tmp_path))
