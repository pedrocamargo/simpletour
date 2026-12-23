import pytest
from region import SyntheticSupply, make_region

from simpletour.context import ModelContext
from simpletour.model import entry, feedback


@pytest.fixture(scope="session")
def region(tmp_path_factory):
    """Settings path of a small generated region shared by the tests"""
    return make_region(tmp_path_factory.mktemp("region"), n_zones=60, n_persons=6_000, n_stations=4, seed=7)


@pytest.fixture
def ctx(region) -> ModelContext:
    """A model context on the small generated region, with free-flow skims and station candidates"""
    ctx = entry.load(region)
    feedback.initial_skims(ctx, SyntheticSupply(region.parent))
    return ctx
