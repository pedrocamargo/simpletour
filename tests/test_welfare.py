import logging
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml
from region import SyntheticSupply, set_skims

from simpletour import DemandModel, consumer_surplus
from simpletour import _terms as terms


def copy_of(region, folder, change=lambda settings: None, utility=None) -> DemandModel:
    """A model of a copy of the region, with `change` made to its settings and `utility` to the terms of all purposes in
    departure_mode.yml, on free-flow skims"""
    folder = shutil.copytree(region.parent, folder, ignore=shutil.ignore_patterns("output"))
    settings = yaml.safe_load((folder / region.name).read_text())
    change(settings)
    (folder / region.name).write_text(yaml.safe_dump(settings, sort_keys=False))
    if utility:
        path = folder / "coefficients" / "departure_mode.yml"
        entries = yaml.safe_load(path.read_text())
        entries["utility"]["all"] |= utility
        path.write_text(yaml.safe_dump(entries, sort_keys=False))
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    return model


def fixed_decisions(model, folder):
    """The long-term decisions of a model as CSV files, which load with any seed"""
    model.run_long_term()
    paths = folder / "households.csv", folder / "persons.csv"
    model.households.to_csv(paths[0], index=False)
    model.persons.to_csv(paths[1], index=False)
    return paths


def test_a_model_against_itself_gives_zero(demand_model, tmp_path):
    demand_model.run()
    demand_model.write_outputs(tmp_path, logsums=True)
    surplus = consumer_surplus(demand_model, tmp_path / "person_logsums.parquet", by=("purpose", "home_zone_id"))
    assert len(surplus) == len(demand_model.settings.purposes) * len(demand_model.zone_ids)
    assert not surplus[["minutes", "currency", "excluded"]].to_numpy().any()
    np.testing.assert_array_equal(surplus.tours_base, surplus.tours_scenario)
    zones = pd.read_parquet(tmp_path / "zone_accessibility.parquet")
    pd.testing.assert_frame_equal(zones, demand_model.zone_accessibility())


def test_a_cheaper_car_gains_in_every_purpose(demand_model, region, tmp_path):
    decisions = fixed_decisions(demand_model, tmp_path)
    surpluses, models = [], []
    for seed in (0, 1):  # nothing is drawn, so another seed gives the same
        runs = []
        for cost in (0.15, 0.05):

            def change(settings, seed=seed, cost=cost):
                settings["seed"] += seed
                settings["skims"]["operating_cost_per_km"] = cost

            runs.append(copy_of(region, tmp_path / f"seed_{seed}_cost_{cost}", change))
            runs[-1].load_long_term_decisions(*decisions)
        surpluses.append(consumer_surplus(runs[0], runs[1]))
        models += runs
    pd.testing.assert_frame_equal(*surpluses)
    surplus = surpluses[0]
    assert list(surplus.purpose) == list(demand_model.settings.purposes)
    assert (surplus[["minutes", "currency"]] > 0).all().all() and not surplus.excluded.any()

    # The expected tours against those of a simulated day, within their sampling error
    model = models[-1]
    expected = model.person_logsums()
    model.choose_tours()
    simulated = np.bincount(model.tours.purpose.cat.codes, minlength=len(model.settings.purposes))
    for purpose, name in enumerate(model.settings.purposes):
        tours = expected[f"{name}_tours"].sum()
        assert abs(simulated[purpose] - tours) < 4 * np.sqrt(model.settings._max_tours[purpose] * tours)


# Currency is over the cost of each person's income band: a band with a smaller cost values a gain in minutes at more
def test_currency_is_over_the_cost_of_the_persons_income_band(region, tmp_path):
    def bands(settings, operating_cost=0.15):
        settings["population"]["income_bands"] = [40_000, 70_000]
        settings["skims"]["operating_cost_per_km"] = operating_cost

    utility = {"cost": [-0.5, -0.25, -0.1]}  # of every purpose but work, whose cost is one number
    base = copy_of(region, tmp_path / "base", bands, utility)
    decisions = fixed_decisions(base, tmp_path)
    scenario = copy_of(region, tmp_path / "cheap", lambda settings: bands(settings, 0.05), utility)
    for model in (base, scenario):
        model.load_long_term_decisions(*decisions)
    coefficients = base._context.coefficients.departure_mode
    car_time = np.abs(coefficients.mode_terms[:, terms.MODE_TERMS.index("car_time")])
    cost = np.abs(coefficients.cost_by_band)
    assert cost.shape == (len(base.settings.purposes), 3)

    logsums = scenario.person_logsums()
    band = logsums.income_band.to_numpy() - 1  # from 1
    assert (np.bincount(band, minlength=3) > 100).all()
    for purpose, name in enumerate(base.settings.purposes):  # one utility in either unit
        currency, minutes = logsums[f"{name}_currency"], logsums[f"{name}_minutes"]
        np.testing.assert_allclose(currency * cost[purpose, band], minutes * car_time[purpose], rtol=1e-6)

    surplus = consumer_surplus(base, scenario)
    assert (surplus[["minutes", "currency"]] > 0).all().all()
    purpose = [base.settings.purposes.index(name) for name in surplus.purpose]
    ratio = car_time[purpose] / cost[purpose, surplus.income_band - 1]
    np.testing.assert_allclose(surplus.currency / surplus.minutes, ratio, rtol=1e-3)


def test_runs_that_compare_otherwise(region, tmp_path, caplog):
    def escort_without_logsum(folder):
        path = folder / "coefficients" / "tour_destination.yml"
        entries = yaml.safe_load(path.read_text())
        entries["escort"]["logsum"] = 0.0
        path.write_text(yaml.safe_dump(entries, sort_keys=False))

    folder = shutil.copytree(region.parent, tmp_path / "base", ignore=shutil.ignore_patterns("output"))
    escort_without_logsum(folder)
    base = DemandModel(folder / region.name)
    set_skims(base, SyntheticSupply(folder))
    with pytest.raises(ValueError, match="person_logsums needs the long-term decisions"):
        base.person_logsums()
    decisions = fixed_decisions(base, tmp_path)
    assert base.zone_accessibility().query("purpose == 'escort'").minutes.notna().all()  # the mean logsum

    # Another land use moves escort tours between zones, whose destinations don't respond to the logsum
    landuse = pd.read_parquet(folder / "landuse.parquet")
    folder = shutil.copytree(folder, tmp_path / "landuse")
    landuse.assign(households=landuse.households * np.linspace(0.5, 2.0, len(landuse))).to_parquet(
        folder / "landuse.parquet", index=False
    )
    scenario = DemandModel(folder / region.name)
    set_skims(scenario, SyntheticSupply(folder))
    scenario.load_long_term_decisions(*decisions)
    with caplog.at_level(logging.WARNING):
        consumer_surplus(base, scenario, by=())
    assert "the destination utilities of escort differ" in caplog.text

    cheap = copy_of(region, tmp_path / "cheap", lambda settings: settings["skims"].update(operating_cost_per_km=0.05))
    cheap.run_long_term()  # its own, which the cheaper car moves
    with pytest.raises(ValueError, match="the long-term decisions differ"):
        consumer_surplus(base, cheap)
    with pytest.raises(ValueError, match="by: unknown 'district'"):
        consumer_surplus(base, base, by=("district",))
