import shutil

import numpy as np
import pandas as pd
import pytest
from region import SyntheticSupply, price_parking, set_skims, write_survey

from simpletour import DemandModel, estimation
from simpletour._steps import destination, location, logsums, parking


def test_survey_of_a_run_reads_back(demand_model, survey):
    run, ctx = demand_model._context, survey._context()
    population, full = ctx.population, run.population
    persons = pd.Index(full.person_id).get_indexer(population.person_id)
    households = pd.Index(full.household_id).get_indexer(population.household_id)
    assert np.array_equal(
        persons, np.flatnonzero(np.isin(full.household_id[full.household_index], population.household_id))
    )
    for name in ("age", "worker", "student", "industry", "person_type"):
        np.testing.assert_array_equal(getattr(population, name), getattr(full, name)[persons])
    np.testing.assert_array_equal(ctx.cars, run.cars[households])
    np.testing.assert_array_equal(ctx.segment, run.segment[households])
    np.testing.assert_array_equal(ctx.work_zone, run.work_zone[persons])
    np.testing.assert_array_equal(ctx.school_zone, run.school_zone[persons])
    np.testing.assert_array_equal(ctx.wfh_tier == location.FULL_TIME, run.wfh_tier[persons] == location.FULL_TIME)

    tours = run.tours.take(np.isin(run.tours.person_index, persons))
    assert len(survey._tours) == len(tours) > 0
    np.testing.assert_array_equal(persons[survey._tours.person_index], tours.person_index)
    for name in ("tour_id", "purpose", "instance", "origin", "destination", "mode", "out_hour", "ret_hour"):
        np.testing.assert_array_equal(getattr(survey._tours, name), getattr(tours, name))
    assert all(np.all(weights == 1) for weights in survey.weights.values())

    # The public table: the model's tours, by id, name and clock hour
    columns = ["tour_id", "person_id", "household_id", "purpose", "instance", "destination_id", "mode"]
    columns += ["out_hour", "ret_hour"]
    expected = demand_model.tours.set_index("tour_id").loc[survey.tours.tour_id].reset_index()[columns]
    pd.testing.assert_frame_equal(survey.tours, expected)


def test_survey_of_tables_with_names(demand_model, survey, tmp_path):
    tables = [pd.read_parquet(path) for path in write_survey(demand_model, tmp_path)]
    again = estimation.Survey(demand_model, *tables)
    pd.testing.assert_frame_equal(again.tours, survey.tours)
    tables[2]["mode"] = tables[2]["mode"].astype(str).where(tables[2].index > 0, "hovercraft")
    with pytest.raises(ValueError, match="tours: unknown mode 'hovercraft'; expected one of car_driver"):
        estimation.Survey(demand_model, *tables)


def test_survey_free_parking_takes_the_place_of_the_draw(region, tmp_path):
    folder = shutil.copytree(region.parent, tmp_path / "priced")
    price_parking(folder)
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    model.run()
    households, persons, tours = write_survey(model, folder)
    # The run's `free_parking`, the other way round, so that the draw can't give it
    table = pd.read_parquet(persons)
    table.assign(free_parking=~table.free_parking).to_parquet(persons, index=False)

    ctx = estimation.Survey(model, households, persons, tours)._context()
    rows = pd.Index(model._context.population.person_id).get_indexer(ctx.population.person_id)
    drawn = parking.free(model._context)[rows]
    assert drawn.any()
    np.testing.assert_array_equal(parking.free(ctx), (ctx.population.worker > 0) & ~drawn)  # every worker who answered


def test_expected_usual_logsums_are_the_means_of_the_location_model(demand_model, survey):
    ctx, run = survey._context(expected_usual=True), demand_model._context
    home = ctx.population.home_zone[ctx.population.household_index]
    for usual, zone, choose in (
        ("work", ctx.work_zone, location.work_choice),
        ("school", ctx.school_zone, location.school_choice),
    ):
        workers = np.flatnonzero(zone >= 0)
        assert workers.size
        np.testing.assert_array_equal(zone[workers], home[workers])
        # The same persons in the model's own population
        choice = choose(run)
        at = pd.Index(run.population.person_id[choice.persons]).get_indexer(ctx.population.person_id[workers])
        persons, kind = choice.persons[at], choice.kind[at]
        purpose = run.settings.usual_location.index(usual)
        logsums.need(run, purpose)
        for sufficiency in range(3):
            segment = np.full(len(run.population.household_id), sufficiency, np.int8)
            grouped = destination.GroupedChoice(
                run,
                destination.distance_terms(run),
                origin=run.population.home_zone[run.population.household_index[persons]],
                kind=kind,
                segment=run.person_segment(segment, persons),
                purpose_of_kind=np.full(len(choice.base), purpose),
                coefficients=choice.coefficients,
            )
            expected = grouped.mean_logsums(choice.base + run.shadow_prices[usual])
            np.testing.assert_array_equal(ctx.usual_logsum[usual][:, sufficiency], expected.astype(np.float32))
