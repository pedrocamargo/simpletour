import numpy as np
import pandas as pd

from simpletour._steps import destination, location, logsums


def test_survey_of_a_run_reads_back(demand_model, survey):
    run, ctx = demand_model._context, survey.context()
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
    assert len(survey.tours) == len(tours) > 0
    np.testing.assert_array_equal(persons[survey.tours.person_index], tours.person_index)
    for name in ("tour_id", "purpose", "instance", "origin", "destination", "mode", "out_hour", "ret_hour"):
        np.testing.assert_array_equal(getattr(survey.tours, name), getattr(tours, name))
    assert all(np.all(weights == 1) for weights in survey.weights.values())


def test_expected_usual_logsums_are_the_means_of_the_location_model(demand_model, survey):
    ctx, run = survey.context(expected_usual=True), demand_model._context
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
