"""The number of tours of a purpose of each person."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import numpy as np

from simpletour import _forms
from simpletour._steps import frequency, logsums
from simpletour._steps.cars import log_income
from simpletour.estimation._linear import linear, probes, zeroed

if TYPE_CHECKING:
    from collections.abc import Callable

    from simpletour.estimation._spec import EstimationData
    from simpletour.estimation._survey import Survey


def tour_frequency(survey: Survey, purpose: str) -> EstimationData:
    """The purpose's chain of binary logits, one row per person and instance, with the places of `tour_frequency.yml`"""
    ctx = survey._context(expected_usual=True)
    settings, population, tours = ctx.settings, ctx.population, survey._tours
    index = settings.purposes.index(purpose)
    household = population.household_index
    count = len(population.person_id)
    made = np.bincount(tours.person_index[tours.purpose == index], minlength=count)
    before = np.bincount(tours.person_index[tours.purpose < index], minlength=count)

    # The persons and their logsums are those of `tours.run`
    usual = settings.usual_location[index]
    if usual:
        persons = np.flatnonzero(frequency.usual_zone(ctx, usual) >= 0)
        if usual == "work":  # a hybrid worker at home on the day makes no choice
            persons = persons[survey._commutes_today[persons]]
        access = logsums.at_usual_zone(ctx, usual, ctx.segment, persons)
    else:
        persons = np.arange(count)
        zones = population.home_zone[household]
        logsums.accessibility(ctx, index)
        access = logsums.chooser_accessibility(ctx, index, zones, ctx.person_segment(ctx.segment), persons=persons)
    coefficients = ctx.coefficients
    section = coefficients.tour_frequency[purpose]
    # The engine skips the term of a zero coefficient, so a logsum of -inf counts as 0 there. Under any other
    # coefficient it gives no tour, which is no observation, and Biogeme takes no -inf
    reachable = np.isfinite(access)
    if _forms.is_zero(section["accessibility"]):
        access, reachable = np.where(reachable, access, 0), np.ones(len(access), bool)
    dropped = {
        "tours of persons without a usual location": int(made.sum() - made[persons].sum()),
        "persons without a reachable destination": int((~reachable).sum()),
    }
    reachable &= population.fixed_purposes(persons) < 0  # who make no choice
    persons, access = persons[reachable], access[reachable]
    most = settings._max_tours[index]
    dropped["tours above max_tours"] = int(np.maximum(made[persons] - most, 0).sum())

    # Instance i is a row for every person who has made i - 1 tours
    rows = np.minimum(made[persons] + 1, most)
    row = np.repeat(np.arange(len(persons)), rows)  # the person of each row, as a position in `persons`
    instance = np.arange(len(row)) - np.repeat(np.cumsum(rows) - rows, rows) + 1
    choice = (made[persons][row] >= instance).astype(np.int8)

    income = log_income(population.income)[household][persons]
    arguments = (index, persons, access, before[persons], income)
    which = np.minimum(instance, len(section["constant"])) - 1  # the last constant repeats
    value = frequency.utility(ctx, *arguments)[row] + np.asarray(section["constant"])[which]
    log_probability = -np.logaddexp(0, np.where(choice, -value, value))

    places = [f"{purpose}.constant[{i}]" for i in range(len(section["constant"]))]
    columns = [which == i for i in range(len(section["constant"]))]
    by_column = ("person_columns", "household_columns", "zone_columns")
    zero: dict[str, Any] = {
        "person_type": dict.fromkeys(section["person_type"], 0.0),
        "log_income": 0.0,
        **{name: zeroed(section[name]) for name in ("accessibility", "tours_so_far", "income")},
        **{name: {column: zeroed(term) for column, term in section[name].items()} for name in by_column},
    }

    def probe(name: str, one: float | dict) -> np.ndarray:
        ctx.coefficients = dataclasses.replace(coefficients, tour_frequency={purpose: zero | {name: one}})
        return frequency.utility(ctx, *arguments)[row]

    powers = {}  # of the box_cox coefficients

    def add(place: str, name: str, one: float | dict) -> None:
        places.append(f"{purpose}.{place}")
        columns.append(probe(name, one))

    # The coefficients of the term at `stem`, which `within` puts into the section's entry
    def add_term(stem: str, name: str, term: dict, within: Callable[[dict], dict]) -> None:
        of_coefficient = {_forms.places(stem, term)[k]: (s, p) for s, (k, p) in _forms.powers(term).items()}
        for place, one in probes(stem, term, 1.0):
            add(place, name, within(one))
            if place in of_coefficient:
                suffix, power = of_coefficient[place]
                # at power 1 the probe is x + shift - 1 where the coefficient enters, and 0 elsewhere
                shifted = probe(name, within(_forms.unit_power(one))) + 1
                alternatives = np.column_stack([np.ones(len(row)), shifted])
                powers[f"{purpose}.{place}"] = (f"{purpose}.{stem}.{suffix}", power, alternatives)

    for name in section:
        if name == "person_type":
            for key in zero[name]:
                add(f"{name}.{key}", name, zero[name] | {key: 1.0})
        elif name == "log_income":
            add(name, name, 1.0)
        elif name in by_column:
            for column, term in zero[name].items():
                add_term(f"{name}.{column}", name, term, lambda one, c=column, of=zero[name]: of | {c: one})
        elif name != "constant":
            add_term(name, name, zero[name], lambda one: one)

    # A term of the i-th tour is of the i-th instance's rows, on the utility of making it
    def survey_terms(column: str, names: list[str]) -> dict[int, np.ndarray]:
        tours_made = {str(i): i for i in range(1, most + 1)}
        if unknown := [n for n in names if n not in tours_made]:
            raise ValueError(f"unknown tour {unknown[0]!r}; expected 1 to {most}")
        x = survey._values(column, persons=persons[row])
        return {1: x * np.isin(instance, [tours_made[n] for n in names])}

    weight = survey.weights["persons"][persons][row]
    return linear(
        survey.model,
        "tour_frequency",
        "tour_frequency",
        places,
        [np.column_stack([np.zeros(len(row)), column]) for column in columns],
        choice,
        weight / weight.mean(),
        log_probability,
        {reason: n for reason, n in dropped.items() if n},
        {
            "household_id": population.household_id[household[persons][row]],
            "person_id": population.person_id[persons][row],
        },
        survey_terms,
        powers,
    )
