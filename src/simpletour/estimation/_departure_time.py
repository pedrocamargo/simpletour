"""The departure hours of a purpose's tours, given their observed modes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from simpletour import _terms as terms
from simpletour._data.settings import DEPARTURE_TERMS
from simpletour._steps import departure_mode
from simpletour.estimation._spec import EstimationData

if TYPE_CHECKING:
    from simpletour.estimation._spec import Spec
    from simpletour.estimation._survey import Survey


def departure_time(survey: Survey, purpose: str) -> EstimationData:
    """The choice among the 300 hour pairs of the purpose's tours with an observed mode and hours

    The hour terms of `departure_mode.yml` are its places, `departure.<purpose>.out_hour`, `.ret_hour` and `.duration`,
    and so are the shifts of each mode of the tours, `mode_departure.<purpose>.<mode>.out_hour` and so on, which
    `Result.write` puts in the CSV of `mode_departure`. `Spec.hours` and `Spec.mode_hours` put them on bases. The hourly
    parking charge of a tour with an observed car driver mode goes with its hour pairs, so the hour terms are estimated
    net of it.
    """
    ctx, tours = survey._context(), survey._tours
    coefficients, settings = ctx.coefficients.departure_mode, ctx.settings
    r = settings.purposes.index(purpose)
    of_purpose = tours.purpose == r
    # Every tour of those persons: the earlier ones take hours from the later ones
    rows = np.flatnonzero(np.isin(tours.person_index, tours.person_index[of_purpose]))
    observed = departure_mode.observed(ctx, tours, rows, must_drive=False)  # the observed mode is given

    own = np.flatnonzero(of_purpose[rows])  # the purpose's tours among the rows of `observed`
    sample = tours.take(rows[own])
    mode, out_hour, ret_hour = (values.astype(np.intp) for values in (sample.mode, sample.out_hour, sample.ret_hour))
    # The period pair of every hour pair (h1, h2), in the order of h1 * 24 + h2
    h1, h2 = np.triu_indices(terms.HOURS)
    pair_of = np.zeros((len(settings.periods), len(settings.periods)), np.intp)
    pair_of[tuple(settings._pairs.T)] = np.arange(len(settings._pairs))
    pair = pair_of[settings._hour_period[h1], settings._hour_period[h2]]
    hour_pair = np.zeros((terms.HOURS, terms.HOURS), np.intp)
    hour_pair[h1, h2] = np.arange(len(h1))

    offset = observed["offset"][own, mode]  # (n, pairs) of the observed mode; -inf where it can't make the pair
    free = observed["window"][own][:, h1, h2]
    reasons = {
        "no mode": mode < 0,
        "no destination": sample.destination < 0,
        "no return on the survey day": (out_hour < 0) | (ret_hour < out_hour),
    }
    n = np.arange(len(own))
    reasons["a mode that the model doesn't offer"] = np.isneginf(offset[n, pair[hour_pair[out_hour, ret_hour]]])
    reasons["hours that an earlier tour takes"] = ~free[n, hour_pair[out_hour, ret_hour]]
    keep, dropped = np.ones(len(own), bool), {}
    for reason, out in reasons.items():
        dropped[reason] = int((keep & out).sum())
        keep &= ~out

    own, sample, mode, out_hour, ret_hour = own[keep], sample.take(keep), mode[keep], out_hour[keep], ret_hour[keep]
    offset, free = offset[keep], free[keep]
    # The legs of the observed mode: the tour's utility terms, with the cost of its VoT band, and what they leave
    band = ctx.band(sample.household_index)
    estimated = [terms.MODE_TERMS.index(term) for term in terms.ESTIMATED_TERMS]
    beta = np.tile(coefficients.mode_terms[r, estimated], (len(own), 1))
    beta[:, terms.ESTIMATED_TERMS.index("cost")] = coefficients.cost_by_band[r, 0 if band is None else band]
    legs = np.einsum("npk,nk->np", observed["terms"][own, mode], beta) + offset
    # And the shifts of the person type's and segment's hour terms, which the engine adds to the purpose's
    person_type = ctx.population.person_type[sample.person_index]
    segment = departure_mode.departure_segment(ctx, sample)
    out_shift, ret_shift, duration_shift = (
        getattr(coefficients, f"{term}_pt")[r, person_type]
        - getattr(coefficients, term)[r]
        + getattr(coefficients, f"{term}_seg")[r, segment]
        for term in DEPARTURE_TERMS
    )
    shift = out_shift[:, h1] + ret_shift[:, h2] + duration_shift[:, h2 - h1]
    # A car driver's hourly parking charge depends on the hours away, so it doesn't shift the hours of a period pair
    # alike: what it adds to the pair's legs is taken back, and each hour pair takes its own
    pays = (settings._mode_table.kind[mode] == terms.KINDS.index("car_driver"))[:, None]
    legs -= np.where(pays, observed["parking_pairs"][own], 0.0)
    shift += np.where(pays, observed["parking_hours"][own][:, h2 - h1], 0.0)
    open_pairs = free & np.isfinite(legs[:, pair])
    data = np.where(open_pairs, (legs[:, pair] + shift) / coefficients.time_scale[r], 0.0)

    weight = survey.weights["tours"][rows][own]
    table = pd.DataFrame(
        {
            "household_id": ctx.population.household_id[sample.household_index],
            "person_id": ctx.population.person_id[sample.person_index],
            "tour_id": sample.tour_id,
            "choice": hour_pair[out_hour, ret_hour],
            "weight": weight / weight.mean(),
        }
        | {f"open{j}": open_pairs[:, j].astype(np.int8) for j in range(len(h1))}
        | {f"offset{j}": data[:, j] for j in range(len(h1))}
    )
    # Dummies of the observed mode, which pick its shifts
    modes = {int(m): settings._mode_table.names[m] for m in np.unique(mode)}
    table = table.assign(**{f"is.{name}": (mode == m).astype(np.int8) for m, name in modes.items()})

    places = [f"departure.{purpose}.{term}" for term in DEPARTURE_TERMS]
    scale_place = f"nesting.{purpose}.time_scale"
    values: dict[str, float | list[float]] = {
        place: getattr(coefficients, term)[r].tolist() for place, term in zip(places, DEPARTURE_TERMS, strict=True)
    }
    values[scale_place] = float(coefficients.time_scale[r])
    shift_places = {
        name: [f"mode_departure.{purpose}.{name}.{term}" for term in DEPARTURE_TERMS] for name in modes.values()
    }
    for m, name in modes.items():
        for place, term in zip(shift_places[name], DEPARTURE_TERMS, strict=True):
            values[place] = getattr(coefficients, f"{term}_mode")[r, m].tolist()

    # A survey term enters every hour pair that one of its alternatives names, once
    clock = (np.arange(terms.HOURS) + settings.day_start) % terms.HOURS
    labels = [
        {f"out_hour.{clock[a]}", f"ret_hour.{clock[b]}", f"duration.{b - a}"}
        for a, b in zip(h1.tolist(), h2.tolist(), strict=True)
    ]

    def survey_terms(column: str, names: list[str]) -> dict[int, np.ndarray]:
        if unknown := [name for name in names if not any(name in of_pair for of_pair in labels)]:
            raise ValueError(
                f"unknown alternative {unknown[0]!r}; expected out_hour.<clock hour>, ret_hour.<clock hour> or "
                "duration.<hours>"
            )
        x = survey._values(column, persons=sample.person_index, tours=rows[own])
        return {j: x for j, of_pair in enumerate(labels) if of_pair.intersection(names)}

    def loglike(spec: Spec) -> Any:
        from biogeme import models
        from biogeme.expressions import Variable

        scale = spec._at(scale_place)
        # It divides the hour terms only here, as the legs are data: an estimate of it would not be the engine's
        if not (isinstance(scale, (int, float)) and scale == values[scale_place]):
            raise ValueError(f"departure_time: {scale_place} is estimated in mode_choice: keep it at the file's value")
        out, ret, duration = ([value / scale for value in spec._at(place)] for place in places)
        utility = {
            j: out[a] + ret[b] + duration[b - a] + Variable(f"offset{j}")
            for j, (a, b) in enumerate(zip(h1.tolist(), h2.tolist(), strict=True))
        }
        for j in utility:
            for extra in spec._extra(j):
                utility[j] = utility[j] + extra / scale
        for name, by_term in shift_places.items():
            shifts = [spec._at(place) for place in by_term]
            if all(isinstance(value, (int, float)) and value == 0 for values in shifts for value in values):
                continue
            own_out, own_ret, own_duration = ([value / scale for value in values] for values in shifts)
            is_mode = Variable(f"is.{name}")
            for j, (a, b) in enumerate(zip(h1.tolist(), h2.tolist(), strict=True)):
                utility[j] = utility[j] + is_mode * (own_out[a] + own_ret[b] + own_duration[b - a])
        available: dict[int, Any] = {j: Variable(f"open{j}") for j in utility}
        return models.loglogit(utility, available, Variable("choice"))

    return EstimationData(
        name="departure_time",
        file="departure_mode",
        model=survey.model,
        table=table,
        log_probability=observed["log_probability"][own, 1],
        dropped=dropped,
        values=values,
        loglike=loglike,
        _survey=survey_terms,
    )
