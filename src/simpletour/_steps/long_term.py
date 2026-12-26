"""Long-term decisions: work from home, the usual work and school zones, and the cars of every household.

The steps run in the order that holds each purpose's logsums once (`logsums.plan`), which gives the choices of work and
school location, then car ownership, each made with the logsums of the run.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING

from simpletour._steps import cars, destination, location, logsums

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

    import numpy as np

    from simpletour._context import ModelContext


def run(ctx: ModelContext, timer: Callable[[str], AbstractContextManager[object]] = nullcontext) -> None:
    """Make the long-term decisions on the current skims; `timer(step)` times the parts of each step

    A model with no cars yet, from neither an earlier run nor a load, chooses the zones and cars twice: the first
    zones read the synthetic cars, the second the cars of the first car ownership, as those of every later run read the
    model's cars. Each location's shadow prices go through its two passes in order, and the school zones enter no car
    ownership, so the passes of work and of school are run apart.
    """
    ctx.fixed_long_term = False
    with timer("logsums"):  # the distance terms of the skims, which the timings count with the logsums
        destination.distance_terms(ctx)

    def locate(choose: Callable[[ModelContext, np.ndarray], None], usual: str, segment: np.ndarray) -> None:
        if usual in ctx.settings.usual_location:
            with timer("logsums"):
                logsums.need(ctx, ctx.settings.usual_location.index(usual))
        with timer("location"):
            choose(ctx, segment)

    def accessibility() -> None:  # of the accessibility purpose, for car ownership
        if ctx.settings._accessibility_purpose >= 0:
            with timer("logsums"):
                logsums.accessibility(ctx, ctx.settings._accessibility_purpose)

    def car_ownership() -> None:
        with timer("cars"):
            cars.run(ctx)

    if ctx.segment.size:
        locate(location.work, "work", ctx.segment)
        locate(location.school, "school", ctx.segment)
        accessibility()
    else:
        synthetic = ctx.population.car_sufficiency(ctx.population.cars_synthetic)
        accessibility()
        locate(location.work, "work", synthetic)
        car_ownership()
        locate(location.work, "work", ctx.segment)
        locate(location.school, "school", synthetic)
        locate(location.school, "school", ctx.segment)
    car_ownership()
    ctx.current_shadow_prices = True
