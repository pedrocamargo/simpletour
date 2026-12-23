"""The nested logit of departure time and mode, drawn from a model's files as a Mermaid flowchart."""

from __future__ import annotations

from pathlib import Path

from simpletour import _terms as terms
from simpletour._data.landuse import LandUse
from simpletour._data.settings import load_coefficients, load_settings


class Mermaid(str):
    """Mermaid text, which Jupyter shows as the diagram"""

    __slots__ = ()

    def _repr_markdown_(self) -> str:
        return f"```mermaid\n{self}\n```"


def choice_tree(settings_path: str | Path, purpose: str) -> Mermaid:
    """The nested logit tree of departure time and mode of one purpose, as a Mermaid flowchart

    Reads the settings file, its land use and coefficient files, but not the population. Under the root are the nests
    with their scales (`nest_scale`), under each nest its enabled modes, and under each mode its period pairs and hour
    pairs with the time scale (`time_scale`); park-and-ride and kiss-and-ride end in their candidate lots and drop-off
    points with the lot scale (`lot_scale`). A nest with scale 1 adds no correlation between its modes.

    Parameters
    ----------
    settings_path : str or Path
        The model's settings file.
    purpose : str
        A tour purpose of the settings.

    Returns
    -------
    Mermaid
        The flowchart's text: a `str` that Jupyter draws, and that Quarto, GitHub and many editors draw in a `mermaid`
        code block.
    """
    settings = load_settings(settings_path)
    if purpose not in settings.purposes:
        raise ValueError(f"unknown purpose {purpose!r}; the settings have {', '.join(settings.purposes)}")
    scales = load_coefficients(settings, LandUse.read(settings.landuse_path)).departure_mode
    r = settings.purposes.index(purpose)
    hours = len(settings.hour_period)
    time = f"{len(settings.pairs)} period pairs, {hours * (hours + 1) // 2} hour pairs"
    time += f"<br/>time scale {scales.time_scale[r]:g}"
    lots = {
        "pnr": f"{settings.pnr_candidates} candidate lots<br/>lot scale {scales.lot_scale[r]:g}",
        "knr": f"{settings.knr_candidates} drop-off points a leg<br/>lot scale {scales.lot_scale[r]:g}",
    }
    lines = ["flowchart TD", f'  root(("{purpose} tours"))']
    for n, nest in enumerate(terms.NESTS):
        modes = [m for m, k in zip(terms.MODES, terms.MODE_NEST, strict=True) if k == n and m in settings.modes]
        if modes:
            lines.append(f'  root --> {nest}["{nest} nest<br/>scale {scales.nest_scale[r, n]:g}"]')
        for mode in modes:
            lines.append(f'  {nest} --> {mode}["{mode}"] --> {mode}_time["{time}"]')
            if mode in lots:
                lines.append(f'  {mode}_time --> {mode}_lots{{{{"{lots[mode]}"}}}}')
    return Mermaid("\n".join(lines))
