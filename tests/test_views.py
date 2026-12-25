import shutil

import numpy as np
import pytest
from test_settings import TWO_TYPES, edit

from simpletour import MODES, choice_tree, departure_surface, distance_decay, model_diagram, values_of_time


def test_choice_tree_draws_the_nests_modes_and_scales(region):
    tree = choice_tree(region, "work")
    assert tree.splitlines()[0] == "flowchart TD"
    labels = ("car nest<br/>scale 0.8", "transit nest<br/>scale 0.7", "active nest<br/>scale 0.8", "time scale 0.5")
    assert all(label in tree for label in labels)
    assert all(f'["{mode}"]' in tree for mode in MODES)
    assert "candidate lots<br/>lot scale 0.4" in tree and "drop-off points a leg<br/>lot scale 0.4" in tree


def test_model_diagram_names_every_step_and_links_nodes(region):
    diagram = model_diagram(region, {"car_ownership": "car-ownership.html", "skims": "../skims.html"})
    files = ("work_location", "school_location", "car_ownership", "tour_frequency", "tour_destination", "detours")
    assert all(f"{name}.yml" in diagram for name in (*files, "departure_mode"))
    assert "4 besides the zones<br/>3 park and ride, 4 kiss and ride" in diagram
    assert "transit, walk and bike" in diagram
    assert 'click car_ownership href "car-ownership.html"' in diagram and 'click skims href "../skims.html"' in diagram
    with pytest.raises(ValueError, match="no nodes named stations"):
        model_diagram(region, {"stations": "x.html"})


def test_departure_surface_combines_the_hourly_terms(region):
    surface = departure_surface(region, "work")
    assert surface.shape == (24, 24) and surface.index[0] == "03:00"
    assert surface.iloc[4, 13] == pytest.approx(0.335 + 0.0 + 0.25)  # out_hour[4] + ret_hour[13] + duration[9]
    assert np.isnan(surface.iloc[13, 4])
    shares = departure_surface(region, "work", person_type="full_time_worker", shares=True)
    assert np.nansum(shares.to_numpy()) == pytest.approx(1.0)


def test_departure_surface_of_a_person_type_of_the_model(region, tmp_path):
    folder = shutil.copytree(region.parent, tmp_path / "region")
    edit(folder / "settings.yml", ["population", "person_types"], TWO_TYPES)
    edit(folder / "coefficients" / "departure_mode.yml", ["person_type_departure"], "shifts.csv")
    shifts = "purpose,person_type,term,hour,value\nwork,child,out_hour,4,1.0\nwork,retired,out_hour,4,9.0\n"
    (folder / "coefficients" / "shifts.csv").write_text(shifts)  # retired: a known type that the model doesn't have
    adult, child = (departure_surface(folder / "settings.yml", "work", person_type=t) for t in ("adult", "child"))
    assert child.iloc[4, 13] - adult.iloc[4, 13] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="unknown person type 'retired'; the settings have adult, child"):
        departure_surface(folder / "settings.yml", "work", person_type="retired")


def test_values_of_time_divide_each_time_term_by_cost(region):
    values = values_of_time(region)
    assert values.loc["work", "car_time"] == pytest.approx(60 * 0.030 / 0.18)
    assert values.loc["shopping", "car_time"] == pytest.approx(60 * 0.030 / 0.25)
    assert values.loc["work", "transit_boarding_minutes"] == pytest.approx(0.30 / 0.025)


def test_distance_decay_of_each_destination_choice(region):
    decay = distance_decay(region, [0.0, 10.0])
    assert {"work", "primary", "shopping"} <= set(decay.columns)
    assert decay.loc[0.0].eq(1.0).all()
    assert decay.loc[10.0, "work"] == pytest.approx(np.exp(-0.04 * 10 - 0.45 * np.log(11)))
