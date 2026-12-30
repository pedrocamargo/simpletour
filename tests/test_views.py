import re
import shutil
import subprocess
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from region import MODES
from test_checks import city
from test_settings import TWO_TYPES, edit

import simpletour
from simpletour import choice_tree, departure_shares, departure_terms, distance_decay, model_diagram, values_of_time


@pytest.fixture
def city_settings(region, tmp_path):
    """The settings file of the medium city"""
    return city(shutil.copytree(region.parent, tmp_path / "region"))


def test_views_and_checks_import_without_the_engine():
    # as on the Explore page, whose bundle of the package leaves out the compiled engine and replaces __init__
    code = (
        "import sys, types; package = types.ModuleType('simpletour'); package.__path__ = [sys.argv[1]]; "
        "sys.modules.update({'simpletour': package, 'simpletour._engine': None}); "
        "import simpletour._checks, simpletour._views"
    )
    subprocess.run([sys.executable, "-c", code, str(Path(simpletour.__file__).parent)], check=True)


def tree_of(chart):
    """The labels of the children of each node of a Mermaid flowchart, by the node's label, in the order of the edges"""
    labels, edges = {}, []
    for line in chart.splitlines()[1:]:
        ids = []
        for node in line.split(" --> "):
            found = re.fullmatch(r'\s*(\w+)(?:\(\("(.*)"\)\)|\["(.*)"\]|\{\{"(.*)"\}\})?', node)
            assert found, node
            name, *label = filter(None, found.groups())  # the id, and the label where the node has one
            ids.append(name)
            if label:
                labels[name] = label[0]
        edges += pairwise(ids)
    children = {}
    for parent, child in edges:
        children.setdefault(labels[parent], []).append(labels[child])
    return children


def test_choice_tree_draws_the_nests_modes_and_scales(region):
    tree = choice_tree(region, "work")
    assert tree.splitlines()[0] == "flowchart TD"
    labels = ("car nest<br/>scale 0.8", "transit nest<br/>scale 0.7", "active nest<br/>scale 0.8", "time scale 0.5")
    assert all(label in tree for label in labels)
    assert all(f'["{mode}"]' in tree for mode in MODES)
    assert "candidate lots<br/>lot scale 0.4" in tree and "drop-off points a leg<br/>lot scale 0.4" in tree


def test_choice_tree_is_the_declared_tree(city_settings):
    tree = tree_of(choice_tree(city_settings, "work"))
    car, transit, active = "car nest<br/>scale 0.6", "transit nest<br/>scale 0.8", "active nest<br/>scale 0.9"
    rail_based, rail_access = "rail_based nest<br/>scale 0.7", "rail_access nest<br/>scale 0.6"
    assert tree["work tours"] == [car, transit, active]
    assert tree[car] == ["car_driver", "car_passenger"]
    assert tree[transit] == ["bus", rail_based]  # the modes of a nest, then its nests
    assert tree[rail_based] == ["light_rail", "rail", rail_access]
    assert tree[rail_access] == ["park_and_ride", "kiss_and_ride", "bike_and_ride"]
    assert tree[active] == ["walk", "bike", "ebike"]
    time = "36 period pairs, 300 hour pairs<br/>time scale 0.4"
    assert all(tree[mode] == [time] for mode in ("car_driver", "bus", "park_and_ride", "ebike"))
    lots = ["5 candidate lots", "3 drop-off points a leg", "3 candidate lots"]  # of the three station-access modes
    assert tree[time] == [f"{lot}<br/>lot scale 0.3" for lot in lots]

    edit(city_settings, ["modes", "walk", "nest"], "root")
    assert tree_of(choice_tree(city_settings, "work"))["work tours"] == ["walk", car, transit, active]


def test_model_diagram_names_every_step_and_links_nodes(region):
    diagram = model_diagram(region, links={"car_ownership": "car-ownership.html", "skims": "../skims.html"})
    files = ("work_location", "school_location", "car_ownership", "tour_frequency", "tour_destination", "stops")
    assert all(f"{name}.yml" in diagram for name in (*files, "departure_mode"))
    assert "4 besides the zones<br/>3 pnr, 4 knr" in diagram  # the stations of each station-access mode
    assert "road, transit, walk and bike" in diagram
    assert 'click car_ownership href "car-ownership.html"' in diagram and 'click skims href "../skims.html"' in diagram
    with pytest.raises(ValueError, match="no nodes named stations"):
        model_diagram(region, links={"stations": "x.html"})


def test_model_diagram_of_the_medium_city(city_settings):
    diagram = model_diagram(city_settings)
    assert "6 purposes, 11 modes, 8 periods" in diagram
    assert "4 besides the zones<br/>3 park and ride, 4 kiss and ride, 4 bike and ride" in diagram
    assert "road, transit (bus, light rail, rail), walk and bike" in diagram


def test_departure_terms_combines_the_hourly_terms(region):
    surface = departure_terms(region, "work")
    assert surface.shape == (24, 24) and surface.index[0] == "03:00"
    assert surface.iloc[4, 13] == pytest.approx(0.335 + 0.0 + 0.25)  # out_hour[4] + ret_hour[13] + duration[9]
    assert np.isnan(surface.iloc[13, 4])
    shares = departure_shares(region, "work", person_type="full_time_worker")
    assert np.nansum(shares.to_numpy()) == pytest.approx(1.0)


def test_departure_terms_of_a_segment(region, tmp_path):
    folder = shutil.copytree(region.parent, tmp_path / "region")
    by = {"by": "car_sufficiency", "file": "segments.csv"}
    edit(folder / "coefficients" / "departure_mode.yml", ["segment_departure"], by)
    rows = "purpose,segment,term,hour,value\nwork,2,out_hour,4,1.0\n"
    (folder / "coefficients" / "segments.csv").write_text(rows)
    path = folder / "settings.yml"
    own, shifted = (departure_terms(path, "work", segment=segment) for segment in (None, 2))
    assert shifted.iloc[4, 13] - own.iloc[4, 13] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="unknown segment 3"):
        departure_shares(path, "work", segment=3)


def test_departure_terms_of_a_person_type_of_the_model(region, tmp_path):
    folder = shutil.copytree(region.parent, tmp_path / "region")
    edit(folder / "settings.yml", ["population", "person_types"], TWO_TYPES)
    edit(folder / "coefficients" / "departure_mode.yml", ["person_type_departure"], "shifts.csv")
    shifts = "purpose,person_type,term,hour,value\nwork,child,out_hour,4,1.0\nwork,retired,out_hour,4,9.0\n"
    (folder / "coefficients" / "shifts.csv").write_text(shifts)  # retired: a known type that the model doesn't have
    adult, child = (departure_terms(folder / "settings.yml", "work", person_type=t) for t in ("adult", "child"))
    assert child.iloc[4, 13] - adult.iloc[4, 13] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="unknown person type 'retired'; the settings have adult, child"):
        departure_terms(folder / "settings.yml", "work", person_type="retired")


def test_departure_terms_of_a_mode_add_its_shifts(region, tmp_path):
    folder = shutil.copytree(region.parent, tmp_path / "region")
    edit(folder / "coefficients" / "departure_mode.yml", ["mode_departure"], "modes.csv")
    rows = "purpose,mode,term,hour,value\nwork,bike,out_hour,4,1.0\n"
    (folder / "coefficients" / "modes.csv").write_text(rows)
    settings = folder / "settings.yml"
    difference = departure_terms(settings, "work", mode="bike") - departure_terms(settings, "work")
    assert difference.iloc[4, 13] == pytest.approx(1.0) and difference.iloc[5, 13] == pytest.approx(0.0)
    shares = departure_shares(settings, "work", mode="bike")
    assert shares.iloc[4, 13] > departure_shares(settings, "work").iloc[4, 13]
    with pytest.raises(ValueError, match="unknown mode 'ferry'"):
        departure_terms(settings, "work", mode="ferry")


def test_values_of_time_of_a_log_cost_alone_are_at_a_payment_of_0(region, tmp_path):
    folder = shutil.copytree(region.parent, tmp_path / "region")
    path = folder / "coefficients" / "departure_mode.yml"
    edit(path, ["utility", "all", "cost"], 0.0)
    edit(path, ["utility", "all", "log_cost"], -0.4)
    values = values_of_time(folder / "settings.yml")
    assert values.loc["shopping", "car_time"] == pytest.approx(60 * 0.030 / 0.4)
    # Below a minimum distance above the reference, without a distance too
    for key, value in {"cost_distance_elasticity": 0.5, "cost_distance_reference": 10.0}.items():
        edit(path, ["utility", "all", key], value)
    edit(path, ["utility", "all", "cost_distance_minimum"], 40.0)
    values = values_of_time(folder / "settings.yml")
    assert values.loc["shopping", "car_time"] == pytest.approx(60 * 0.030 / 0.4 * 2)
    grid = values_of_time(folder / "settings.yml", cost=np.array([[0.0], [1.0]]), distance=[40.0, 160.0])
    assert grid.loc["shopping", "car_time"].tolist() == pytest.approx([9.0, 18.0, 18.0, 36.0])


def test_values_of_time_divide_each_time_term_by_cost(region):
    values = values_of_time(region)
    assert values.loc["work", "car_time"] == pytest.approx(60 * 0.030 / 0.18)
    assert values.loc["shopping", "car_time"] == pytest.approx(60 * 0.030 / 0.25)
    assert values.loc["work", "transit_boarding_minutes"] == pytest.approx(0.30 / 0.025)


def test_values_of_time_by_income_band(region, tmp_path):
    folder = shutil.copytree(region.parent, tmp_path / "region")
    edit(folder / "settings.yml", ["population", "income_bands"], [52_000, 104_000])
    path = folder / "coefficients" / "departure_mode.yml"
    edit(path, ["utility", "all", "cost"], [-0.3, -0.2, -0.1])
    values = values_of_time(folder / "settings.yml")
    assert values.index.names == ["purpose", "income_band"] and values.loc["shopping"].index.tolist() == [1, 2, 3]
    assert values.loc["shopping", "car_time"].tolist() == pytest.approx([60 * 0.030 / c for c in (0.3, 0.2, 0.1)])
    assert values.loc["work", "car_time"].tolist() == pytest.approx([60 * 0.030 / 0.18] * 3)  # work's one cost
    assert values.loc["shopping", "transit_boarding_minutes"].tolist() == pytest.approx([0.30 / 0.025] * 3)
    edit(path, ["utility", "all", "cost"], [-0.25] * 3)  # the same in every band: one band
    assert values_of_time(folder / "settings.yml").index.names == ["purpose"]


def test_values_of_time_at_a_cost_distance_and_income(region, tmp_path):
    folder = shutil.copytree(region.parent, tmp_path / "region")
    path = folder / "coefficients" / "departure_mode.yml"
    utility = {"log_cost": -0.5, "cost_distance_elasticity": 0.3, "cost_distance_reference": 10.0}
    utility |= {"cost_income_elasticity": 0.5, "income_reference": 50_000}
    for key, value in utility.items():
        edit(path, ["utility", "all", key], value)
    settings = folder / "settings.yml"
    at_references = values_of_time(settings)  # a payment of 0: over beta + lambda
    assert at_references.loc["shopping", "car_time"] == pytest.approx(60 * 0.030 / 0.75)

    at = values_of_time(settings, cost=4.0, distance=20.0, income=200_000)
    value = 60 * 0.030 / (0.25 + 0.5 / 5) * 2**0.3 * 4**0.5  # of the linear values: over beta + lambda / (1 + cost)
    assert at.index.name == "purpose" and at.loc["shopping", "car_time"] == pytest.approx(value)

    curve = values_of_time(settings, distance=[5.0, 10.0, 20.0], income=50_000)
    assert curve.index.names == ["purpose", "distance"]
    reference = at_references.loc["shopping", "car_time"]
    assert curve.loc["shopping", "car_time"].tolist() == pytest.approx([reference * 2**e for e in (-0.3, 0.0, 0.3)])
    points = values_of_time(settings, cost=[0.0, 4.0], income=[50_000, 100_000])
    assert points.index.names == ["purpose", "cost", "income"]
    assert points.loc["shopping", "car_time"].tolist() == pytest.approx([60 * 0.030 / 0.75, 60 * 0.030 / 0.35 * 2**0.5])


def test_distance_decay_of_each_destination_choice(region):
    decay = distance_decay(region, [0.0, 10.0])
    assert {"work", "primary", "shopping"} <= set(decay.columns)
    assert decay.loc[0.0].eq(1.0).all()
    assert decay.loc[10.0, "work"] == pytest.approx(np.exp(-0.04 * 10 - 0.45 * np.log(11)))


def test_distance_decay_of_a_form(region, tmp_path):
    folder = shutil.copytree(region.parent, tmp_path / "region")
    bands = {"form": "bands", "edges": [5.0], "values": [0.5, -0.5]}  # whose utility is not 0 at 0 km
    edit(folder / "coefficients" / "tour_destination.yml", ["shopping", "distance"], bands)
    decay = distance_decay(folder / region.name, [0.0, 10.0])
    assert decay["shopping"].tolist() == pytest.approx([1.0, np.exp(-1.0)])
