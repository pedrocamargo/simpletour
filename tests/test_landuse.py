import sqlite3

import numpy as np
import pytest

from simpletour._data.landuse import LandUse, Source


def read(tmp_path, text):
    (tmp_path / "landuse.csv").write_text(text)
    return LandUse.read([Source(tmp_path / "landuse.csv")])


def test_zones_are_sorted_and_indexed(tmp_path):
    landuse = read(tmp_path, "zone_id,name,households,emp_retail\n30,c,3,0\n10,a,1,4\n20,b,2,5\n")
    assert landuse.zone_ids.tolist() == [10, 20, 30]
    assert set(landuse.columns) == {"households", "emp_retail"}
    index = landuse.index(np.array([30, 10, 10]))
    assert index.tolist() == [2, 0, 0] and index.dtype == np.int32
    assert landuse.size({"households": 2.0, "emp_retail": 1.0}).tolist() == [6.0, 9.0, 6.0]
    with pytest.raises(ValueError, match="unknown zone ids"):
        landuse.index(np.array([15]))


def test_bad_table(tmp_path):
    with pytest.raises(ValueError, match="duplicated zone_id"):
        read(tmp_path, "zone_id,households\n1,1\n1,2\n")


def test_sources_join_on_zone_id(tmp_path):
    with sqlite3.connect(tmp_path / "project.sqlite") as connection:
        connection.execute("CREATE TABLE zones (zone_id INTEGER, name TEXT, geometry BLOB, emp_retail REAL)")
        connection.executemany("INSERT INTO zones VALUES (?, ?, ?, ?)", [(20, "b", b"\0", 5.0), (10, "a", b"\0", 4.0)])
    (tmp_path / "extra.csv").write_text("zone_id,households\n10,1\n20,2\n")
    database = Source(tmp_path / "project.sqlite", "zones")
    landuse = LandUse.read([database, Source(tmp_path / "extra.csv")])
    assert landuse.zone_ids.tolist() == [10, 20]
    assert {name: values.tolist() for name, values in landuse.columns.items()} == {
        "emp_retail": [4.0, 5.0],
        "households": [1.0, 2.0],
    }
    assert landuse.origin == {"emp_retail": "project.sqlite:zones", "households": "extra.csv"}
    (tmp_path / "twice.csv").write_text("zone_id,emp_retail\n10,1\n20,2\n")
    with pytest.raises(ValueError, match="'emp_retail' is also in project.sqlite:zones"):
        LandUse.read([database, Source(tmp_path / "twice.csv")])
    (tmp_path / "fewer.csv").write_text("zone_id,households\n10,1\n")
    with pytest.raises(ValueError, match="zone_id differ"):
        LandUse.read([database, Source(tmp_path / "fewer.csv")])
    with pytest.raises(ValueError, match="no table 'zone'"):
        LandUse.read([Source(tmp_path / "project.sqlite", "zone")])
