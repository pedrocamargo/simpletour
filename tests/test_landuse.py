import numpy as np
import pytest

from simpletour._data.landuse import LandUse


def read(tmp_path, text):
    (tmp_path / "landuse.csv").write_text(text)
    return LandUse.read(tmp_path / "landuse.csv")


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
