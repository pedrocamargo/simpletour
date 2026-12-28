import numpy as np
import pytest
from region import SyntheticSupply, make_region, price_parking, set_skims

from simpletour import DemandModel, _scenarios, compare
from simpletour._steps import parking

ARRAYS = ("_road", "_road_zs", "_road_sz", "_transit", "_transit_zs", "_transit_sz", "_active")


def test_a_model_compared_with_itself_has_no_change(demand_model, tmp_path):
    demand_model.run()
    demand_model.write_outputs(tmp_path, summary=True)
    for scenario in (demand_model, tmp_path / "summary.parquet"):
        table = compare(demand_model, scenario, by=("purpose", "mode", "period"))
        assert table["trips_base"].sum() == len(demand_model.trips)
        assert not table.filter(like="_change").to_numpy().any()


def test_elasticities_have_the_right_sign_and_leave_the_model_as_it_was(demand_model, region):
    twin = DemandModel(region)
    set_skims(twin, SyntheticSupply(region.parent))
    demand_model.run()
    twin.run()
    ctx = demand_model._context
    skims = [getattr(demand_model.skims, name).copy() for name in ARRAYS]
    lot_prices = ctx.stations.shadow_price.copy()

    result = demand_model.elasticities()
    demand_model.elasticities(tests=["car_time"], long_term=True)

    assert set(result["test"]) == set(_scenarios.TESTS)
    trips = result[result["measure"] == "trips"].set_index(["test", "mode"])
    for test in ("car_time", "car_cost"):
        assert trips.loc[(test, "car_driver"), "elasticity"] < 0
    for test in ("transit_fare", "transit_time", "transit_wait"):
        transit = trips.loc[test].loc[["walk_transit", "pnr", "knr"]]
        assert transit["scenario"].sum() < transit["base"].sum()
    for name, before in zip(ARRAYS, skims, strict=True):
        np.testing.assert_array_equal(getattr(demand_model.skims, name), before)
    np.testing.assert_array_equal(ctx.stations.shadow_price, lot_prices)
    demand_model.run()
    twin.run()
    assert demand_model.tours.equals(twin.tours)
    assert demand_model.trips.equals(twin.trips)


def test_short_run_elasticities_need_the_long_term_decisions(demand_model):
    with pytest.raises(ValueError, match="needs the long-term decisions"):
        demand_model.elasticities()


def test_a_fare_test_changes_no_tour_of_a_person_without_transit(demand_model):
    # Homes without transit: none from or to them on foot, and no car time between them and the stations
    cut = np.arange(0, len(demand_model.zone_ids), 4)
    skims = demand_model.skims
    skims._transit[:, :, cut] = 0
    skims._transit[:, :, :, cut] = 0
    skims._transit_zs[:, :, cut] = 0
    skims._transit_sz[:, :, :, cut] = 0
    skims._road_zs[:, 0, cut] = np.inf
    skims._road_sz[:, 0, :, cut] = np.inf
    demand_model.run()
    before = demand_model.tours
    with _scenarios._changed(demand_model._context, "transit_fare", 2.0):
        demand_model.run_short_term()
        after = demand_model.tours
    homes = demand_model.zone_ids[cut]
    without = [tours[np.isin(tours["origin_id"], homes)].reset_index(drop=True) for tours in (before, after)]
    assert len(without[0])
    assert without[0].equals(without[1])
    assert not before.equals(after)


def test_the_parking_test_scales_the_rate_and_cap_and_the_summary_has_what_the_tours_pay(tmp_path):
    settings = make_region(tmp_path, n_zones=60, n_persons=6_000, n_stations=4, seed=7)
    price_parking(tmp_path)  # an hourly rate and a cap only
    model = DemandModel(settings)
    set_skims(model, SyntheticSupply(tmp_path))
    model.run()
    ctx = model._context
    total = parking.paid(ctx, ctx.tours).sum()
    assert total > 0
    np.testing.assert_allclose(model.summary()["parking_paid"].sum(), total)
    names = ("parking_cost", "parking_rate", "parking_cap")
    before = [ctx.landuse.column(name).copy() for name in names]

    result = model.elasticities(tests=["parking_cost"])

    tours = result[result["measure"] == "tours"].set_index("mode")
    assert tours.loc["car_driver", "elasticity"] < 0
    for name, column in zip(names, before, strict=True):
        np.testing.assert_array_equal(ctx.landuse.column(name), column)
