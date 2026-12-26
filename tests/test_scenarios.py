import numpy as np
from region import SyntheticSupply, set_skims

from simpletour import DemandModel, _scenarios, compare, elasticities

ARRAYS = ("road", "road_zs", "road_sz", "transit", "transit_zs", "transit_sz", "active")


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

    result = elasticities(demand_model)
    elasticities(demand_model, tests=["car_time"], long_term=True)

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


def test_a_fare_test_changes_no_tour_of_a_person_without_transit(demand_model):
    # Homes without transit: none from or to them on foot, and no car time between them and the stations
    cut = np.arange(0, len(demand_model.zone_ids), 4)
    skims = demand_model.skims
    skims.transit[:, :, cut] = 0
    skims.transit[:, :, :, cut] = 0
    skims.transit_zs[:, :, cut] = 0
    skims.transit_sz[:, :, :, cut] = 0
    skims.road_zs[:, 0, cut] = np.inf
    skims.road_sz[:, 0, :, cut] = np.inf
    demand_model.run()
    before = demand_model.tours
    with _scenarios._changed(demand_model._context, "transit_fare", 2.0):
        demand_model.short_term_decisions()
        after = demand_model.tours
    without = [tours[np.isin(tours["origin"], cut)].reset_index(drop=True) for tours in (before, after)]
    assert len(without[0])
    assert without[0].equals(without[1])
    assert not before.equals(after)
