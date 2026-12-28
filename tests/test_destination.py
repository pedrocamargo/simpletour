import numpy as np
import pytest

from simpletour._engine import _destination, _rng


def mix64(z):
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def gumbels(chooser_keys, alt_keys):
    """rng.hpp's Gumbel errors of every (chooser, alternative) pair"""
    u = ((mix64(chooser_keys[:, None] ^ alt_keys) >> np.uint64(12)).astype(np.float64) + 0.5) * 2.0**-52
    return -np.log(-np.log(u))


def random_case(n, n_zones, seed=0):
    rng = np.random.default_rng(seed)
    n_types, n_origins, n_rows, n_terms = 4, min(n_zones, 9), 11, 2
    origin = rng.choice(rng.choice(n_zones, n_origins, replace=False), n)
    kind = rng.integers(0, n_types, n)
    order, group_origin, group_type, offsets = _destination.group_choosers(origin, kind)
    base = rng.normal(0, 2, (n_types, n_zones))
    base[rng.random(base.shape) < 0.2] = -np.inf
    base[3] = -np.inf  # a type with no available zone
    logsums = rng.normal(0, 3, (n_rows, n_zones)).astype(np.float32)
    logsums[rng.random(logsums.shape) < 0.1] = -np.inf
    return {
        "group_origin": group_origin,
        "group_type": group_type,
        "group_ls_row": rng.integers(-1, n_rows, group_type.size).astype(np.int32),
        "offsets": offsets,
        "chooser_keys": rng.integers(0, 2**63, n, dtype=np.uint64)[order],
        "base": base,
        "logsums": logsums,
        "ls_coef": np.array([-0.6, 1.0, 0.0, 0.5]),
        "od_terms": rng.uniform(0, 30, (n_terms, n_zones, n_zones)).astype(np.float32),
        "od_coef": rng.uniform(-0.3, 0.0, (n_types, n_terms)),
        "intrazonal": rng.uniform(0, 2, n_types),
        "alt_keys": rng.integers(0, 2**63, n_zones, dtype=np.uint64),
    }


def utilities(c):
    """float64[G, Z]; a -inf logsum closes the zone whatever its coefficient"""
    rows = []
    for o, t, r in zip(c["group_origin"], c["group_type"], c["group_ls_row"], strict=True):
        v = c["base"][t].copy()
        if r >= 0:
            ls = c["logsums"][r].astype(float)
            v += c["ls_coef"][t] * np.where(np.isfinite(ls), ls, 0.0)
            v[~np.isfinite(ls)] = -np.inf
        v += c["od_coef"][t] @ c["od_terms"][:, o].astype(float)
        v[o] += c["intrazonal"][t]
        rows.append(v)
    return np.array(rows)


def brute_force(c):
    v = np.repeat(utilities(c), np.diff(c["offsets"]), axis=0)
    best = (v + gumbels(c["chooser_keys"], c["alt_keys"])).argmax(axis=1)
    return np.where(np.isfinite(v).any(axis=1), best, -1)


@pytest.mark.parametrize("n_zones", [1, 2, 7, 60, 500])
def test_choices_match_brute_force(n_zones):
    case = random_case(2000, n_zones, seed=n_zones)
    choices, _, expected, means = _destination.destination_choice(**case)
    np.testing.assert_array_equal(choices, brute_force(case))
    assert (choices == -1).any() and expected is None and means is None


def test_logsums_and_expected_values():
    case = random_case(3000, 40)
    row_of_type = np.array([1, 0, 1, 0])
    choices, logsums, expected, _ = _destination.destination_choice(
        **case, choose=False, expected_row_of_type=row_of_type, n_expected_rows=2
    )
    v = utilities(case)
    exp_v = np.exp(v)
    total = exp_v.sum(axis=1)
    with np.errstate(divide="ignore"):
        np.testing.assert_allclose(logsums, np.log(total), rtol=1e-12)
    want = np.zeros((2, 40))
    n_choosers = np.diff(case["offsets"])
    for g, t in enumerate(case["group_type"]):
        if total[g] > 0:
            want[row_of_type[t]] += n_choosers[g] * exp_v[g] / total[g]
    np.testing.assert_allclose(expected, want, rtol=1e-12)
    assert choices is None


def test_mean_logsums():
    case = random_case(3000, 40)
    rows = {"expected_row_of_type": [1, 0, 1, 0], "n_expected_rows": 2}
    *outputs, means = _destination.destination_choice(**case, **rows, mean_logsums=True)
    *without, none = _destination.destination_choice(**case, **rows)
    assert none is None
    for a, b in zip(outputs, without, strict=True):  # the other outputs don't change
        assert a.tobytes() == b.tobytes()
    w = np.exp(utilities(case))
    total = w.sum(axis=1)
    logsums = case["logsums"][case["group_ls_row"]].astype(float)
    with np.errstate(invalid="ignore"):  # -inf logsums of unavailable zones, and groups without a zone
        want = np.where(w > 0, w * logsums, 0.0).sum(axis=1) / total
    want[case["group_ls_row"] < 0] = np.nan
    want[total == 0] = -np.inf
    np.testing.assert_allclose(means, want, rtol=1e-12, atol=1e-12)
    assert np.isnan(means).any() and np.isneginf(means).any()


def test_results_do_not_depend_on_threads():
    case = random_case(20_000, 300)
    # more groups than expected-value blocks
    origin, kind = np.repeat(np.arange(300), 4), np.tile(np.arange(4), 300)
    case["group_origin"], case["group_type"] = origin.astype(np.int32), kind.astype(np.int32)
    case["group_ls_row"] = (np.arange(1200) % 11).astype(np.int32)
    case["offsets"] = np.linspace(0, 20_000, 1201).astype(np.int64)
    got = []
    for threads in (1, 2, 5, 0):
        _rng.set_num_threads(threads)
        got.append(
            _destination.destination_choice(
                **case, expected_row_of_type=[0, 1, 2, 0], n_expected_rows=3, mean_logsums=True
            )
        )
    for other in got[1:]:
        for a, b in zip(got[0], other, strict=True):
            assert a.tobytes() == b.tobytes()


def test_a_better_zone_only_gains_choosers():
    case = random_case(20_000, 50, seed=3)
    before = _destination.destination_choice(**case)[0]
    case["base"][:, 17] += 0.5
    after = _destination.destination_choice(**case)[0]
    moved = before != after
    assert moved.any() and (after[moved] == 17).all()


def test_district_terms_are_as_their_od_terms():
    case = random_case(3000, 40)
    district = np.random.default_rng(1).integers(0, 3, 40).astype(np.int32)
    tables = np.random.default_rng(2).uniform(-1, 1, (2, 3, 3)).astype(np.float32)
    coefficients = np.random.default_rng(3).uniform(0, 2, (4, 2))
    coefficients[1, 0] = 0.0
    od = np.concatenate([case["od_terms"], tables[:, district][:, :, district]])
    od_coef = np.column_stack([case["od_coef"], coefficients])
    dense = _destination.destination_choice(**case | {"od_terms": od, "od_coef": od_coef})
    looked_up = _destination.destination_choice(**case | {"od_coef": od_coef}, district=district, district_terms=tables)
    for a, b in zip(dense[:2], looked_up[:2], strict=True):
        assert a.tobytes() == b.tobytes()
