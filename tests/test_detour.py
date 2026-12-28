import numpy as np
import pytest

from simpletour import _forms
from simpletour import _keys as keys
from simpletour._engine import _detour, _rng


def random_case(n, n_zones, n_factors=2, n_sizes=3, seed=0):
    rng = np.random.default_rng(seed)
    factors = np.exp(-rng.exponential(10, (n_factors, n_zones, n_zones))).astype(np.float32)
    factors[rng.random(factors.shape) < 0.2] = 0
    factors[0, 0] = 0  # nothing reachable from zone 0 in the first factor row
    size = rng.lognormal(3, 2, (n_sizes, n_zones))
    size[rng.random(size.shape) < 0.2] = 0
    return {
        "chooser_keys": _rng.chooser_keys(3, keys.STOP_LOCATION, np.arange(n)),
        "origin": rng.integers(0, n_zones, n).astype(np.int32),
        "destination": rng.integers(0, n_zones, n).astype(np.int32),
        "factor_row": rng.integers(0, n_factors, n).astype(np.int32),
        "size_row": rng.integers(0, n_sizes, n).astype(np.int32),
        "factors": factors,
        "factors_t": np.ascontiguousarray(factors.transpose(0, 2, 1)),
        "size": size,
        "alt_keys": _rng.alt_keys(1000 + np.arange(n_zones)),
    }


def brute_force(c):
    f, o, d, q = c["factor_row"], c["origin"], c["destination"], c["size_row"]
    w = c["size"][q] * c["factors"][f, o].astype(float) * c["factors_t"][f, d].astype(float)
    with np.errstate(divide="ignore"):
        u = np.log(w) + _rng.gumbels(c["chooser_keys"], c["alt_keys"])
    return np.where(w.max(axis=1) > 0, u.argmax(axis=1), -1)


def test_stops_match_brute_force():
    for seed, n_zones in enumerate((2, 7, 60, 300)):
        case = random_case(3000, n_zones, seed=seed)
        choice = _detour.choose_stops(**case)
        np.testing.assert_array_equal(choice, brute_force(case))
        assert (choice == -1).any()


def test_stops_do_not_depend_on_threads():
    case = random_case(20_000, 100)
    got = []
    for threads in (1, 3, 0):
        _rng.set_num_threads(threads)
        got.append(_detour.choose_stops(**case))
    np.testing.assert_array_equal(got[0], got[1])
    np.testing.assert_array_equal(got[0], got[2])


FORMS = [
    -0.1,
    {"form": "log", "value": -1.5, "shift": 0.5},
    {"linear": -0.2, "log": 0.8},
    {"form": "box_cox", "power": 0.5, "value": -0.8},
    {"form": "box_cox", "power": 0, "value": -1.2},
    {"form": "spline", "knots": [2, 6, 10], "values": [-0.5, 0.1, -0.3, -0.05]},
    {"form": "bands", "edges": [2, 6], "values": [0.0, -1.0, -3.0]},
]


@pytest.mark.parametrize("value", FORMS)
def test_form_stops_match_brute_force(value):
    term = _forms.Term().parse(value, "test")
    case = random_case(3000, 60)
    o, d, q = case["origin"], case["destination"], case["size_row"]
    rng = np.random.default_rng(1)
    impedance = rng.exponential(5, (60, 60)).astype(np.float32)
    impedance[rng.random(impedance.shape) < 0.2] = np.inf
    walked = rng.uniform(-3, 0, 60)
    walked[::7] = -np.inf
    direct = rng.exponential(5, len(o))
    choice = _detour.choose_form_stops(
        case["chooser_keys"],
        o,
        d,
        direct,
        q,
        impedance,
        np.ascontiguousarray(impedance.T),
        walked,
        case["size"],
        case["alt_keys"],
        _forms.FORMS.index(term["form"]),
        np.hstack([*_forms.key(term)[1:], []]),
        _forms.coefficients(term),
    )

    detour = impedance[o].astype(float) + impedance.T[d] - direct[:, None]
    available = np.isfinite(detour)
    utility = _forms.evaluate(term, np.where(available, detour, 0).clip(0))
    zone = np.arange(60)
    utility += np.where(zone == o[:, None], walked, 0) + np.where(zone == d[:, None], walked, 0)
    w = np.where(available, case["size"][q] * np.exp(utility), 0)
    with np.errstate(divide="ignore"):
        u = np.log(w) + _rng.gumbels(case["chooser_keys"], case["alt_keys"])
    np.testing.assert_array_equal(choice, np.where(w.max(axis=1) > 0, u.argmax(axis=1), -1))
