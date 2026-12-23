import numpy as np
import pytest
from region import assert_shares

from simpletour import _keys as keys
from simpletour._engine import _choice, _rng

N = 200_000

# (V, parent, scale): leaves then nodes in `parent`, -1 the root
TWO_LEVEL = ([0.2, 0.5, -0.3, 0.4, 0.0], [0, 0, 1, 1, -1, -1, -1], [0.5, 0.7])
THREE_LEVEL = ([0.1, 0.6, -0.2, 0.3, 0.0, 0.4], [1, 1, 0, 2, 2, -1, -1, 0, -1], [0.8, 0.4, 0.5])


def choosers(n=N):
    return _rng.chooser_keys(11, keys.DEPARTURE_MODE, np.arange(n))


def node_keys(m):
    return _rng.alt_keys(keys.NODE_BASE + np.arange(m))


def analytic_nl(V, parent, scale):
    """Nested logit probabilities, node by node"""
    n_leaves = len(V)
    lam = [*scale, 1.0]  # the root last, so that parent -1 indexes it
    children = [[c for c, p in enumerate(parent) if p % len(lam) == m] for m in range(len(lam))]
    value = [*V, *([0.0] * len(scale))]
    for m in range(len(scale) - 1, -1, -1):
        value[n_leaves + m] = lam[m] * np.log(sum(np.exp(value[c] / lam[m]) for c in children[m]))
    logsum = np.log(sum(np.exp(value[c]) for c in children[-1]))
    prob = np.zeros(len(value))

    def split(m, p):
        inclusive = logsum if m == len(scale) else value[n_leaves + m] / lam[m]
        for c in children[m]:
            prob[c] = p * np.exp(value[c] / lam[m] - inclusive)
            if c >= n_leaves and prob[c] > 0:
                split(c - n_leaves, prob[c])

    split(len(scale), 1.0)
    return prob[:n_leaves]


def test_mnl_matches_softmax_with_availability():
    v = np.array([0.0, 0.5, 1.0, -0.3, 0.2, -np.inf])
    avail = np.array([True, True, False, True, True, True])
    p = np.where(avail, np.exp(v), 0)
    choice = _choice.mnl_choose(np.tile(v, (N, 1)), choosers(), _rng.alt_keys(np.arange(6)), np.tile(avail, (N, 1)))
    assert choice.dtype == np.int32
    assert_shares(np.bincount(choice, minlength=6), p / p.sum())


def test_nothing_available():
    ck, ak = choosers(2), _rng.alt_keys(np.arange(3))
    v = np.array([[-np.inf] * 3, [0.0] * 3])
    avail = np.array([[True] * 3, [False] * 3])
    assert _choice.mnl_choose(v, ck, ak, avail).tolist() == [-1, -1]
    assert _choice.nl_choose(v, ck, ak, [0, 0, -1, -1], [0.5], node_keys(1), avail).tolist() == [-1, -1]


@pytest.mark.parametrize("tree", [TWO_LEVEL, THREE_LEVEL])
@pytest.mark.parametrize("closed", [[], [0, 1]])  # none, or every leaf of one node
def test_nested_logit_matches_analytic(tree, closed):
    V, parent, scale = tree
    v = np.array(V)
    v[closed] = -np.inf
    with np.errstate(divide="ignore"):
        prob = analytic_nl(v, parent, scale)
    rows = np.tile(v, (N, 1))
    choice = _choice.nl_choose(rows, choosers(), _rng.alt_keys(np.arange(len(V))), parent, scale, node_keys(len(scale)))
    assert_shares(np.bincount(choice, minlength=len(prob)), prob)


def test_improving_a_leaf_only_attracts_choosers_to_it():
    V, parent, scale = THREE_LEVEL
    args = choosers(), _rng.alt_keys(np.arange(len(V))), parent, scale, node_keys(len(scale))
    before = _choice.nl_choose(np.tile(V, (N, 1)), *args)
    for leaf in range(len(V)):
        v = np.array(V)
        v[leaf] += 0.5
        after = _choice.nl_choose(np.tile(v, (N, 1)), *args)
        moved = after != before
        assert moved.any()
        assert np.all(after[moved] == leaf)
