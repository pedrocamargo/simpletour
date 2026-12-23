import numpy as np

from simpletour import _keys as keys
from simpletour._engine import _rng

MASK = 2**64 - 1
GAMMA = 0x9E3779B97F4A7C15


def mix64(z):
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def unmix64(z):
    z = ((z ^ (z >> 31) ^ (z >> 62)) * pow(0x94D049BB133111EB, -1, 2**64)) & MASK
    z = ((z ^ (z >> 27) ^ (z >> 54)) * pow(0xBF58476D1CE4E5B9, -1, 2**64)) & MASK
    return z ^ (z >> 30) ^ (z >> 60)


def make_keys(n):
    return _rng.chooser_keys(1, keys.TOUR_DESTINATION, np.arange(n))


def test_uniforms_are_uniform_on_the_open_interval():
    u = _rng.uniforms(make_keys(1000), _rng.alt_keys(np.arange(1000)))
    counts = np.histogram(u, bins=20, range=(0, 1))[0]
    assert np.abs(counts - u.size / 20).max() < 5 * np.sqrt(u.size / 20)
    # The two chooser keys that give the smallest and largest mixes against the alternative key 0
    ends = _rng.uniforms(np.array([0, unmix64(MASK)], np.uint64), np.zeros(1, np.uint64))
    assert 0 < ends.min() < 1e-15
    assert 1 - 1e-15 < ends.max() < 1


def test_chooser_keys_match_the_hash():
    def python_key(seed, step, a, b=0, c=0, d=0):
        h = mix64((d + GAMMA) & MASK)
        for part in (c, b, a, step, seed):
            h = mix64((part & MASK) ^ h)
        return h

    a, b, c = [5, 123_456_789_012, -1], [1, 2, 6], [1, 1, 2]
    got = _rng.chooser_keys(20261222, keys.STOP_LOCATION, a, b, c, 1)
    assert got.tolist() == [python_key(20261222, keys.STOP_LOCATION, *p, 1) for p in zip(a, b, c, strict=True)]
    assert _rng.chooser_keys(7, 1, a).tolist() == [python_key(7, 1, x) for x in a]
    assert _rng.alt_keys(a).tolist() == [mix64((x + GAMMA) & MASK) for x in a]
