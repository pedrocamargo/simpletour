# distutils: language = c++
# cython: language_level=3, boundscheck=False, wraparound=False
"""Keyed draws (rng.hpp) and the OpenMP thread count of the engine kernels."""

import numpy as np

from cython.parallel import prange
from libc.stdint cimport int64_t, uint64_t
from openmp cimport omp_get_max_threads, omp_get_num_procs, omp_set_num_threads

cdef extern from "rng.hpp" namespace "simpletour" nogil:
    uint64_t chooser_key(uint64_t seed, uint64_t step, uint64_t a, uint64_t b, uint64_t c, uint64_t d)
    uint64_t alt_key(int64_t alt_id)
    double uniform(uint64_t chooser, uint64_t alt)
    double gumbel(uint64_t chooser, uint64_t alt)

ctypedef double (*draw_t)(uint64_t, uint64_t) noexcept nogil


def set_num_threads(int n):
    """Set the number of threads of the engine kernels; 0 = all cores"""
    omp_set_num_threads(n if n > 0 else omp_get_num_procs())


def get_num_threads() -> int:
    """Number of threads of the engine kernels"""
    return omp_get_max_threads()


def chooser_keys(uint64_t seed, uint64_t step, a, b=None, c=None, d=None):
    """Keys of n choosers from the seed, the step and up to four parts of each chooser's identity

    Parameters
    ----------
    seed : int
    step : int
        Step id from `keys`
    a, b, c, d : int64 arrays of length n
        Absent parts are 0

    Returns
    -------
    uint64[n]
    """
    cdef Py_ssize_t i, k, n = len(a)
    cdef const int64_t* parts[4]
    cdef const int64_t[::1] values
    keep = []  # the arrays behind the pointers
    for k, part in enumerate((a, b, c, d)):
        parts[k] = NULL
        if part is not None:
            values = np.ascontiguousarray(np.broadcast_to(part, n), np.int64)
            keep.append(values)
            parts[k] = &values[0]
    out = np.empty(n, np.uint64)
    cdef uint64_t[::1] key = out
    for i in prange(n, nogil=True):
        key[i] = chooser_key(seed, step, parts[0][i], parts[1][i] if parts[1] else 0, parts[2][i] if parts[2] else 0,
                             parts[3][i] if parts[3] else 0)
    return out


def alt_keys(alt_ids):
    """Keys of alternatives from their stable ids

    Parameters
    ----------
    alt_ids : int64[m]

    Returns
    -------
    uint64[m]
    """
    cdef const int64_t[::1] ids = np.ascontiguousarray(alt_ids, np.int64)
    out = np.empty(ids.shape[0], np.uint64)
    cdef uint64_t[::1] key = out
    cdef Py_ssize_t j
    for j in range(ids.shape[0]):
        key[j] = alt_key(ids[j])
    return out


cdef _table(draw_t draw, chooser_keys, alt_keys):
    cdef const uint64_t[::1] chooser = np.ascontiguousarray(chooser_keys, np.uint64)
    cdef const uint64_t[::1] alt = np.ascontiguousarray(alt_keys, np.uint64)
    out = np.empty((chooser.shape[0], alt.shape[0]))
    cdef double[:, ::1] value = out
    cdef Py_ssize_t i, j
    for i in prange(chooser.shape[0], nogil=True):
        for j in range(alt.shape[0]):
            value[i, j] = draw(chooser[i], alt[j])
    return out


def uniforms(chooser_keys, alt_keys):
    """Uniform draws on (0, 1) of every (chooser, alternative) pair

    Parameters
    ----------
    chooser_keys : uint64[n]
    alt_keys : uint64[m]

    Returns
    -------
    float64[n, m]
    """
    return _table(uniform, chooser_keys, alt_keys)


def gumbels(chooser_keys, alt_keys):
    """Standard Gumbel draws of every (chooser, alternative) pair

    Parameters
    ----------
    chooser_keys : uint64[n]
    alt_keys : uint64[m]

    Returns
    -------
    float64[n, m]
    """
    return _table(gumbel, chooser_keys, alt_keys)
