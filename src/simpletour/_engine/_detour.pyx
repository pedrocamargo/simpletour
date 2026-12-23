# distutils: language = c++
# cython: language_level=3, boundscheck=False, wraparound=False
"""Stop location over every zone with factorised weights."""

import numpy as np

from cython.parallel import prange
from libc.math cimport INFINITY, log
from libc.stdint cimport int32_t, uint64_t

cdef extern from "rng.hpp" namespace "simpletour" nogil:
    double uniform(uint64_t chooser, uint64_t alt)


# argmax of ln w_j + gumbel_j is argmin of -ln(u_j) / w_j. With `best` that ratio at the current best (e^-B), j beats it
# only if -ln(u_j) < w_j * best, so 1 - u_j < w_j * best (as 1 - u <= -ln u) rules most zones out without a log. A zero
# weight never passes: 0 * inf is nan
cdef int32_t draw_stop(Py_ssize_t n_zones, const float* x, const float* xt, const double* size, const uint64_t* alt,
                       uint64_t chooser) noexcept nogil:
    cdef Py_ssize_t j, arg = -1
    cdef double u, w, ratio, best = INFINITY
    for j in range(n_zones):
        w = size[j] * x[j] * xt[j]
        u = uniform(chooser, alt[j])
        if 1.0 - u < w * best:
            ratio = -log(u) / w
            if ratio < best:
                best = ratio
                arg = j
    return <int32_t> arg


def transpose(const float[:, ::1] a, float[:, ::1] out):
    """Write the transpose of the square matrix `a` to `out`, in blocks and in parallel"""
    cdef Py_ssize_t n = a.shape[0], first, column, i, j
    for first in prange(0, n, 64, nogil=True):
        for column in range(0, n, 64):
            for i in range(first, first + 64 if first + 64 < n else n):
                for j in range(column, column + 64 if column + 64 < n else n):
                    out[j, i] = a[i, j]


def choose_stops(chooser_keys, origin, destination, factor_row, size_row, const float[:, :, ::1] factors,
                 const float[:, :, ::1] factors_t, const double[:, ::1] size, alt_keys):
    """Stop zone of each chooser, the argmax of ln W_j plus a keyed Gumbel error over every zone j

    W_j = size[q, j] * factors[f, o, j] * factors_t[f, d, j] for origin o, destination d, factor row f and size row q.

    Parameters
    ----------
    chooser_keys : uint64[n]
    origin, destination : int32[n]
        Zone indices
    factor_row, size_row : int32[n]
    factors, factors_t : float32[F, Z, Z]
        exp(beta * impedance), 0 = unavailable, and their transposes
    size : float64[Q, Z]
        Size terms (not logs), 0 = unavailable
    alt_keys : uint64[Z]

    Returns
    -------
    int32[n]
        Zone index, -1 when every weight is zero
    """
    cdef const uint64_t[::1] chooser = np.ascontiguousarray(chooser_keys, np.uint64)
    cdef const int32_t[::1] o = np.ascontiguousarray(origin, np.int32)
    cdef const int32_t[::1] d = np.ascontiguousarray(destination, np.int32)
    cdef const int32_t[::1] f = np.ascontiguousarray(factor_row, np.int32)
    cdef const int32_t[::1] q = np.ascontiguousarray(size_row, np.int32)
    cdef const uint64_t[::1] alt = np.ascontiguousarray(alt_keys, np.uint64)
    cdef Py_ssize_t i, n = chooser.shape[0], n_zones = size.shape[1]
    out = np.empty(n, np.int32)
    cdef int32_t[::1] choice = out
    for i in prange(n, nogil=True):
        choice[i] = draw_stop(n_zones, &factors[f[i], o[i], 0], &factors_t[f[i], d[i], 0], &size[q[i], 0], &alt[0],
                              chooser[i])
    return out
