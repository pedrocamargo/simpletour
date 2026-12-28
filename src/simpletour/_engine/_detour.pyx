# distutils: language = c++
# cython: language_level=3, boundscheck=False, wraparound=False
"""Stop location over every zone with factorised weights."""

import numpy as np

from cython.parallel import prange
from libc.math cimport INFINITY, exp, log
from libc.stdint cimport int32_t, uint64_t

cdef extern from "rng.hpp" namespace "simpletour" nogil:
    double uniform(uint64_t chooser, uint64_t alt)

cdef extern from "detour.hpp" namespace "simpletour" nogil:
    double form_value(int form, double x, const double* fixed, int n_fixed, const double* b)


# argmax of ln w_j + gumbel_j is argmin of -ln(u_j) / w_j. With `best` that ratio at the current best (e^-B), j beats it
# only if -ln(u_j) < w_j * best, so 1 - u_j < w_j * best (as 1 - u <= -ln u) rules most zones out without a log. A zero
# weight never passes: 0 * inf is nan. With `km`, a zone whose km from the origin and on to the destination are more than
# `left` is unavailable
cdef int32_t draw_stop(Py_ssize_t n_zones, const float* x, const float* xt, const double* size, const uint64_t* alt,
                       uint64_t chooser, const float* km, const float* km_t, double left) noexcept nogil:
    cdef Py_ssize_t j, arg = -1
    cdef double u, w, ratio, best = INFINITY
    for j in range(n_zones):
        if km != NULL and <double> km[j] + km_t[j] > left:
            continue
        w = size[j] * x[j] * xt[j]
        u = uniform(chooser, alt[j])
        if 1.0 - u < w * best:
            ratio = -log(u) / w
            if ratio < best:
                best = ratio
                arg = j
    return <int32_t> arg


# draw_stop for a functional form of the detour x[j] + xt[j] - direct (0 where negative), which doesn't factorise; inf is
# unavailable. A leg within a zone of the origin or destination adds its `walked` utility
cdef int32_t draw_form_stop(Py_ssize_t n_zones, const float* x, const float* xt, double direct, Py_ssize_t origin,
                            Py_ssize_t destination, const double* walked, const double* size, const uint64_t* alt,
                            uint64_t chooser, int form, const double* fixed, int n_fixed, const double* b,
                            const float* km, const float* km_t, double left) noexcept nogil:
    cdef Py_ssize_t j, arg = -1
    cdef double u, w, ratio, detour, value, best = INFINITY
    for j in range(n_zones):
        detour = <double> x[j] + xt[j] - direct
        if size[j] == 0 or detour == INFINITY or (km != NULL and <double> km[j] + km_t[j] > left):
            continue
        value = form_value(form, detour if detour > 0 else 0, fixed, n_fixed, b)
        if j == origin:
            value += walked[j]
        if j == destination:
            value += walked[j]
        w = size[j] * exp(value)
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
                 const float[:, :, ::1] factors_t, const double[:, ::1] size, alt_keys, within=None):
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
    within : (float32[Z, Z], float32[Z, Z], float64[n]), optional
        A distance matrix, its transpose, and what is left of each chooser's range: zone j is unavailable where
        distance[o, j] + distance[j, d] is more.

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
    cdef const float[:, ::1] distance, distance_t
    cdef const double[::1] range_left
    cdef const float* km = NULL
    cdef const float* km_t = NULL
    cdef const double* left = NULL
    if within is not None and n:
        distance, distance_t, range_left = within
        km, km_t, left = &distance[0, 0], &distance_t[0, 0], &range_left[0]
    out = np.empty(n, np.int32)
    cdef int32_t[::1] choice = out
    for i in prange(n, nogil=True):
        choice[i] = draw_stop(n_zones, &factors[f[i], o[i], 0], &factors_t[f[i], d[i], 0], &size[q[i], 0], &alt[0],
                              chooser[i], km + o[i] * n_zones if km != NULL else km,
                              km_t + d[i] * n_zones if km != NULL else km_t, left[i] if km != NULL else 0)
    return out


def choose_form_stops(chooser_keys, origin, destination, direct, size_row, const float[:, ::1] impedance,
                      const float[:, ::1] impedance_t, const double[::1] walked, const double[:, ::1] size, alt_keys,
                      int form, fixed, coefficients, within=None):
    """`choose_stops` of one factor row whose utility is a functional form of the detour

    W_j = size[q, j] * exp(f(max(impedance[o, j] + impedance_t[d, j] - direct, 0))), times exp(walked[j]) for each of
    the origin o and destination d that is j.

    Parameters
    ----------
    chooser_keys, origin, destination, size_row, size, alt_keys, within
        As in `choose_stops`.
    direct : float64[n]
        The impedance from the origin to the destination.
    impedance, impedance_t : float32[Z, Z]
        inf = unavailable, and its transpose.
    walked : float64[Z]
        Utility of a leg walked within a zone, added at the origin and the destination; -inf = unavailable.
    form : int
        The position of f's name in `_forms.FORMS`; not categories.
    fixed, coefficients : float64 array-like
        The form's fixed parameters (shift, power and shift, knots or edges) and coefficients.

    Returns
    -------
    int32[n]
        Zone index, -1 when every weight is zero
    """
    cdef const uint64_t[::1] chooser = np.ascontiguousarray(chooser_keys, np.uint64)
    cdef const int32_t[::1] o = np.ascontiguousarray(origin, np.int32)
    cdef const int32_t[::1] d = np.ascontiguousarray(destination, np.int32)
    cdef const int32_t[::1] q = np.ascontiguousarray(size_row, np.int32)
    cdef const double[::1] base = np.ascontiguousarray(direct, np.float64)
    cdef const uint64_t[::1] alt = np.ascontiguousarray(alt_keys, np.uint64)
    cdef const double[::1] parameters = np.append(np.asarray(fixed, np.float64), 0.0)  # never empty
    cdef const double[::1] b = np.ascontiguousarray(coefficients, np.float64)
    cdef int n_fixed = parameters.shape[0] - 1
    cdef Py_ssize_t i, n = chooser.shape[0], n_zones = size.shape[1]
    cdef const float[:, ::1] distance, distance_t
    cdef const double[::1] range_left
    cdef const float* km = NULL
    cdef const float* km_t = NULL
    cdef const double* left = NULL
    if within is not None and n:
        distance, distance_t, range_left = within
        km, km_t, left = &distance[0, 0], &distance_t[0, 0], &range_left[0]
    out = np.empty(n, np.int32)
    cdef int32_t[::1] choice = out
    for i in prange(n, nogil=True):
        choice[i] = draw_form_stop(n_zones, &impedance[o[i], 0], &impedance_t[d[i], 0], base[i], o[i], d[i],
                                   &walked[0], &size[q[i], 0], &alt[0], chooser[i], form, &parameters[0], n_fixed,
                                   &b[0], km + o[i] * n_zones if km != NULL else km,
                                   km_t + d[i] * n_zones if km != NULL else km_t, left[i] if km != NULL else 0)
    return out
