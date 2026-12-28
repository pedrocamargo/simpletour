# distutils: language = c++
# cython: language_level=3, boundscheck=False, wraparound=False
"""Grouped destination choice over every zone (destination.hpp)."""

import numpy as np

from libc.stdint cimport int32_t, int64_t, uint64_t
from libcpp.vector cimport vector


cdef extern from "destination.hpp" namespace "simpletour" nogil:
    cdef struct Groups:
        int64_t n_groups
        int64_t n_zones
        int64_t n_od
        int64_t n_district_terms
        int64_t n_districts
        const int32_t* origin
        const int32_t* type
        const int32_t* ls_row
        const int64_t* offsets
        const double* base
        int64_t base_every
        const float* logsums
        const double* ls_coef
        const float* const* od_terms
        const int32_t* district
        const float* district_terms
        const double* od_coef
        const double* intrazonal
        const uint64_t* alt_key

    void kernel "simpletour::destination_choice"(const Groups& d, const uint64_t* chooser_key, int32_t* choice,
                                                 double* logsum, double* mean, const int32_t* expected_row,
                                                 int64_t n_rows, double* expected) except +


def group_choosers(origin, group_type):
    """Sort choosers into groups of equal (origin, type).

    Parameters
    ----------
    origin, group_type : int array [n]
        Origin zone index and type of each chooser.

    Returns
    -------
    order : int64 [n]
        Choosers sorted by (origin, type); ties keep their order.
    group_origin, group_type : int32 [G]
        Origin and type of each non-empty group.
    offsets : int64 [G + 1]
        Group g holds ``order[offsets[g]:offsets[g + 1]]``.
    """
    group_type = np.asarray(group_type, np.int64)
    cdef int64_t n_types = group_type.max(initial=0) + 1
    cdef const int64_t[::1] key = np.ascontiguousarray(np.asarray(origin, np.int64) * n_types + group_type)
    counts = np.bincount(key)
    cdef int64_t[::1] position = np.cumsum(counts) - counts
    order = np.empty(key.shape[0], np.int64)
    cdef int64_t[::1] out = order
    cdef int64_t i
    with nogil:
        for i in range(key.shape[0]):
            out[position[key[i]]] = i
            position[key[i]] += 1
    used = np.flatnonzero(counts)
    offsets = np.zeros(used.size + 1, np.int64)
    np.cumsum(counts[used], out=offsets[1:])
    return order, (used // n_types).astype(np.int32), (used % n_types).astype(np.int32), offsets


def destination_choice(group_origin, group_type, group_ls_row, offsets, chooser_keys, base, logsums, ls_coef,
                       od_terms, od_coef, intrazonal, alt_keys, choose=True, expected_row_of_type=None,
                       n_expected_rows=0, mean_logsums=False, district=None, district_terms=None, base_every=1):
    """MNL destination choice over every zone for groups of choosers sharing an origin and a type.

    The utility of zone j for group g, with t = group_type[g], o = group_origin[g] and r = group_ls_row[g], is
    ``base[t // base_every, j] + ls_coef[t] * logsums[r, j] + sum_k od_coef[t, k] * od_terms[k][o, j]
    + sum_m od_coef[t, K + m] * district_terms[m, district[o], district[j]] + intrazonal[t] * (j == o)``.

    Parameters
    ----------
    group_origin : int32 [G]
        Origin zone index of each group.
    group_type : int32 [G]
        Type of each group: the row of `ls_coef`, `od_coef` and `intrazonal` it uses, and by `base_every` of `base`.
    group_ls_row : int32 [G]
        Row of `logsums`; -1 leaves the logsum term out.
    offsets : int64 [G + 1]
        Choosers of group g are ``offsets[g]:offsets[g + 1]``.
    chooser_keys : uint64 [n] or None
        Keys of the choosers' errors, in group order; unused when `choose` is False.
    base : float64 [T // base_every, Z]
        Utility of each zone by row of types, before the other terms; -inf marks an unavailable zone.
    logsums : float32 [R, Z]
        Rows of destination logsums; -inf marks a zone that cannot be reached.
    ls_coef : float64 [T]
        Logsum coefficient by type.
    od_terms : sequence of K float32 [Z, Z]
        Terms of every origin and destination; a contiguous float32 array isn't copied.
    od_coef : float64 [T, K + M]
        Coefficients of `od_terms`, and then of `district_terms`, by type.
    intrazonal : float64 [T]
        Constant of the origin zone by type.
    alt_keys : uint64 [Z]
        Keys of the zones' errors.
    choose : bool
        Draw a zone for every chooser.
    expected_row_of_type : int32 [T], optional
        Row of the expected values that each type adds to; None computes none.
    n_expected_rows : int
        Number of rows of the expected values.
    mean_logsums : bool
        Also compute the mean of each group's row of `logsums` over its destination probabilities.
    district : int32 [Z], optional
        District index of each zone, 0..D-1.
    district_terms : float32 [M, D, D], optional
        Terms by the district of the origin and that of the destination.
    base_every : int
        Types that share a row of `base`, one after the other.

    Returns
    -------
    choices : int32 [n] or None
        Zone index in chooser order, -1 when no zone is available.
    group_logsums : float64 [G]
    expected : float64 [n_expected_rows, Z] or None
        Expected choosers per (row, zone).
    group_mean_logsums : float64 [G] or None
        ``sum_j P_j * logsums[r, j]``, P_j being the group's probability of zone j: -inf when no zone is available,
        else NaN when r is -1.
    """
    cdef const int32_t[::1] origin = np.ascontiguousarray(group_origin, np.int32)
    cdef const int32_t[::1] types = np.ascontiguousarray(group_type, np.int32)
    cdef const int32_t[::1] ls_row = np.ascontiguousarray(group_ls_row, np.int32)
    cdef const int64_t[::1] starts = np.ascontiguousarray(offsets, np.int64)
    cdef const double[:, ::1] base_v = np.ascontiguousarray(base, np.float64)
    cdef const float[:, ::1] logsum_v = np.ascontiguousarray(logsums, np.float32)
    cdef const double[::1] ls_coef_v = np.ascontiguousarray(ls_coef, np.float64)
    od_terms = [np.ascontiguousarray(term, np.float32) for term in od_terms]  # which holds the pointers' arrays
    cdef const float[:, ::1] term_v
    cdef vector[const float*] od_p
    for term in od_terms:
        term_v = term
        od_p.push_back(&term_v[0, 0])
    cdef const double[:, ::1] od_coef_v = np.ascontiguousarray(od_coef, np.float64)
    cdef const double[::1] intrazonal_v = np.ascontiguousarray(intrazonal, np.float64)
    cdef const uint64_t[::1] alt_v = np.ascontiguousarray(alt_keys, np.uint64)

    cdef Groups d
    d.n_groups = origin.shape[0]
    d.n_zones = alt_v.shape[0]
    d.n_od = od_p.size()
    d.n_district_terms = 0
    d.n_districts = 0
    d.origin = &origin[0]
    d.type = &types[0]
    d.ls_row = &ls_row[0]
    d.offsets = &starts[0]
    d.base = &base_v[0, 0]
    d.base_every = base_every
    d.logsums = &logsum_v[0, 0]
    d.ls_coef = &ls_coef_v[0]
    d.od_terms = od_p.data()
    cdef const int32_t[::1] district_v
    cdef const float[:, :, ::1] district_terms_v
    if district_terms is not None and len(district_terms):
        district_v = np.ascontiguousarray(district, np.int32)
        district_terms_v = np.ascontiguousarray(district_terms, np.float32)
        d.n_district_terms = district_terms_v.shape[0]
        d.n_districts = district_terms_v.shape[1]
        d.district = &district_v[0]
        d.district_terms = &district_terms_v[0, 0, 0]
    d.od_coef = &od_coef_v[0, 0]
    d.intrazonal = &intrazonal_v[0]
    d.alt_key = &alt_v[0]

    cdef const uint64_t[::1] keys_v
    cdef const uint64_t* keys_p = NULL
    cdef int32_t[::1] choice_v
    cdef int32_t* choice_p = NULL
    choices = None
    if choose:
        keys_v = np.ascontiguousarray(chooser_keys, np.uint64)
        keys_p = &keys_v[0]
        choices = np.empty(keys_v.shape[0], np.int32)
        choice_v = choices
        choice_p = &choice_v[0]

    group_logsums = np.empty(d.n_groups)
    cdef double[::1] logsum_out = group_logsums

    cdef double[::1] mean_v
    cdef double* mean_p = NULL
    group_mean_logsums = None
    if mean_logsums:
        group_mean_logsums = np.empty(d.n_groups)
        mean_v = group_mean_logsums
        mean_p = &mean_v[0]

    cdef const int32_t[::1] row_v
    cdef const int32_t* row_p = NULL
    cdef double[:, ::1] expected_v
    cdef double* expected_p = NULL
    cdef int64_t n_rows = n_expected_rows
    expected = None
    if expected_row_of_type is not None:
        row_v = np.ascontiguousarray(expected_row_of_type, np.int32)
        row_p = &row_v[0]
        expected = np.zeros((n_rows, d.n_zones))
        expected_v = expected
        expected_p = &expected_v[0, 0]

    with nogil:
        kernel(d, keys_p, choice_p, &logsum_out[0], mean_p, row_p, n_rows, expected_p)
    return choices, group_logsums, expected, group_mean_logsums
