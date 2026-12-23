# distutils: language = c++
# cython: language_level=3, boundscheck=False, wraparound=False
"""MSA blending of skim blocks into the float32 skim store (skims.hpp)."""

cdef extern from "skims.hpp" nogil:
    void c_blend_road "simpletour::blend_road"(
        float*, const double*, Py_ssize_t, Py_ssize_t, Py_ssize_t, int, int, int, double, bint, double,
        const double*, Py_ssize_t, Py_ssize_t, double*) except +
    void c_blend_transit "simpletour::blend_transit"(
        float*, const double*, Py_ssize_t, Py_ssize_t, Py_ssize_t, int, int, int, double, bint) except +


def blend_road(float[:, :, ::1] out, const double[:, :, :] new, double k, bint intrazonal, double ratio,
               const double[:, :] demand=None):
    """Blend road or active fields into `out` with MSA weight 1/k, in place

    Parameters
    ----------
    out : float32[F, R, C]
        Stored fields, inf where unavailable
    new : float64[F, R, C]
        Incoming fields, not finite where unavailable
    k : float
        The new fields get weight 1/k; 1 replaces
    intrazonal : bool
        The block is zones by zones: the diagonal of `new` is replaced by `ratio` times the row's smallest other value
    ratio : float
        The intrazonal ratio
    demand : float64[R, C], optional
        Trips that weigh the change of the first field

    Returns
    -------
    tuple of float
        sum(demand * |new - old|) and sum(demand * old) of the first field, both 0 without demand
    """
    cdef Py_ssize_t item = sizeof(double)
    cdef const double* d = NULL
    cdef Py_ssize_t d_row = 0, d_col = 0
    cdef double totals[2]
    if out.shape[1] == 0 or out.shape[2] == 0:
        return 0.0, 0.0
    if demand is not None:
        d = &demand[0, 0]
        d_row = demand.strides[0] // item
        d_col = demand.strides[1] // item
    with nogil:
        c_blend_road(
            &out[0, 0, 0], &new[0, 0, 0], new.strides[0] // item, new.strides[1] // item, new.strides[2] // item,
            out.shape[0], out.shape[1], out.shape[2], k, intrazonal, ratio, d, d_row, d_col, totals)
    return totals[0], totals[1]


def blend_transit(float[:, :, ::1] out, const double[:, :, :] new, double k, bint intrazonal):
    """Blend transit fields into `out` with MSA weight 1/k, in place

    Parameters
    ----------
    out : float32[4, R, C]
        Stored in-vehicle, waiting and walking times and boardings, all 0 where unavailable
    new : float64[4, R, C]
        Incoming fields. A pair is available when boardings > 0 and every field is finite
    k : float
        The new fields get weight 1/k; 1 replaces, as does a pair that was unavailable
    intrazonal : bool
        The block is zones by zones, and its diagonal is unavailable
    """
    cdef Py_ssize_t item = sizeof(double)
    if out.shape[1] == 0 or out.shape[2] == 0:
        return
    with nogil:
        c_blend_transit(
            &out[0, 0, 0], &new[0, 0, 0], new.strides[0] // item, new.strides[1] // item, new.strides[2] // item,
            out.shape[0], out.shape[1], out.shape[2], k, intrazonal)
