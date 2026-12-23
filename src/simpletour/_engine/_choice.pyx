# distutils: language = c++
# cython: language_level=3, boundscheck=False, wraparound=False
"""Multinomial and nested logit simulation over small choice sets (tree.hpp)."""

import numpy as np

from cython.parallel import parallel, prange
from libc.stdint cimport int32_t, uint8_t, uint64_t
from libc.stdlib cimport free, malloc

cdef extern from "tree.hpp" namespace "simpletour" nogil:
    cdef cppclass Tree:
        int32_t n_leaves
        int32_t n_nodes
        const int32_t* parent
        const double* scale "lambda"
        const uint64_t* node_key

    int32_t draw_tree(const Tree& t, const double* V, const uint8_t* avail, const uint64_t* leaf_key,
                      uint64_t chooser, double* cum)


def mnl_choose(V, chooser_keys, alt_keys, avail=None):
    """Multinomial logit choice of each chooser with keyed errors

    Parameters
    ----------
    V : float64[n, J]
        Utilities; -inf is unavailable
    chooser_keys : uint64[n]
    alt_keys : uint64[J]
    avail : bool[n, J], optional

    Returns
    -------
    int32[n]
        Chosen alternative, -1 when none is available
    """
    no_nodes = np.empty(0)
    return nl_choose(V, chooser_keys, alt_keys, np.full(len(alt_keys), -1), no_nodes, no_nodes, avail)


def nl_choose(V, chooser_keys, leaf_keys, parent, scale, node_keys, avail=None):
    """Nested logit choice of each chooser as one utility maximisation with keyed errors

    Parameters
    ----------
    V : float64[n, L]
        Leaf utilities; -inf is unavailable
    chooser_keys : uint64[n]
    leaf_keys : uint64[L]
    parent : int32[L + M]
        Node of each leaf, then of each node; -1 is the root. Nodes are listed parents first
    scale : float64[M]
        Node scales relative to the root
    node_keys : uint64[M]
        Keys that don't collide with the leaves'
    avail : bool[n, L], optional

    Returns
    -------
    int32[n]
        Chosen leaf, -1 when none is available
    """
    cdef const double[:, ::1] v = np.ascontiguousarray(V, np.float64)
    cdef const uint64_t[::1] chooser = np.ascontiguousarray(chooser_keys, np.uint64)
    cdef const uint64_t[::1] leaf = np.ascontiguousarray(leaf_keys, np.uint64)
    cdef const int32_t[::1] up = np.ascontiguousarray(parent, np.int32)
    cdef const double[::1] lam = np.ascontiguousarray(scale, np.float64)
    cdef const uint64_t[::1] node = np.ascontiguousarray(node_keys, np.uint64)
    cdef const uint8_t[:, ::1] mask
    cdef const uint8_t* usable = NULL
    if avail is not None:
        mask = np.ascontiguousarray(avail, np.uint8)
        usable = &mask[0, 0]

    cdef Tree tree
    tree.n_leaves = v.shape[1]
    tree.n_nodes = lam.shape[0]
    tree.parent = &up[0]
    tree.scale = &lam[0]
    tree.node_key = &node[0]

    cdef Py_ssize_t i, n = v.shape[0], n_leaves = v.shape[1]
    out = np.empty(n, np.int32)
    cdef int32_t[::1] choice = out
    cdef double* cum
    with nogil, parallel():
        cum = <double*> malloc((tree.n_nodes + 1) * sizeof(double))
        for i in prange(n):
            choice[i] = draw_tree(tree, &v[i, 0], usable + i * n_leaves if usable else NULL, &leaf[0], chooser[i], cum)
        free(cum)
    return out
