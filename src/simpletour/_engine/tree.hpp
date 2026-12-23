// Nested logit as one utility maximisation (McFadden's construction).
//
// Leaves are 0..n_leaves-1 and internal nodes 0..n_nodes-1. parent[j] for leaf j and parent[n_leaves + m] for node m
// hold a node index, or -1 for the root. Nodes are listed parents first. lambda[m] is node m's scale relative to the
// root (root = 1, children no larger than their parent). A leaf's utility is
//     U_j = V_j + lambda_parent(j) * eps_j + sum over its ancestor nodes m of lambda_m * ln S_m,
// with eps_j Gumbel and S_m positive stable with index lambda_m / lambda_parent(m). Choice shares are those of the
// nested logit, and improving one leaf only attracts choosers to that leaf.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "rng.hpp"

namespace simpletour {

struct Tree {
    int32_t n_leaves;
    int32_t n_nodes;
    const int32_t* parent;     // n_leaves + n_nodes
    const double* lambda;      // n_nodes
    const uint64_t* node_key;  // n_nodes, alternative keys that don't collide with the leaves'
};

inline double parent_scale(const Tree& t, int32_t p) { return p < 0 ? 1.0 : t.lambda[p]; }

// At least the Gumbel draw of the uniform u: -ln(-ln u) <= -ln(1 - u) <= -e ln 2, e the binary exponent of 1 - u
inline double gumbel_bound(double u) {
    const double q = 1.0 - u;
    uint64_t bits;
    std::memcpy(&bits, &q, sizeof q);
    return static_cast<double>(1023 - static_cast<int64_t>(bits >> 52)) * 0.694;
}

// Chosen leaf for one chooser, or -1 when no leaf is available. avail may be null. cum holds n_nodes doubles.
inline int32_t draw_tree(const Tree& t, const double* V, const uint8_t* avail, const uint64_t* leaf_key,
                         uint64_t chooser, double* cum) {
    for (int32_t m = 0; m < t.n_nodes; ++m) {
        const int32_t p = t.parent[t.n_leaves + m];
        const double term =
            t.lambda[m] * log_positive_stable(t.lambda[m] / parent_scale(t, p), chooser, t.node_key[m]);
        cum[m] = term + (p < 0 ? 0.0 : cum[p]);
    }
    int32_t best = -1;
    double best_u = -std::numeric_limits<double>::infinity();
    for (int32_t j = 0; j < t.n_leaves; ++j) {
        if ((avail && !avail[j]) || V[j] == -std::numeric_limits<double>::infinity()) continue;
        const int32_t p = t.parent[j];
        const double scale = parent_scale(t, p), node = p < 0 ? 0.0 : cum[p];
        const double draw = uniform(chooser, leaf_key[j]);
        // most leaves cannot beat the best one even with the bound of their error, so their logs are never taken
        if (V[j] + scale * gumbel_bound(draw) + node <= best_u) continue;
        const double u = V[j] + scale * -std::log(-std::log(draw)) + node;
        if (u > best_u) {
            best_u = u;
            best = j;
        }
    }
    return best;
}

}  // namespace simpletour
