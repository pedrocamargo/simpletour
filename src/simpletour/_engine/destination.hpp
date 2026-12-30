// Destination choice over every zone for groups of choosers that share an origin and a type, with keyed Gumbel
// errors. Each group's utility row
//     V_j = base[t / base_every, j] + ls_coef[t] * logsums[r, j] + sum_k od_coef[t, k] * od_terms[k][o, j]
//           + sum_m od_coef[t, K + m] * district_terms[m, district[o], district[j]] + intrazonal[t] * (j == o)
// (t type, o origin, r logsum row, K od terms) serves all its choosers.
#pragma once

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "rng.hpp"

namespace simpletour {

struct Groups {
    int64_t n_groups;
    int64_t n_zones;
    int64_t n_od;
    int64_t n_district_terms;
    int64_t n_districts;
    const int32_t* origin;
    const int32_t* type;
    const int32_t* ls_row;     // -1: no logsum term
    const int64_t* offsets;    // n_groups + 1, into the choosers
    const double* base;        // [rows, zones], -inf unavailable
    int64_t base_every;        // types per row of base, one after the other
    const float* logsums;      // [rows, zones]
    const double* ls_coef;     // [types]
    const float* const* od_terms;  // [n_od], each [zones, zones]
    const int32_t* district;       // [zones]
    const float* district_terms;   // [n_district_terms, districts, districts]
    const double* od_coef;         // [types, n_od + n_district_terms]
    const double* intrazonal;  // [types]
    const uint64_t* alt_key;   // [zones]
};

inline void utility_row(const Groups& d, int64_t g, double* V) {
    const int64_t Z = d.n_zones, t = d.type[g], o = d.origin[g], r = d.ls_row[g];
    std::copy_n(d.base + t / d.base_every * Z, Z, V);
    if (r >= 0) {
        const float* ls = d.logsums + r * Z;
        const double coef = d.ls_coef[t];
        for (int64_t j = 0; j < Z; ++j) V[j] += coef * ls[j];
    }
    const double* od_coef = d.od_coef + t * (d.n_od + d.n_district_terms);
    for (int64_t k = 0; k < d.n_od; ++k) {
        const float* term = d.od_terms[k] + o * Z;
        const double coef = od_coef[k];
        if (coef == 0.0) continue;  // a term of other types, whose values need not be finite
        for (int64_t j = 0; j < Z; ++j) V[j] += coef * term[j];
    }
    for (int64_t m = 0; m < d.n_district_terms; ++m) {
        const float* term = d.district_terms + (m * d.n_districts + d.district[o]) * d.n_districts;
        const double coef = od_coef[d.n_od + m];
        if (coef == 0.0) continue;
        for (int64_t j = 0; j < Z; ++j) V[j] += coef * term[d.district[j]];
    }
    V[o] += d.intrazonal[t];
}

// Mean of group g's logsum row over its destination probabilities w_j / total; NaN without a logsum row
inline double mean_logsum(const Groups& d, int64_t g, const double* w, double total) {
    const int64_t Z = d.n_zones, r = d.ls_row[g];
    if (r < 0) return std::numeric_limits<double>::quiet_NaN();
    const float* ls = d.logsums + r * Z;
    double sum = 0.0;
    for (int64_t j = 0; j < Z; ++j)
        if (w[j] > 0.0) sum += w[j] * ls[j];  // an unavailable zone's logsum may be -inf
    return sum / total;
}

// argmax over j of V_j + gumbel(chooser, alt_j), given w_j = exp(V_j - V[jmax]). Alternative j can only beat the best
// value B when U_j > exp(-exp(V_j - B)) >= 1 - w_j * exp(Vmax - B), so the logs are taken for the few that pass.
inline int32_t bound_choice(const double* V, const double* w, const uint64_t* alt_key, int32_t n, int32_t jmax,
                            uint64_t chooser) {
    const double vmax = V[jmax];
    double best = vmax + gumbel(chooser, alt_key[jmax]);
    double scale = std::exp(vmax - best);
    int32_t arg = jmax;
    for (int32_t j = 0; j < n; ++j) {
        const double u = uniform(chooser, alt_key[j]);
        if (u > 1.0 - w[j] * scale) {
            const double x = V[j] - std::log(-std::log(u));
            if (x > best) {
                best = x;
                arg = j;
                scale = std::exp(vmax - best);
            }
        }
    }
    return arg;
}

// Writes the logsum of every group and, unless null, the mean_logsum of every group (-inf when no zone is available),
// the choice of every chooser (-1 when no zone is available) and the expected choosers per (expected_row[type], zone),
// added to `expected`.
inline void destination_choice(const Groups& d, const uint64_t* chooser_key, int32_t* choice, double* logsum,
                               double* mean, const int32_t* expected_row, int64_t n_rows, double* expected) {
    // Expected values are summed per block of groups and the blocks added in order, so the result does not depend on
    // the number of threads. At most MAX_BLOCKS partial arrays are held.
    constexpr int64_t MAX_BLOCKS = 256;
    constexpr double NINF = -std::numeric_limits<double>::infinity();
    const int64_t Z = d.n_zones, size = n_rows * Z;
    const int64_t block = expected ? std::max<int64_t>(1, (d.n_groups + MAX_BLOCKS - 1) / MAX_BLOCKS) : 1;
    const int n_blocks = static_cast<int>((d.n_groups + block - 1) / block);
    std::vector<double> partial(expected ? n_blocks * size : 0);
    // V and w of each thread, allocated here: an exception cannot leave a parallel region. The region is given the
    // number of threads, as another thread of the process may change the thread count meanwhile
    const int threads = omp_get_max_threads();
    std::vector<double> scratch(2 * Z * threads);

#pragma omp parallel for num_threads(threads) schedule(dynamic)
    for (int b = 0; b < n_blocks; ++b) {
        double* V = scratch.data() + 2 * Z * omp_get_thread_num();
        double* w = V + Z;
        const int64_t end = std::min(d.n_groups, (b + 1) * block);
        for (int64_t g = b * block; g < end; ++g) {
            const int64_t lo = d.offsets[g], hi = d.offsets[g + 1];
            utility_row(d, g, V);
            double vmax = NINF;
            int32_t jmax = 0;
            for (int64_t j = 0; j < Z; ++j) {
                if (!std::isfinite(V[j])) V[j] = NINF;  // a -inf logsum gives NaN times a 0 coefficient, +inf times < 0
                if (V[j] > vmax) {
                    vmax = V[j];
                    jmax = static_cast<int32_t>(j);
                }
            }
            if (vmax == NINF) {
                logsum[g] = NINF;
                if (mean) mean[g] = NINF;
                if (choice) std::fill(choice + lo, choice + hi, -1);
                continue;
            }
            double total = 0.0;
            for (int64_t j = 0; j < Z; ++j) {
                w[j] = std::exp(V[j] - vmax);
                total += w[j];
            }
            logsum[g] = vmax + std::log(total);
            if (mean) mean[g] = mean_logsum(d, g, w, total);
            if (expected) {
                double* row = partial.data() + b * size + expected_row[d.type[g]] * Z;
                const double scale = static_cast<double>(hi - lo) / total;
                for (int64_t j = 0; j < Z; ++j) row[j] += scale * w[j];
            }
            if (choice) {
                for (int64_t i = lo; i < hi; ++i)
                    choice[i] = bound_choice(V, w, d.alt_key, static_cast<int32_t>(Z), jmax, chooser_key[i]);
            }
        }
    }
    if (expected) {
        for (int b = 0; b < n_blocks; ++b)
            for (int64_t i = 0; i < size; ++i) expected[i] += partial[b * size + i];
    }
}

}  // namespace simpletour
