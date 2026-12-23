// MSA blending of incoming float64 skim blocks into the float32 skim store, in place, parallel over rows.
//
// `out` is a contiguous [fields, rows, cols] block of the store. `in` points at the first element of a strided view of
// the same shape, with strides in elements. The new skims get weight 1/k (k is the iteration of successive averages),
// and k = 1 replaces. `intrazonal` marks a zone x zone block, whose diagonal follows its own rules.
#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace simpletour {

// Road and active fields, each blended on its own; unavailable is inf. The intrazonal value of a row is `ratio` times
// its smallest off-diagonal value. With demand (a strided [rows, cols] view, or null), totals receives
// sum(demand * |new - old|) and sum(demand * old) of field 0 over the pairs finite in both.
inline void blend_road(float* out, const double* in, std::ptrdiff_t in_field, std::ptrdiff_t in_row,
                       std::ptrdiff_t in_col, int n_fields, int n_rows, int n_cols, double k, bool intrazonal,
                       double ratio, const double* demand, std::ptrdiff_t demand_row, std::ptrdiff_t demand_col,
                       double* totals) {
    const float inf = std::numeric_limits<float>::infinity();
    // Partial sums per row, added in row order, so the totals don't depend on the thread count
    std::vector<double> change(n_rows, 0.0), base(n_rows, 0.0);
#pragma omp parallel for
    for (int i = 0; i < n_rows; ++i) {
        double row_change = 0.0, row_base = 0.0;
        for (int f = 0; f < n_fields; ++f) {
            const double* x = in + f * in_field + i * in_row;
            float* o = out + (static_cast<std::ptrdiff_t>(f) * n_rows + i) * n_cols;
            double home = 0.0;
            if (intrazonal) {
                double nearest = inf;
                for (int j = 0; j < n_cols; ++j)
                    if (j != i && x[j * in_col] < nearest) nearest = x[j * in_col];
                home = ratio * nearest;
            }
            for (int j = 0; j < n_cols; ++j) {
                const double v = intrazonal && j == i ? home : x[j * in_col];
                const float value = static_cast<float>(v);
                const float old = o[j];
                if (!std::isfinite(value)) {
                    o[j] = inf;
                } else if (!std::isfinite(old)) {
                    o[j] = value;
                } else {
                    if (f == 0 && demand) {
                        const double d = demand[i * demand_row + j * demand_col];
                        row_change += d * std::fabs(static_cast<double>(value) - old);
                        row_base += d * old;
                    }
                    o[j] = k == 1 ? value : static_cast<float>(old + (v - old) / k);
                }
            }
        }
        change[i] = row_change;
        base[i] = row_base;
    }
    totals[0] = totals[1] = 0.0;
    for (int i = 0; i < n_rows; ++i) {
        totals[0] += change[i];
        totals[1] += base[i];
    }
}

// Transit, whose availability is per pair: boardings (the last field) > 0 and every field finite, never intrazonally.
// Unavailable pairs are stored as zeros.
inline void blend_transit(float* out, const double* in, std::ptrdiff_t in_field, std::ptrdiff_t in_row,
                          std::ptrdiff_t in_col, int n_fields, int n_rows, int n_cols, double k, bool intrazonal) {
    const std::ptrdiff_t plane = static_cast<std::ptrdiff_t>(n_rows) * n_cols;
    const int boardings = n_fields - 1;
#pragma omp parallel for
    for (int i = 0; i < n_rows; ++i) {
        for (int j = 0; j < n_cols; ++j) {
            const double* x = in + i * in_row + j * in_col;
            float* o = out + static_cast<std::ptrdiff_t>(i) * n_cols + j;
            bool available = !(intrazonal && i == j) && static_cast<float>(x[boardings * in_field]) > 0.0f;
            for (int f = 0; f < n_fields; ++f) available &= std::isfinite(static_cast<float>(x[f * in_field]));
            const bool average = k > 1 && o[boardings * plane] > 0.0f;
            for (int f = 0; f < n_fields; ++f) {
                float& stored = o[f * plane];
                const double v = x[f * in_field];
                stored = available ? static_cast<float>(average ? stored + (v - stored) / k : v) : 0.0f;
            }
        }
    }
}

}  // namespace simpletour
