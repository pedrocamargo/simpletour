// Departure time and tour mode, one nested logit per purpose: root -> mode nest -> mode -> period pair (p, q),
// p <= q, with park-and-ride lots and kiss-and-ride (outbound, return) station pairs under their leaves.
//
// destination_logsums: the root logsum for every (origin, purpose, logsum segment, destination), by decomposition. The
// segments are repeated for every fare class, which has transit legs of its own and shares the other modes. Per
// mode, the pair sum is exp(D[p, q] / time_scale) times the exponentials of the outbound leg in p and the return leg in
// q. It is computed in single precision over blocks of destinations, in loops the compiler vectorises.
//
// simulate_tours: every leaf of one tour's tree, its draws and, where a lot can be used or on request, its
// probabilities.
#pragma once

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

#include "los.hpp"
#include "rng.hpp"
#include "tree.hpp"

namespace simpletour {

constexpr int BLOCK = 64;         // destinations per vector block
constexpr int TILE = 8;           // origins whose return-leg skim columns are gathered together
constexpr int PERSON_BLOCK = 256;  // persons per unit of work and of fixed-order reduction
constexpr int SPARE = 16;          // doubles left unused at the end of each buffer of a TourWorker
constexpr float LOWEST = -1e30f;  // starting value of maxima: exp(-inf - LOWEST) = 0
constexpr double NEG_INF = -std::numeric_limits<double>::infinity();

struct Model {
    Skims skims;
    int32_t n_purposes, n_transit_periods, n_fares;
    const double* mode_terms;    // NP, N_TERMS
    const double* los;           // LOS_PARAMS
    const double* fares;         // n_fares, N_FARE
    const int8_t* fare_class;    // n_person_types
    int32_t n_fare_zones;        // N; 0 without fares between fare zones, and then the next three are unused
    const double* zone_fare;     // n_fares, N, N
    const int32_t* fare_zone;          // Z
    const int32_t* station_fare_zone;  // S
    const double* asc;           // NP, 3, 7
    const double* nest_scale;    // NP, 3
    const double* time_scale;    // NP
    const double* lot_scale;     // NP
    const uint8_t* enabled;      // 7
    const int8_t* hour_period;   // 24
    const double* parking_cost;  // Z
    const double* daily_cost;    // S
    const double* shadow_price;  // S
    const int32_t* pnr_candidates;  // Z, k_pnr
    const int32_t* knr_candidates;  // Z, k_knr
    int32_t k_pnr, k_knr;
    const double *out_hour, *ret_hour, *duration;           // NP, 24
    const double *out_hour_type, *ret_hour_type, *duration_type;  // NP, n_person_types, 24
    int32_t n_person_types;

    // Index of the fare zone of a zone and of a station; 0 without fare zones
    int32_t zone_of(int64_t z) const { return n_fare_zones ? fare_zone[z] : 0; }
    int32_t station_zone_of(int64_t s) const { return n_fare_zones ? station_fare_zone[s] : 0; }
};

// ---- Fares between fare zones ----

// The flat fare utilities between fare zones, NP, n_fares, N, N: the cost coefficient on the base fare + the fare from
// zone to zone; empty without fare zones
inline std::vector<float> zone_fare_utilities(const Model& model) {
    const int64_t n = static_cast<int64_t>(model.n_fare_zones) * model.n_fare_zones;
    std::vector<float> u;
    u.reserve(model.n_purposes * model.n_fares * n);
    for (int r = 0; r < model.n_purposes; ++r) {
        const double cost = model.mode_terms[r * N_TERMS + COST];
        for (int f = 0; f < model.n_fares; ++f) {
            const double base = model.fares[f * N_FARE + FARE_BASE];
            for (int64_t i = 0; i < n; ++i) u.push_back(static_cast<float>(cost * (base + model.zone_fare[f * n + i])));
        }
    }
    return u;
}

// The leg coefficients of purpose r and fare class f; zone_fares: those of zone_fare_utilities, which they point into
inline LegCoef fare_class_legs(const Model& model, int r, int f, const std::vector<float>& zone_fares) {
    LegCoef k = leg_coefficients(model.mode_terms + r * N_TERMS, model.los, model.fares + f * N_FARE);
    const int64_t n = static_cast<int64_t>(model.n_fare_zones) * model.n_fare_zones;
    if (n) k.zone_fare = zone_fares.data() + (r * model.n_fares + f) * n;
    return k;
}

// ---- Departure terms ----

// window[h1]: bit h2 is set when a tour can leave at hour h1 and return at hour h2
struct Window {
    uint32_t free[HOURS];

    Window() {
        for (int h = 0; h < HOURS; ++h) free[h] = (0xFFFFFFu >> h) << h;
    }
    bool has(int h1, int h2) const { return free[h1] >> h2 & 1u; }
    // Removes the hour pairs that overlap a tour from hour a to hour b
    void block(int a, int b) {
        for (int h = 0; h < b; ++h) free[h] &= (2u << a) - 1u;
    }
};

// The elemental hour pairs are leaves of the mode node, as the period pairs that group them, so they have its scale:
// X[h1, h2] = (out[h1] + ret[h2] + duration[h2 - h1]) / time_scale and E = exp(X - top), top the largest X
struct HourPairs {
    double X[HOURS * HOURS];
    double E[HOURS * HOURS];
    double top, time_scale;

    void set(const double* out, const double* ret, const double* duration, double scale) {
        time_scale = scale;
        top = NEG_INF;
        for (int h1 = 0; h1 < HOURS; ++h1) {
            for (int h2 = h1; h2 < HOURS; ++h2) {
                X[h1 * HOURS + h2] = (out[h1] + ret[h2] + duration[h2 - h1]) / scale;
                top = std::max(top, X[h1 * HOURS + h2]);
            }
        }
        for (int h1 = 0; h1 < HOURS; ++h1) {
            for (int h2 = h1; h2 < HOURS; ++h2) E[h1 * HOURS + h2] = std::exp(X[h1 * HOURS + h2] - top);
        }
    }
};

// D[p * P + q] = time_scale * ln sum of exp(X) over the free hour pairs of period pair (p, q); -inf when there is none
inline void departure_terms(const HourPairs& hours, const Window& window, const int8_t* hour_period, int P, double* D) {
    std::fill_n(D, P * P, 0.0);
    for (int h1 = 0; h1 < HOURS; ++h1) {
        for (int h2 = h1; h2 < HOURS; ++h2) {
            if (window.has(h1, h2)) D[hour_period[h1] * P + hour_period[h2]] += hours.E[h1 * HOURS + h2];
        }
    }
    for (int i = 0; i < P * P; ++i) D[i] = D[i] > 0.0 ? hours.time_scale * (std::log(D[i]) + hours.top) : NEG_INF;
}

// ---- Vectorisable single precision maths on up to BLOCK values ----

// exp, relative error about 1e-7; arguments below -87.7 give 0
inline void exp_block(float* __restrict x, int n) {
    int32_t bits[BLOCK];
    float y[BLOCK], scale[BLOCK];
    for (int i = 0; i < n; ++i) {
        float v = x[i];
        v = v > -88.5f ? v : -88.5f;
        v = v < 88.0f ? v : 88.0f;
        const int32_t k = static_cast<int32_t>(v * 1.44269504f + 127.5f);
        const float f = static_cast<float>(k - 127);
        const float r = v - f * 0.693359375f + f * 2.12194440e-4f;
        float p = 1.9875691500e-4f;
        p = p * r + 1.3981999507e-3f;
        p = p * r + 8.3334519073e-3f;
        p = p * r + 4.1665795894e-2f;
        p = p * r + 1.6666665459e-1f;
        p = p * r + 5.0000001201e-1f;
        y[i] = p * r * r + r + 1.0f;
        bits[i] = k << 23;
    }
    std::memcpy(scale, bits, n * sizeof(float));
    for (int i = 0; i < n; ++i) x[i] = y[i] * scale[i];
}

// ln of non-negative values; 0 gives -inf
inline void log_block(float* __restrict x, int n) {
    int32_t bits[BLOCK], mantissa[BLOCK];
    float exponent[BLOCK], m[BLOCK];
    // A subnormal has no leading 1 bit for the mantissa below: scaled by 2^24 to a normal number, and 24 taken off
    for (int i = 0; i < n; ++i) {
        const float tiny = x[i] < std::numeric_limits<float>::min() ? 1.0f : 0.0f;
        x[i] *= 1.0f + tiny * 16777215.0f;
        exponent[i] = -24.0f * tiny;
    }
    std::memcpy(bits, x, n * sizeof(float));
    for (int i = 0; i < n; ++i) {
        exponent[i] += static_cast<float>((bits[i] >> 23) - 126);
        mantissa[i] = (bits[i] & 0x007FFFFF) | 0x3F000000;
    }
    std::memcpy(m, mantissa, n * sizeof(float));
    for (int i = 0; i < n; ++i) {
        const float low = m[i] < 0.707106781f ? 1.0f : 0.0f;
        const float e = exponent[i] - low;
        const float v = m[i] + low * m[i] - 1.0f;
        const float z = v * v;
        float p = 7.0376836292e-2f;
        p = p * v - 1.1514610310e-1f;
        p = p * v + 1.1676998740e-1f;
        p = p * v - 1.2420140846e-1f;
        p = p * v + 1.4249322787e-1f;
        p = p * v - 1.6668057665e-1f;
        p = p * v + 2.0000714765e-1f;
        p = p * v - 2.4999993993e-1f;
        p = p * v + 3.3333331174e-1f;
        const float r = v + (p * v * z - e * 2.12194440e-4f - 0.5f * z) + e * 0.693359375f;
        x[i] = x[i] > 0.0f ? r : -INF;
    }
}

inline void max_into(float* __restrict m, const float* __restrict x, int n) {
    for (int i = 0; i < n; ++i) m[i] = x[i] > m[i] ? x[i] : m[i];
}

inline void axpy(float* __restrict y, float a, const float* __restrict x, int n) {
    for (int i = 0; i < n; ++i) y[i] += a * x[i];
}

inline void add_product(float* __restrict y, const float* __restrict a, const float* __restrict b, int n) {
    for (int i = 0; i < n; ++i) y[i] += a[i] * b[i];
}

inline void pow_block(float* x, float power, int n) {
    if (power == 1.0f) return;
    log_block(x, n);
    for (int i = 0; i < n; ++i) x[i] *= power;
    exp_block(x, n);
}

// Turns rows of utilities into exp(u - m), m the maximum of each column over all rows
inline void exp_rows(float* u, int rows, int n, float* m) {
    std::fill_n(m, n, LOWEST);
    for (int row = 0; row < rows; ++row) max_into(m, u + row * BLOCK, n);
    for (int row = 0; row < rows; ++row) {
        float* __restrict x = u + row * BLOCK;
        for (int i = 0; i < n; ++i) x[i] -= m[i];
        exp_block(x, n);
    }
}

// ---- Destination logsums ----

struct PurposeLogsum {
    std::vector<LegCoef> legs;  // n_fares, which differ in the fares only
    std::vector<float> W;  // P, P: exp((D[p, q] - max D) / time_scale), 0 when q < p
    float max_D, ln_sum;   // ln_sum: time_scale * ln sum exp(D / time_scale), the pair sum of a flat mode
    float time_scale, lot_scale, parking;
    float nest_scale[N_NESTS];
    float asc[N_LOGSUM_SEGMENTS][N_MODES];  // asc / nest scale; -inf when unavailable to the segment
};

inline bool car_dependent(int m) { return m == CAR_DRIVER || m == PNR; }

inline PurposeLogsum purpose_logsum(const Model& model, int r, const std::vector<float>& zone_fares) {
    const int P = model.skims.P;
    PurposeLogsum u;
    const double* c = model.mode_terms + r * N_TERMS;
    for (int f = 0; f < model.n_fares; ++f) u.legs.push_back(fare_class_legs(model, r, f, zone_fares));
    u.time_scale = static_cast<float>(model.time_scale[r]);
    u.lot_scale = static_cast<float>(model.lot_scale[r]);
    u.parking = static_cast<float>(c[COST] * c[PARKING_SHARE]);
    for (int n = 0; n < N_NESTS; ++n) u.nest_scale[n] = static_cast<float>(model.nest_scale[r * N_NESTS + n]);
    // Logsum segments 3 and 4 are car sufficiency 1 and 2 for persons who can't drive
    for (int s = 0; s < N_LOGSUM_SEGMENTS; ++s) {
        const bool drives = s > 0 && s < N_SEGMENTS;
        const int sufficiency = s < N_SEGMENTS ? s : s - (N_SEGMENTS - 1);
        for (int m = 0; m < N_MODES; ++m) {
            const bool ok = model.enabled[m] && (drives || !car_dependent(m));
            const double asc = model.asc[(r * N_SEGMENTS + sufficiency) * N_MODES + m];
            u.asc[s][m] = ok ? static_cast<float>(asc / model.nest_scale[r * N_NESTS + MODE_NEST[m]]) : -INF;
        }
    }
    HourPairs hours;
    hours.set(model.out_hour + r * HOURS, model.ret_hour + r * HOURS, model.duration + r * HOURS, model.time_scale[r]);
    std::vector<double> D(P * P);
    departure_terms(hours, Window(), model.hour_period, P, D.data());
    const double max_D = *std::max_element(D.begin(), D.end());
    double sum = 0.0;
    u.W.resize(P * P);
    for (int i = 0; i < P * P; ++i) {
        const double w = std::exp((D[i] - max_D) / model.time_scale[r]);
        u.W[i] = static_cast<float>(w);
        sum += w;
    }
    u.max_D = static_cast<float>(max_D);
    u.ln_sum = static_cast<float>(model.time_scale[r] * std::log(sum) + max_D);
    return u;
}

// Transit leg utilities between stations and zones, NP, n_fares, P, S, Z: station -> zone (sz) and zone -> station (zs)
struct StationLegs {
    std::vector<float> sz, zs;

    StationLegs(const Model& model, const std::vector<PurposeLogsum>& purposes) {
        const Skims& s = model.skims;
        const int64_t Z = s.Z, S = s.S, P = s.P;
        const int64_t F = model.n_fares, n_tables = model.n_purposes * F * P;
        sz.resize(n_tables * S * Z);
        zs.resize(n_tables * S * Z);
#pragma omp parallel for schedule(dynamic, 1)
        for (int64_t t = 0; t < n_tables; ++t) {
            const LegCoef& k = purposes[t / (F * P)].legs[t / P % F];
            const int64_t p = t % P, tp = s.transit_period[p];
            const int32_t N = model.n_fare_zones;
            for (int64_t l = 0; l < S; ++l) {
                const int32_t a = model.station_zone_of(l);
                const float* from = s.transit_sz + (tp * N_TRANSIT * S + l) * Z;
                const float* road = s.road_sz + ((p * N_ROAD + R_DISTANCE) * S + l) * Z;
                float* out_sz = sz.data() + (t * S + l) * Z;
                float* out_zs = zs.data() + (t * S + l) * Z;
                for (int64_t j = 0; j < Z; ++j) {
                    const int32_t b = model.zone_of(j);
                    out_sz[j] = transit_leg(from[j], from[S * Z + j], from[2 * S * Z + j], from[3 * S * Z + j], road[j], k,
                                            flat_fare(k, a, b, N));
                    const float* to = s.transit_zs + (tp * N_TRANSIT * Z + j) * S + l;
                    const float road_zs = s.road_zs[((p * N_ROAD + R_DISTANCE) * Z + j) * S + l];
                    out_zs[j] = transit_leg(to[0], to[Z * S], to[2 * Z * S], to[3 * Z * S], road_zs, k,
                                            flat_fare(k, b, a, N));
                }
            }
        }
    }
};

// The candidate stations of origin o, from a Z x count table padded with -1
inline void candidates(const int32_t* all, int count, int64_t o, std::vector<int32_t>& chosen) {
    chosen.clear();
    for (int i = 0; i < count; ++i) {
        if (all[o * count + i] >= 0) chosen.push_back(all[o * count + i]);
    }
}

// One thread's buffers and the kernel for a block of destinations of one (origin, purpose)
class LogsumWorker {
public:
    LogsumWorker(const Model& model, const std::vector<PurposeLogsum>& purposes, const StationLegs& stations)
        : model_(model), purposes_(purposes), stations_(stations), Z_(model.skims.Z), P_(model.skims.P),
          ret_road_(P_ * N_ROAD * TILE * Z_), ret_transit_(model.n_transit_periods * N_TRANSIT * TILE * Z_),
          ret_active_(2 * TILE * Z_) {
        const int k = std::max(model.k_pnr, model.k_knr);
        xo_.resize(P_ * BLOCK);
        xr_.resize(P_ * BLOCK);
        lo_.resize(k * P_ * BLOCK);
        lr_.resize(k * P_ * BLOCK);
        pnr_out_.resize(model.k_pnr * P_);
        pnr_ret_.resize(model.k_pnr * P_);
        knr_out_.resize(model.k_knr * P_);
        knr_ret_.resize(model.k_knr * P_);
        flat_out_.resize(model.n_fare_zones ? model.n_fares * Z_ : 0);
        flat_ret_.resize(flat_out_.size());
        lots_.reserve(model.k_pnr);
        drops_.reserve(model.k_knr);
    }

    // Transposes the skim columns of origins o0 .. o0 + n - 1, the return legs, into contiguous rows
    void gather(int64_t o0, int n) {
        o0_ = o0;
        const Skims& s = model_.skims;
        auto columns = [&](const float* skim, float* rows, int64_t matrices) {
            for (int64_t i = 0; i < matrices; ++i) {
                for (int64_t j = 0; j < Z_; ++j) {
                    const float* from = skim + (i * Z_ + j) * Z_ + o0;
                    for (int t = 0; t < n; ++t) rows[(i * TILE + t) * Z_ + j] = from[t];
                }
            }
        };
        columns(s.road, ret_road_.data(), P_ * N_ROAD);
        columns(s.transit, ret_transit_.data(), model_.n_transit_periods * N_TRANSIT);
        columns(s.active, ret_active_.data(), 2);
    }

    // out: Z, NP, n_fares * N_LOGSUM_SEGMENTS, Z. o must be within the gathered tile.
    void origin(int64_t o, int r, float* out) {
        o_ = o;
        t_ = static_cast<int>(o - o0_);
        r_ = r;
        station_legs();
        if (model_.n_fare_zones) flat_fare_rows();
        float* row = out + (o * model_.n_purposes + r) * model_.n_fares * N_LOGSUM_SEGMENTS * Z_;
        for (int64_t j0 = 0; j0 < Z_; j0 += BLOCK) {
            block(j0, static_cast<int>(std::min<int64_t>(BLOCK, Z_ - j0)), row);
        }
    }

private:
    const Model& model_;
    const std::vector<PurposeLogsum>& purposes_;
    const StationLegs& stations_;
    const int64_t Z_;
    const int P_;
    int64_t o0_ = 0, o_ = 0;
    int t_ = 0, r_ = 0, f_ = 0;  // f_: fare class of the transit legs
    std::vector<float> ret_road_, ret_transit_, ret_active_;
    std::vector<int32_t> lots_, drops_;                        // candidate stations of the origin
    std::vector<float> pnr_out_, pnr_ret_, knr_out_, knr_ret_;  // car legs: station, period
    std::vector<float> xo_, xr_, lo_, lr_;                     // rows of BLOCK: period, (station, period)
    std::vector<float> flat_out_, flat_ret_;  // fare class, Z: the flat fares between the origin's and every fare zone

    void station_legs() {
        const Skims& s = model_.skims;
        const LegCoef& k = purposes_[r_].legs[0];
        const int64_t S = s.S;
        candidates(model_.pnr_candidates, model_.enabled[PNR] ? model_.k_pnr : 0, o_, lots_);
        candidates(model_.knr_candidates, model_.enabled[KNR] ? model_.k_knr : 0, o_, drops_);
        for (int p = 0; p < P_; ++p) {
            for (size_t i = 0; i < lots_.size(); ++i) {
                const int64_t l = lots_[i];
                const float* out = s.road_zs + ((p * N_ROAD) * Z_ + o_) * S + l;
                const float* ret = s.road_sz + ((p * N_ROAD) * S + l) * Z_ + o_;
                pnr_out_[i * P_ + p] = car_leg(out[0], out[Z_ * S], out[2 * Z_ * S], k.access_time, k.access_km,
                                               k.access_toll);
                pnr_ret_[i * P_ + p] = car_leg(ret[0], ret[S * Z_], ret[2 * S * Z_], k.access_time, k.access_km,
                                               k.access_toll);
            }
            for (size_t i = 0; i < drops_.size(); ++i) {
                const int64_t l = drops_[i];
                knr_out_[i * P_ + p] = car_leg(s.road_zs[((p * N_ROAD) * Z_ + o_) * S + l], 0.f, 0.f, k.access_time,
                                               0.f, 0.f);
                knr_ret_[i * P_ + p] = car_leg(s.road_sz[((p * N_ROAD) * S + l) * Z_ + o_], 0.f, 0.f, k.access_time,
                                               0.f, 0.f);
            }
        }
    }

    // The flat fares of the walk-transit legs from the origin to every destination, and back
    void flat_fare_rows() {
        const int32_t N = model_.n_fare_zones, a = model_.zone_of(o_);
        for (int f = 0; f < model_.n_fares; ++f) {
            const LegCoef& k = purposes_[r_].legs[f];
            for (int64_t j = 0; j < Z_; ++j) {
                const int32_t b = model_.zone_of(j);
                flat_out_[f * Z_ + j] = flat_fare(k, a, b, N);
                flat_ret_[f * Z_ + j] = flat_fare(k, b, a, N);
            }
        }
    }

    // sum = sum over p <= q of W[p, q] xo[p] xr[q]
    void pair_sum(float* __restrict sum, int n) {
        const float* W = purposes_[r_].W.data();
        float acc[BLOCK];
        std::fill_n(sum, n, 0.f);
        for (int p = 0; p < P_; ++p) {
            std::fill_n(acc, n, 0.f);
            for (int q = p; q < P_; ++q) axpy(acc, W[p * P_ + q], xr_.data() + q * BLOCK, n);
            add_product(sum, xo_.data() + p * BLOCK, acc, n);
        }
    }

    // Mode inclusive value from the pair sum and the maxima (mo, mr) taken out of the leg exponentials at `scale`
    void inclusive(float* __restrict value, float* __restrict sum, const float* __restrict mo,
                   const float* __restrict mr, float scale, int n) {
        const float time_scale = purposes_[r_].time_scale, max_D = purposes_[r_].max_D;
        log_block(sum, n);
        for (int i = 0; i < n; ++i) value[i] = time_scale * sum[i] + scale * (mo[i] + mr[i]) + max_D;
    }

    // Inclusive value of a mode from the scaled leg utilities in xo_ and xr_
    void from_legs(float* value, int n) {
        float mo[BLOCK], mr[BLOCK], sum[BLOCK];
        exp_rows(xo_.data(), P_, n, mo);
        exp_rows(xr_.data(), P_, n, mr);
        pair_sum(sum, n);
        inclusive(value, sum, mo, mr, purposes_[r_].time_scale, n);
    }

    void car(float* value, int64_t j0, int n, float k_time, float k_km, float k_toll) {
        const Skims& s = model_.skims;
        const float inv = 1.0f / purposes_[r_].time_scale;
        for (int p = 0; p < P_; ++p) {
            const float* out = s.road + ((p * N_ROAD) * Z_ + o_) * Z_ + j0;
            const float* ret = ret_road_.data() + ((p * N_ROAD) * TILE + t_) * Z_ + j0;
            car_row(xo_.data() + p * BLOCK, out, Z_ * Z_, n, k_time * inv, k_km * inv, k_toll * inv);
            car_row(xr_.data() + p * BLOCK, ret, TILE * Z_, n, k_time * inv, k_km * inv, k_toll * inv);
        }
        from_legs(value, n);
    }

    static void car_row(float* __restrict u, const float* __restrict time, int64_t field, int n, float k_time,
                        float k_km, float k_toll) {
        const float* __restrict distance = time + field;
        const float* __restrict toll = time + 2 * field;
        for (int i = 0; i < n; ++i) u[i] = car_leg(time[i], distance[i], toll[i], k_time, k_km, k_toll);
    }

    // flat: the flat fare of each destination's fare zone, or null for that of the fare class
    static void transit_row(float* __restrict u, const float* __restrict ivt, int64_t field,
                            const float* __restrict road_km, const float* __restrict flat, int n, const LegCoef& coef,
                            float inv) {
        const LegCoef k = coef;  // a copy can't alias u, which the vectoriser has to know
        const float* __restrict wait = ivt + field;
        const float* __restrict walk = ivt + 2 * field;
        const float* __restrict boardings = ivt + 3 * field;
        if (flat) {
            for (int i = 0; i < n; ++i) {
                u[i] = transit_leg(ivt[i], wait[i], walk[i], boardings[i], road_km[i], k, flat[i]) * inv;
            }
        } else {
            for (int i = 0; i < n; ++i) {
                u[i] = transit_leg(ivt[i], wait[i], walk[i], boardings[i], road_km[i], k, k.fare_flat) * inv;
            }
        }
    }

    void walk_transit(float* value, int64_t j0, int n) {
        const Skims& s = model_.skims;
        const LegCoef& k = purposes_[r_].legs[f_];
        const float inv = 1.0f / purposes_[r_].time_scale;
        const float* flat_out = k.zone_fare ? flat_out_.data() + f_ * Z_ + j0 : nullptr;
        const float* flat_ret = k.zone_fare ? flat_ret_.data() + f_ * Z_ + j0 : nullptr;
        for (int p = 0; p < P_; ++p) {
            const int64_t tp = s.transit_period[p];
            transit_row(xo_.data() + p * BLOCK, s.transit + ((tp * N_TRANSIT) * Z_ + o_) * Z_ + j0, Z_ * Z_,
                        s.road + ((p * N_ROAD + R_DISTANCE) * Z_ + o_) * Z_ + j0, flat_out, n, k, inv);
            transit_row(xr_.data() + p * BLOCK, ret_transit_.data() + ((tp * N_TRANSIT) * TILE + t_) * Z_ + j0,
                        TILE * Z_, ret_road_.data() + ((p * N_ROAD + R_DISTANCE) * TILE + t_) * Z_ + j0, flat_ret, n, k,
                        inv);
        }
        from_legs(value, n);
    }

    void active(float* __restrict value, int field, int64_t j0, int n, float k_km, float max_km) {
        const float* __restrict out = model_.skims.active + (field * Z_ + o_) * Z_ + j0;
        const float* __restrict ret = ret_active_.data() + (field * TILE + t_) * Z_ + j0;
        const float flat = purposes_[r_].ln_sum;
        for (int i = 0; i < n; ++i) value[i] = active_leg(out[i], k_km, max_km) + active_leg(ret[i], k_km, max_km) + flat;
    }

    // Rows (station, period) of scaled leg utilities: (car access + transit leg + extra) / lot_scale
    void station_rows(float* rows, const std::vector<int32_t>& stations, const std::vector<float>& car,
                      const std::vector<float>& transit, const double* daily_cost, int64_t j0, int n) {
        const Skims& s = model_.skims;
        const float inv = 1.0f / purposes_[r_].lot_scale;
        const double cost = model_.mode_terms[r_ * N_TERMS + COST];
        for (size_t i = 0; i < stations.size(); ++i) {
            const int64_t l = stations[i];
            const float extra =
                daily_cost ? static_cast<float>(cost * daily_cost[l] + model_.shadow_price[l]) : 0.f;
            for (int p = 0; p < P_; ++p) {
                const int64_t table = (r_ * model_.n_fares + f_) * P_ + p;
                const float* __restrict leg = transit.data() + (table * s.S + l) * Z_ + j0;
                float* __restrict u = rows + (i * P_ + p) * BLOCK;
                const float fixed = car[i * P_ + p] + extra;
                for (int jj = 0; jj < n; ++jj) u[jj] = (leg[jj] + fixed) * inv;
            }
        }
    }

    void kiss_and_ride(float* value, int64_t j0, int n) {
        const PurposeLogsum& u = purposes_[r_];
        const int rows = static_cast<int>(drops_.size()) * P_;
        const float theta = u.lot_scale / u.time_scale;
        // Each leg's station logsum, raised to the pair level
        auto leg = [&](const std::vector<float>& car, const std::vector<float>& transit, float* x, float* m) {
            station_rows(lo_.data(), drops_, car, transit, nullptr, j0, n);
            exp_rows(lo_.data(), rows, n, m);
            for (int p = 0; p < P_; ++p) {
                float* row = x + p * BLOCK;
                std::fill_n(row, n, 0.f);
                for (size_t s = 0; s < drops_.size(); ++s) axpy(row, 1.f, lo_.data() + (s * P_ + p) * BLOCK, n);
                pow_block(row, theta, n);
            }
        };
        float mo[BLOCK], mr[BLOCK], sum[BLOCK];
        leg(knr_out_, stations_.sz, xo_.data(), mo);
        leg(knr_ret_, stations_.zs, xr_.data(), mr);
        pair_sum(sum, n);
        inclusive(value, sum, mo, mr, u.lot_scale, n);
    }

    void park_and_ride(float* value, int64_t j0, int n) {
        const PurposeLogsum& u = purposes_[r_];
        const int rows = static_cast<int>(lots_.size()) * P_;
        const float theta = u.lot_scale / u.time_scale;
        float mo[BLOCK], mr[BLOCK], sum[BLOCK], acc[BLOCK];
        station_rows(lo_.data(), lots_, pnr_out_, stations_.sz, nullptr, j0, n);
        station_rows(lr_.data(), lots_, pnr_ret_, stations_.zs, model_.daily_cost, j0, n);
        exp_rows(lo_.data(), rows, n, mo);
        exp_rows(lr_.data(), rows, n, mr);
        std::fill_n(sum, n, 0.f);
        for (int p = 0; p < P_; ++p) {
            for (int q = p; q < P_; ++q) {
                std::fill_n(acc, n, 0.f);
                for (size_t l = 0; l < lots_.size(); ++l) {
                    add_product(acc, lo_.data() + (l * P_ + p) * BLOCK, lr_.data() + (l * P_ + q) * BLOCK, n);
                }
                pow_block(acc, theta, n);
                axpy(sum, u.W[p * P_ + q], acc, n);
            }
        }
        inclusive(value, sum, mo, mr, u.lot_scale, n);
    }

    void block(int64_t j0, int n, float* out) {
        const PurposeLogsum& u = purposes_[r_];
        const LegCoef& k = u.legs[0];
        const uint8_t* on = model_.enabled;
        float mode[N_MODES][BLOCK];  // inclusive value of each mode, over its nest scale
        for (int m = 0; m < N_MODES; ++m) std::fill_n(mode[m], n, -INF);
        if (on[CAR_DRIVER]) car(mode[CAR_DRIVER], j0, n, k.car_time, k.car_km, k.car_toll);
        if (on[CAR_PASSENGER]) car(mode[CAR_PASSENGER], j0, n, k.passenger_time, k.passenger_km, k.passenger_toll);
        if (on[WALK]) active(mode[WALK], 0, j0, n, k.walk_km, k.max_walk_km);
        if (on[BIKE]) active(mode[BIKE], 1, j0, n, k.bike_km, k.max_bike_km);
        const double* __restrict parking = model_.parking_cost + j0;
        const float share = u.parking;
        float* __restrict driver = mode[CAR_DRIVER];
        for (int i = 0; i < n; ++i) driver[i] += share * static_cast<float>(parking[i]);
        for (int m : {CAR_DRIVER, CAR_PASSENGER, WALK, BIKE}) over_nest_scale(mode[m], m, n);

        // The fare classes differ in the transit modes only
        for (f_ = 0; f_ < model_.n_fares; ++f_) {
            if (on[WALK_TRANSIT]) walk_transit(mode[WALK_TRANSIT], j0, n);
            if (!lots_.empty()) park_and_ride(mode[PNR], j0, n);
            if (!drops_.empty()) kiss_and_ride(mode[KNR], j0, n);
            for (int m : {WALK_TRANSIT, PNR, KNR}) over_nest_scale(mode[m], m, n);
            root(mode, n, out + f_ * N_LOGSUM_SEGMENTS * Z_ + j0);
        }
    }

    void over_nest_scale(float* value, int m, int n) {
        const float inv = 1.0f / purposes_[r_].nest_scale[MODE_NEST[m]];
        for (int i = 0; i < n; ++i) value[i] *= inv;
    }

    // Nests and root, per segment. A mode's constant, or -inf where the segment can't use it, is added before the
    // largest of the nest is taken out: the exponential of a large constant overflows
    void root(const float (&mode)[N_MODES][BLOCK], int n, float* out) {
        const PurposeLogsum& u = purposes_[r_];
        float nests[N_MODES][BLOCK], offset[N_NESTS][BLOCK], value[N_NESTS][BLOCK], best[BLOCK], sum[BLOCK];
        for (int s = 0; s < N_LOGSUM_SEGMENTS; ++s) {
            for (int nest = 0; nest < N_NESTS; ++nest) std::fill_n(offset[nest], n, LOWEST);
            for (int m = 0; m < N_MODES; ++m) {
                const float asc = u.asc[s][m];
                for (int i = 0; i < n; ++i) nests[m][i] = mode[m][i] + asc;
                max_into(offset[MODE_NEST[m]], nests[m], n);
            }
            for (int m = 0; m < N_MODES; ++m) {
                axpy(nests[m], -1.f, offset[MODE_NEST[m]], n);
                exp_block(nests[m], n);
            }
            std::fill_n(best, n, LOWEST);
            for (int nest = 0; nest < N_NESTS; ++nest) {
                std::fill_n(value[nest], n, 0.f);
                for (int m = 0; m < N_MODES; ++m) {
                    if (MODE_NEST[m] == nest) axpy(value[nest], 1.f, nests[m], n);
                }
                log_block(value[nest], n);
                const float scale = u.nest_scale[nest];
                for (int i = 0; i < n; ++i) value[nest][i] = scale * (value[nest][i] + offset[nest][i]);
                max_into(best, value[nest], n);
            }
            std::fill_n(sum, n, 0.f);
            for (int nest = 0; nest < N_NESTS; ++nest) {
                axpy(value[nest], -1.f, best, n);
                exp_block(value[nest], n);
                axpy(sum, 1.f, value[nest], n);
            }
            log_block(sum, n);
            float* __restrict row = out + s * Z_;
            for (int i = 0; i < n; ++i) row[i] = sum[i] + best[i];
        }
    }
};

inline void destination_logsums(const Model& model, float* out) {
    const std::vector<float> zone_fares = zone_fare_utilities(model);
    std::vector<PurposeLogsum> purposes;
    for (int r = 0; r < model.n_purposes; ++r) purposes.push_back(purpose_logsum(model, r, zone_fares));
    const StationLegs stations(model, purposes);
    const int64_t Z = model.skims.Z;
    // A workspace per thread, allocated here: an exception cannot leave a parallel region
    std::vector<LogsumWorker> workers;
    workers.reserve(omp_get_max_threads());
    for (int i = 0; i < omp_get_max_threads(); ++i) workers.emplace_back(model, purposes, stations);
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t o0 = 0; o0 < Z; o0 += TILE) {
        LogsumWorker& worker = workers[omp_get_thread_num()];
        const int n = static_cast<int>(std::min<int64_t>(TILE, Z - o0));
        worker.gather(o0, n);
        for (int r = 0; r < model.n_purposes; ++r) {
            for (int t = 0; t < n; ++t) worker.origin(o0 + t, r, out);
        }
    }
}

// ---- Tour simulation ----

// Tours of a person are contiguous and in scheduling order
struct Tours {
    int64_t n;
    const int64_t* person_id;
    const int8_t* purpose;
    const int8_t* instance;
    const int32_t* origin;
    const int32_t* destination;
    const int8_t* person_type;
    const int8_t* segment;
    const uint8_t* can_drive;
    const double* person_terms;  // n, 7; may be null
};

struct DrawKeys {
    uint64_t seed, step_mode, step_lot, step_knr, step_hours;
    const int64_t* purpose_code;  // NP
    const int64_t* mode_code;     // 7
    const int64_t* station_id;    // S
    int64_t node_base;
};

struct Choices {
    int8_t *mode, *out_period, *ret_period, *out_hour, *ret_hour;
    int32_t *lot, *knr_out, *knr_ret;
};

// ln sum exp(x), -inf when every x is; share, if given, receives each term's part of the sum
inline double log_sum_exp(const double* x, int n, double* share = nullptr) {
    double top = NEG_INF;
    for (int i = 0; i < n; ++i) top = std::max(top, x[i]);
    if (top == NEG_INF) {
        if (share) std::fill_n(share, n, 0.0);
        return NEG_INF;
    }
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const double e = std::exp(x[i] - top);
        sum += e;
        if (share) share[i] = e;
    }
    if (share) {
        for (int i = 0; i < n; ++i) share[i] /= sum;
    }
    return top + std::log(sum);
}

// What all tours share: period pairs, the choice tree, hour pair tables and leg coefficients
struct TourSetup {
    static constexpr int N_NODES = N_NESTS + N_MODES;
    int P, n_pairs, n_leaves, n_sums;  // n_sums: expected outputs of one purpose
    std::vector<float> zone_fares;  // of zone_fare_utilities, which legs point into
    std::vector<int> pair_p, pair_q;
    std::vector<LegCoef> legs;                 // NP, person types
    std::vector<double> lambda;                // NP, N_NODES
    std::vector<int32_t> parent;               // n_leaves + N_NODES
    std::vector<uint64_t> leaf_key, node_key;  // n_leaves, N_NODES
    std::vector<HourPairs> hours;              // NP, person types
    std::vector<double> free_D;                // NP, person types, P, P

    TourSetup(const Model& model, const DrawKeys& keys) : P(model.skims.P), n_pairs(P * (P + 1) / 2),
                                                           n_leaves(N_MODES * n_pairs),
                                                           n_sums(N_MODES + n_pairs + 2 * HOURS),
                                                           zone_fares(zone_fare_utilities(model)) {
        for (int p = 0; p < P; ++p) {
            for (int q = p; q < P; ++q) {
                pair_p.push_back(p);
                pair_q.push_back(q);
            }
        }
        // Nodes: the three nests, then one per mode
        for (int m = 0; m < N_MODES; ++m) parent.insert(parent.end(), n_pairs, N_NESTS + m);
        parent.insert(parent.end(), N_NESTS, -1);
        parent.insert(parent.end(), MODE_NEST, MODE_NEST + N_MODES);
        // A leaf's id depends only on its mode and periods: its error stays when other modes are disabled
        for (int m = 0; m < N_MODES; ++m) {
            for (int k = 0; k < n_pairs; ++k) {
                leaf_key.push_back(alt_key(10000 * keys.mode_code[m] + 100 * pair_p[k] + pair_q[k]));
            }
        }
        for (int nest = 0; nest < N_NESTS; ++nest) node_key.push_back(alt_key(keys.node_base + 100 + nest));
        for (int m = 0; m < N_MODES; ++m) node_key.push_back(alt_key(keys.node_base + keys.mode_code[m]));
        const int types = model.n_person_types;
        hours.resize(model.n_purposes * types);
        free_D.resize(model.n_purposes * types * P * P);
        for (int r = 0; r < model.n_purposes; ++r) {
            lambda.insert(lambda.end(), model.nest_scale + r * N_NESTS, model.nest_scale + (r + 1) * N_NESTS);
            lambda.insert(lambda.end(), N_MODES, model.time_scale[r]);
            for (int t = 0; t < types; ++t) {
                const int i = r * types + t;
                legs.push_back(fare_class_legs(model, r, model.fare_class[t], zone_fares));
                hours[i].set(model.out_hour_type + i * HOURS, model.ret_hour_type + i * HOURS,
                             model.duration_type + i * HOURS, model.time_scale[r]);
                departure_terms(hours[i], Window(), model.hour_period, P, free_D.data() + i * P * P);
            }
        }
    }
};

class TourWorker {
public:
    TourWorker(const Model& model, const Tours& tours, const DrawKeys& keys, const TourSetup& setup,
               const Choices& choices)
        : model_(model), tours_(tours), keys_(keys), setup_(setup), choices_(choices), P_(setup.P), D_(P_ * P_ + SPARE),
          out_(N_MODES * P_ + SPARE), ret_(N_MODES * P_ + SPARE), pnr_out_(model.k_pnr * P_ + SPARE),
          pnr_ret_(model.k_pnr * P_ + SPARE), knr_out_(model.k_knr * P_ + SPARE), knr_ret_(model.k_knr * P_ + SPARE),
          lot_cost_(model.k_pnr + SPARE), station_(std::max(model.k_pnr, model.k_knr * model.k_knr) + SPARE),
          V_(setup.n_leaves + SPARE), scaled_(setup.n_pairs + SPARE), share_(setup.n_leaves + SPARE),
          lot_share_(model.k_pnr * setup.n_pairs + SPARE), per_E_(P_ * P_ + SPARE), lot_key_(model.k_pnr + SPARE),
          knr_key_(model.k_knr * model.k_knr + SPARE), pick_(2 * setup.n_pairs + 2 * SPARE) {
        // The threads' workers are allocated together and write to these for every tour: without the spare room two
        // of them would write to one cache line, and wait for each other
        lots_.reserve(model.k_pnr + 2 * SPARE);
        drops_.reserve(model.k_knr + 2 * SPARE);
    }

    // All tours of one person, rows first .. last - 1. lot_use: S sums. expected: NP * n_sums sums, or null.
    void person(int64_t first, int64_t last, double* lot_use, double* expected) {
        Window window;
        bool busy = false;
        for (int64_t i = first; i < last; ++i) busy = tour(i, window, busy, lot_use, expected) || busy;
    }

private:
    const Model& model_;
    const Tours& tours_;
    const DrawKeys& keys_;
    const TourSetup& setup_;
    const Choices& choices_;
    const int P_;
    std::vector<double> D_, out_, ret_, pnr_out_, pnr_ret_, knr_out_, knr_ret_, lot_cost_, station_, V_, scaled_;
    std::vector<double> share_, lot_share_, per_E_;
    std::vector<uint64_t> lot_key_, knr_key_;  // alternative keys of the lots and of the station pairs
    std::vector<int32_t> pick_;  // the lot, then the station pair, drawn for each period pair
    std::vector<int32_t> lots_, drops_;

    // Leg utilities of one tour, by mode (or candidate station) and period
    void legs(const LegCoef& k, int r, int64_t o, int64_t d) {
        const Skims& s = model_.skims;
        const int64_t Z = s.Z, S = s.S, ZZ = Z * Z, ZS = Z * S;
        const int32_t N = model_.n_fare_zones, a = model_.zone_of(o), b = model_.zone_of(d);
        const float flat[2] = {flat_fare(k, a, b, N), flat_fare(k, b, a, N)};  // out and back
        for (int p = 0; p < P_; ++p) {
            const int64_t tp = s.transit_period[p];
            for (int back = 0; back < 2; ++back) {
                const int64_t cell = back ? d * Z + o : o * Z + d;
                const float* road = s.road + (p * N_ROAD) * ZZ + cell;
                const float* transit = s.transit + (tp * N_TRANSIT) * ZZ + cell;
                double* u = back ? ret_.data() : out_.data();
                u[CAR_DRIVER * P_ + p] =
                    car_leg(road[0], road[ZZ], road[2 * ZZ], k.car_time, k.car_km, k.car_toll);
                u[CAR_PASSENGER * P_ + p] = car_leg(road[0], road[ZZ], road[2 * ZZ], k.passenger_time, k.passenger_km,
                                                    k.passenger_toll);
                u[WALK_TRANSIT * P_ + p] =
                    transit_leg(transit[0], transit[ZZ], transit[2 * ZZ], transit[3 * ZZ], road[ZZ], k, flat[back]);
                u[WALK * P_ + p] = active_leg(s.active[cell], k.walk_km, k.max_walk_km);
                u[BIKE * P_ + p] = active_leg(s.active[ZZ + cell], k.bike_km, k.max_bike_km);
            }
            // Station legs: car between the home zone and the station, transit between the station and d
            for (size_t i = 0; i < lots_.size() + drops_.size(); ++i) {
                const bool pnr = i < lots_.size();
                const int64_t l = pnr ? lots_[i] : drops_[i - lots_.size()];
                const float* car_out = s.road_zs + (p * N_ROAD) * ZS + o * S + l;
                const float* car_ret = s.road_sz + (p * N_ROAD) * ZS + l * Z + o;
                const float* pt_out = s.transit_sz + (tp * N_TRANSIT) * ZS + l * Z + d;
                const float* pt_ret = s.transit_zs + (tp * N_TRANSIT) * ZS + d * S + l;
                const int32_t c = model_.station_zone_of(l);
                const double to_d = transit_leg(pt_out[0], pt_out[ZS], pt_out[2 * ZS], pt_out[3 * ZS],
                                                s.road_sz[(p * N_ROAD + R_DISTANCE) * ZS + l * Z + d], k,
                                                flat_fare(k, c, b, N));
                const double from_d = transit_leg(pt_ret[0], pt_ret[ZS], pt_ret[2 * ZS], pt_ret[3 * ZS],
                                                  s.road_zs[(p * N_ROAD + R_DISTANCE) * ZS + d * S + l], k,
                                                  flat_fare(k, b, c, N));
                if (pnr) {
                    pnr_out_[i * P_ + p] = to_d + car_leg(car_out[0], car_out[ZS], car_out[2 * ZS], k.access_time,
                                                          k.access_km, k.access_toll);
                    pnr_ret_[i * P_ + p] = from_d + car_leg(car_ret[0], car_ret[ZS], car_ret[2 * ZS], k.access_time,
                                                            k.access_km, k.access_toll);
                } else {
                    const size_t j = i - lots_.size();
                    knr_out_[j * P_ + p] = to_d + car_leg(car_out[0], 0.f, 0.f, k.access_time, 0.f, 0.f);
                    knr_ret_[j * P_ + p] = from_d + car_leg(car_ret[0], 0.f, 0.f, k.access_time, 0.f, 0.f);
                }
            }
        }
        for (size_t i = 0; i < lots_.size(); ++i) {
            const int64_t l = lots_[i];
            lot_cost_[i] = model_.mode_terms[r * N_TERMS + COST] * model_.daily_cost[l] + model_.shadow_price[l];
        }
    }

    // Returns whether a tour was placed in the person's day
    bool tour(int64_t i, Window& window, bool busy, double* lot_use, double* expected) {
        const int r = tours_.purpose[i], type = tours_.person_type[i], segment = tours_.segment[i];
        const int64_t o = tours_.origin[i], d = tours_.destination[i];
        const int table = r * model_.n_person_types + type;
        const HourPairs& hours = setup_.hours[table];
        const double* D = setup_.free_D.data() + table * P_ * P_;
        if (busy) {
            departure_terms(hours, window, model_.hour_period, P_, D_.data());
            D = D_.data();
        }

        double constant[N_MODES];
        for (int m = 0; m < N_MODES; ++m) {
            const bool no_car = segment == 0 || !tours_.can_drive[i];
            constant[m] = model_.enabled[m] && !(no_car && car_dependent(m))
                              ? model_.asc[(r * N_SEGMENTS + segment) * N_MODES + m]
                              : NEG_INF;
            if (tours_.person_terms) constant[m] += tours_.person_terms[i * N_MODES + m];
        }
        const double* c = model_.mode_terms + r * N_TERMS;
        constant[CAR_DRIVER] += c[COST] * c[PARKING_SHARE] * model_.parking_cost[d];

        candidates(model_.pnr_candidates, model_.enabled[PNR] ? model_.k_pnr : 0, o, lots_);
        candidates(model_.knr_candidates, model_.enabled[KNR] ? model_.k_knr : 0, o, drops_);
        legs(setup_.legs[table], r, o, d);

        const int n_pairs = setup_.n_pairs, n_lots = static_cast<int>(lots_.size());
        const double lot_scale = model_.lot_scale[r];
        // Kiss-and-ride: each leg's logsum over its own station, in the mode's rows of out_ and ret_
        for (int p = 0; p < P_; ++p) {
            for (int back = 0; back < 2; ++back) {
                const std::vector<double>& leg = back ? knr_ret_ : knr_out_;
                for (size_t s = 0; s < drops_.size(); ++s) station_[s] = leg[s * P_ + p] / lot_scale;
                (back ? ret_ : out_)[KNR * P_ + p] =
                    lot_scale * log_sum_exp(station_.data(), static_cast<int>(drops_.size()));
            }
        }
        for (int m = 0; m < N_MODES; ++m) {
            double* V = V_.data() + m * n_pairs;
            for (int k = 0; k < n_pairs; ++k) {
                const int p = setup_.pair_p[k], q = setup_.pair_q[k];
                double legs_pq;
                if (m == PNR) {
                    for (int l = 0; l < n_lots; ++l) {
                        station_[l] = (pnr_out_[l * P_ + p] + pnr_ret_[l * P_ + q] + lot_cost_[l]) / lot_scale;
                    }
                    legs_pq = lot_scale * log_sum_exp(station_.data(), n_lots, lot_share_.data() + k * n_lots);
                } else {
                    legs_pq = out_[m * P_ + p] + ret_[m * P_ + q];
                }
                V[k] = constant[m] + D[p * P_ + q] + legs_pq;
            }
        }

        const uint64_t pid = tours_.person_id[i];
        const uint64_t code = keys_.purpose_code[r], instance = tours_.instance[i];
        auto chooser = [&](uint64_t step) { return chooser_key(keys_.seed, step, pid, code, instance); };
        const Tree tree{setup_.n_leaves, TourSetup::N_NODES, setup_.parent.data(),
                        setup_.lambda.data() + r * TourSetup::N_NODES, setup_.node_key.data()};
        double cum[TourSetup::N_NODES];

        // The period pairs of park-and-ride and kiss-and-ride are nests of lots and of (outbound, return) station pairs,
        // so that these are alternatives of the one maximisation too. Each period pair has its own chooser key
        const int n_drops = static_cast<int>(drops_.size());
        for (int l = 0; l < n_lots; ++l) lot_key_[l] = alt_key(keys_.station_id[lots_[l]]);
        for (int a = 0; a < n_drops; ++a) {
            const uint64_t first = alt_key(keys_.station_id[drops_[a]]);
            for (int b = 0; b < n_drops; ++b) {
                knr_key_[a * n_drops + b] = alt_key(static_cast<int64_t>(first + keys_.station_id[drops_[b]]));
            }
        }
        const uint64_t lot_chooser = chooser(keys_.step_lot), knr_chooser = chooser(keys_.step_knr);
        auto below = [&](int32_t j, double floor, double& u) {
            const int m = j < KNR * n_pairs ? PNR : KNR, k = j - m * n_pairs;  // without dividing: every leaf asks
            if (k < 0 || k >= n_pairs) return false;
            const int p = setup_.pair_p[k], q = setup_.pair_q[k];
            const double base = constant[m] + D[p * P_ + q];
            if (m == PNR) {
                for (int l = 0; l < n_lots; ++l) {
                    station_[l] = base + pnr_out_[l * P_ + p] + pnr_ret_[l * P_ + q] + lot_cost_[l];
                }
            } else {
                for (int a = 0; a < n_drops; ++a) {
                    for (int b = 0; b < n_drops; ++b) {
                        station_[a * n_drops + b] = base + knr_out_[a * P_ + p] + knr_ret_[b * P_ + q];
                    }
                }
            }
            u = draw_nest(station_.data(), m == PNR ? lot_key_.data() : knr_key_.data(),
                          m == PNR ? n_lots : n_drops * n_drops, lot_scale, model_.time_scale[r],
                          mix64((m == PNR ? lot_chooser : knr_chooser) ^ setup_.leaf_key[j]), alt_key(keys_.node_base),
                          floor, pick_[(m == KNR) * n_pairs + k]);
            return true;
        };
        const int32_t leaf =
            draw_tree(tree, V_.data(), nullptr, setup_.leaf_key.data(), chooser(keys_.step_mode), cum, below);

        // the probabilities cost as much as the utilities, so only the tours that need them get them
        if (expected || (n_lots && constant[PNR] != NEG_INF)) {
            double* sums = expected ? expected + r * setup_.n_sums : nullptr;
            probabilities(r, hours, window, D, lot_use, sums);
        }

        int mode = -1, p = -1, q = -1, h_out = -1, h_ret = -1, lot = -1, knr_out = -1, knr_ret = -1;
        if (leaf >= 0) {
            mode = leaf / n_pairs;
            p = setup_.pair_p[leaf % n_pairs];
            q = setup_.pair_q[leaf % n_pairs];
            if (mode == PNR) {
                lot = lots_[pick_[leaf % n_pairs]];
            } else if (mode == KNR) {
                const int32_t drawn = pick_[n_pairs + leaf % n_pairs];
                knr_out = drops_[drawn / n_drops];
                knr_ret = drops_[drawn % n_drops];
            }
            const uint64_t key = chooser(keys_.step_hours);  // MNL over the free hour pairs on X
            double best = NEG_INF;
            for (int h1 = 0; h1 < HOURS; ++h1) {
                if (model_.hour_period[h1] != p) continue;
                for (int h2 = h1; h2 < HOURS; ++h2) {
                    if (model_.hour_period[h2] != q || !window.has(h1, h2)) continue;
                    const double v = hours.X[h1 * HOURS + h2] + gumbel(key, alt_key(h1 * HOURS + h2));
                    if (v > best) {
                        best = v;
                        h_out = h1;
                        h_ret = h2;
                    }
                }
            }
            window.block(h_out, h_ret);
        }
        choices_.mode[i] = static_cast<int8_t>(mode);
        choices_.out_period[i] = static_cast<int8_t>(p);
        choices_.ret_period[i] = static_cast<int8_t>(q);
        choices_.out_hour[i] = static_cast<int8_t>(h_out);
        choices_.ret_hour[i] = static_cast<int8_t>(h_ret);
        choices_.lot[i] = lot;
        choices_.knr_out[i] = knr_out;
        choices_.knr_ret[i] = knr_ret;
        return leaf >= 0;
    }

    // The tour's nested logit probabilities: those of its lots are added to lot_use and, unless sums is null, those of
    // its modes, period pairs, outbound hours and return hours to sums
    void probabilities(int r, const HourPairs& hours, const Window& window, const double* D, double* lot_use,
                       double* sums) {
        const int n_pairs = setup_.n_pairs, n_lots = static_cast<int>(lots_.size());
        const double* lambda = setup_.lambda.data() + r * TourSetup::N_NODES;
        const double time_scale = model_.time_scale[r];
        double pairs[N_MODES], scaled_mode[N_MODES], nest_sum[N_NESTS], nest_value[N_NESTS], p_mode[N_MODES];
        for (int m = 0; m < N_MODES; ++m) {
            for (int k = 0; k < n_pairs; ++k) scaled_[k] = V_[m * n_pairs + k] / time_scale;
            pairs[m] = log_sum_exp(scaled_.data(), n_pairs, share_.data() + m * n_pairs);
            scaled_mode[m] = time_scale * pairs[m] / lambda[MODE_NEST[m]];
        }
        for (int nest = 0; nest < N_NESTS; ++nest) {
            double in_nest[N_MODES];
            for (int m = 0; m < N_MODES; ++m) in_nest[m] = MODE_NEST[m] == nest ? scaled_mode[m] : NEG_INF;
            nest_sum[nest] = log_sum_exp(in_nest, N_MODES);
            nest_value[nest] = lambda[nest] * nest_sum[nest];
        }
        const double root = log_sum_exp(nest_value, N_NESTS);
        for (int m = 0; m < N_MODES; ++m) {
            const int nest = MODE_NEST[m];
            p_mode[m] = pairs[m] == NEG_INF ? 0.0 : std::exp(nest_value[nest] - root + scaled_mode[m] - nest_sum[nest]);
        }
        for (int l = 0; l < n_lots; ++l) {
            double in_pnr = 0.0;
            for (int k = 0; k < n_pairs; ++k) in_pnr += share_[PNR * n_pairs + k] * lot_share_[k * n_lots + l];
            lot_use[lots_[l]] += p_mode[PNR] * in_pnr;
        }
        if (!sums) return;

        double* pair_sums = sums + N_MODES;
        for (int m = 0; m < N_MODES; ++m) sums[m] += p_mode[m];
        for (int k = 0; k < n_pairs; ++k) {
            double p_pair = 0.0;
            for (int m = 0; m < N_MODES; ++m) p_pair += p_mode[m] * share_[m * n_pairs + k];
            pair_sums[k] += p_pair;
            // the pair's probability per unit of E of its free hour pairs
            const int pq = setup_.pair_p[k] * P_ + setup_.pair_q[k];
            per_E_[pq] = p_pair > 0.0 ? p_pair * std::exp(hours.top - D[pq] / time_scale) : 0.0;
        }
        double* out_sums = pair_sums + n_pairs;
        double* ret_sums = out_sums + HOURS;
        for (int h1 = 0; h1 < HOURS; ++h1) {
            for (int h2 = h1; h2 < HOURS; ++h2) {
                if (!window.has(h1, h2)) continue;
                const int pq = model_.hour_period[h1] * P_ + model_.hour_period[h2];
                const double p_hours = per_E_[pq] * hours.E[h1 * HOURS + h2];
                out_sums[h1] += p_hours;
                ret_sums[h2] += p_hours;
            }
        }
    }
};

// lot_use: S sums of the tours' probabilities of parking at each station
// expected: NP rows of 7 mode sums, the period pair sums, 24 outbound and 24 return hour sums, or null
inline void simulate_tours(const Model& model, const Tours& tours, const DrawKeys& keys, const Choices& choices,
                           double* lot_use, double* expected) {
    const TourSetup setup(model, keys);
    std::vector<int64_t> first;
    for (int64_t i = 0; i < tours.n; ++i) {
        if (i == 0 || tours.person_id[i] != tours.person_id[i - 1]) first.push_back(i);
    }
    const int64_t n_persons = static_cast<int64_t>(first.size());
    first.push_back(tours.n);
    // Persons by home zone (a counting sort), so that consecutive ones read the same skim rows, which is several times
    // faster than in the given order
    std::vector<int64_t> order(n_persons), next(model.skims.Z + 1, 0);
    for (int64_t h = 0; h < n_persons; ++h) ++next[tours.origin[first[h]] + 1];
    std::partial_sum(next.begin(), next.end(), next.begin());
    for (int64_t h = 0; h < n_persons; ++h) order[next[tours.origin[first[h]]]++] = h;
    // Sums are kept per block of persons and added up in block order: the same rounding for any number of threads
    const int64_t n_blocks = (n_persons + PERSON_BLOCK - 1) / PERSON_BLOCK;
    const int64_t S = model.skims.S;
    const int64_t width = S + (expected ? model.n_purposes * setup.n_sums : 0);
    std::vector<double> partial(n_blocks * width, 0.0);
    std::vector<TourWorker> workers;  // per thread, allocated here as in destination_logsums
    workers.reserve(omp_get_max_threads());
    for (int i = 0; i < omp_get_max_threads(); ++i) workers.emplace_back(model, tours, keys, setup, choices);
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t b = 0; b < n_blocks; ++b) {
        TourWorker& worker = workers[omp_get_thread_num()];
        double* sums = partial.data() + b * width;
        const int64_t end = std::min(n_persons, (b + 1) * PERSON_BLOCK);
        for (int64_t h = b * PERSON_BLOCK; h < end; ++h) {
            worker.person(first[order[h]], first[order[h] + 1], sums, expected ? sums + S : nullptr);
        }
    }
    std::fill_n(lot_use, S, 0.0);
    if (expected) std::fill_n(expected, width - S, 0.0);
    for (int64_t b = 0; b < n_blocks; ++b) {
        for (int64_t i = 0; i < width; ++i) (i < S ? lot_use[i] : expected[i - S]) += partial[b * width + i];
    }
}

}  // namespace simpletour
