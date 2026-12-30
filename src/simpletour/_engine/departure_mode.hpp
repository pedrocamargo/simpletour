// Departure time and tour mode, one nested logit per purpose: root -> nests, of any depth -> mode -> period pair
// (p, q), p <= q, with the stations of the station-access modes under their leaves: the lots of a parked mode, the same
// both ways, and the (outbound, return) station pairs of a dropped one.
//
// The modes are the rows of a table (Modes), each of a kind of los.hpp with its own skims and nest. The loops over the
// modes take them grouped by kind and call the kind's code, whose loops over destinations or periods are today's.
//
// destination_logsums: the root logsum for every (origin, purpose, logsum segment, destination), by decomposition. The
// segments are repeated for every fare class, which has a fare on each transit group and shares the other legs, and
// those of the fare classes for every VoT band, which has a cost coefficient of its own and shares the walk and bike
// legs. Per mode, the pair sum is exp(D[p, q] / time_scale) times the exponentials of the outbound leg in p and the
// return leg in q. It is computed in single precision over blocks of destinations, in loops the compiler vectorises.
//
// An hourly parking charge is a term of every hour pair of a car driver, by the hours between the two departures: a
// duration term that depends on the destination. A car driver's exp(D[p, q] / time_scale) then does too.
//
// A mode may shift the purpose's hour terms. Its D, and the hour pairs that it draws, are then its own.
//
// simulate_tours: every leaf of one tour's tree, its draws and, where a lot can be used or on request, its
// probabilities.
//
// observed_tours: the same leaves of observed tours, split into what each utility term multiplies and the rest, for
// estimation.
//
// The cost of a purpose with a log term, an income factor or distance damping (Money) is taken out of the leg
// coefficients, which keep the other terms, and added payment by payment: each car leg's driving cost and tolls, each
// transit fare, the parking and the lot.
#pragma once

#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

#include "los.hpp"
#include "rng.hpp"
#include "tree.hpp"

#ifdef _MSC_VER
#include <xmmintrin.h>
#endif

namespace simpletour {

constexpr int BLOCK = 64;         // destinations per vector block
constexpr int TILE = 8;           // origins whose return-leg skim columns are gathered together
constexpr int STRIP = 512;        // destinations gathered at a time for a tile, a multiple of BLOCK
constexpr int PERSON_BLOCK = 256;  // persons per unit of work and of fixed-order reduction
constexpr int SPARE = 16;          // doubles left unused at the end of each buffer of a TourWorker
constexpr float LOWEST = -1e30f;  // starting value of maxima: exp(-inf - LOWEST) = 0
constexpr double NEG_INF = -std::numeric_limits<double>::infinity();

// The modes, one row each, and the nests above them, listed parents first. A mode's row is its position in the
// outputs, the constants and the person terms.
struct Modes {
    int32_t n, n_nests;
    const int8_t* kind;      // n, Kind
    const int32_t* transit;  // n, transit skim group of a mode with transit legs
    const int32_t* nest;     // n, the mode's nest; -1 under the root
    const int64_t* code;     // n, of the keyed draws of the mode's node and leaves
    const double* speed_kmh;  // n, of a walk or bike mode, or of the bike leg of bike-and-ride
    const double* max_km;     // n, the range of a walk or bike mode, or of the bike leg of bike-and-ride
    const int64_t* at;       // n, where a station-access mode's (Z, k) candidates start in Model::candidates
    const int32_t* k;        // n, candidates per zone of a station-access mode
    const uint8_t* priced;   // n, 1 for a parked mode with a capacity, whose lots are priced
    const int32_t* nest_parent;  // n_nests, nest; -1 for the root
    const int64_t* nest_code;    // n_nests, of the keyed draws of the nest's node

    bool stations(int m) const { return kind[m] == PARK_AND_RIDE || kind[m] == KISS_AND_RIDE || parks(m); }
    // Leaves a vehicle at the station: one station both ways, with the lot's daily cost and capacity price
    bool parks(int m) const { return kind[m] == PARK_AND_RIDE || kind[m] == BIKE_AND_RIDE; }
    // Needs a person who can drive, in a household with a car
    bool drives(int m) const { return kind[m] == CAR_DRIVER || kind[m] == PARK_AND_RIDE; }
    // The active skim field of a walk or bike mode: walk or bike distance
    int field(int m) const { return kind[m] == WALK ? 0 : 1; }
};

// A purpose's cost where it isn't linear with one coefficient. What is paid, in currency, is
// linear * paid + log * ln(1 + paid), damped by the road distance: (max(km, dmin) / d0) ^ -alpha, and by 1
// without a road path
struct Money {
    double linear, log, alpha, d0, dmin;

    double utility(double paid) const { return linear * paid + log * std::log1p(paid); }
    double damp(double km) const {
        return alpha != 0.0 && km < INF ? std::pow(std::max(km, dmin) / d0, -alpha) : 1.0;
    }
};

// A fare class has a fare on every transit group: the fare rows are (fare class, transit group), f * groups + g. A VoT
// band is an income band with a cost coefficient of its own: the logsum segments are (band, fare class, segment)
struct Model {
    Skims skims;
    Modes modes;
    int32_t n_purposes, n_fares, n_bands;  // n_fares: fare classes; n_bands: VoT bands
    const double* mode_terms;    // NP, n_bands, N_TERMS: the terms of each purpose with the cost of each band
    const double* los;           // LOS_PARAMS
    const double* fares;         // fare rows, N_FARE
    const int8_t* fare_class;    // n_person_types
    int32_t n_fare_zones;        // N; 0 without fares between fare zones, and then the next three are unused
    const double* zone_fare;     // fare rows, N, N
    const int32_t* fare_zone;          // Z
    const int32_t* station_fare_zone;  // S
    const double* asc;           // NP, 3, M
    const double* nest_scale;    // NP, n_nests
    const double* time_scale;    // NP
    const double* lot_scale;     // NP
    const int8_t* hour_period;   // 24
    const double* parking_cost;  // Z
    const double* daily_cost;    // parked modes, S: the lot costs of each parked mode, in table order
    const double* shadow_price;  // parked modes, S: their capacity prices; -inf where a mode's lot is closed
    const int32_t* candidates;   // the candidate stations of each station-access mode at Modes::at, Z, k, -1 padded
    const double *out_hour, *ret_hour, *duration;           // NP, 24
    const double *out_hour_type, *ret_hour_type, *duration_type;  // NP, n_person_types, 24
    int32_t n_person_types;
    const double *mode_out_hour, *mode_ret_hour, *mode_duration;  // NP, M, 24: the modes' shifts; null without any
    const double* parking_rate;  // Z: per hour; null without an hourly charge
    const double* parking_cap;   // Z: the most a tour pays of it; inf without a cap
    const double* free_share;    // NP, Z: the share of car drivers who pay no parking, in the logsums; null without
    const double* zone_terms;    // NP, M, Z: utility of each mode by destination, in the logsums; null without
    // n_bands, N_SEGMENTS, M, Z: what the travellers of a band and car sufficiency add to zone_terms; null without
    const double* zone_segment_terms;
    const float* const* distance_terms;  // M: each Z, Z, what the mode's distance term adds, in the logsums; null without
    int32_t ref_period;          // whose road distance damps the costs that are paid once a tour

    // Whether mode m has shifts of the hour terms of purpose r
    bool shifted(int r, int m) const {
        if (!mode_out_hour) return false;
        const int64_t at = (static_cast<int64_t>(r) * modes.n + m) * HOURS;
        for (int64_t i = at; i < at + HOURS; ++i) {
            if (mode_out_hour[i] != 0.0 || mode_ret_hour[i] != 0.0 || mode_duration[i] != 0.0) return true;
        }
        return false;
    }
    int32_t n_fare_rows() const { return n_fares * skims.n_transit; }
    int32_t n_segments() const { return n_bands * n_fares * N_LOGSUM_SEGMENTS; }  // logsum segments
    // The utility terms of purpose r with the cost of VoT band b
    const double* terms(int r, int b) const { return mode_terms + (r * n_bands + b) * N_TERMS; }
    // Whether the cost of purpose r is a Money, and that of VoT band b
    bool formed(int r) const {
        const double* c = terms(r, 0);
        return c[LOG_COST] != 0.0 || c[COST_INCOME_ELASTICITY] != 0.0 || c[COST_DISTANCE_ELASTICITY] != 0.0;
    }
    Money money(int r, int b) const {
        const double* c = terms(r, b);
        return {c[COST], c[LOG_COST], c[COST_DISTANCE_ELASTICITY], c[COST_DISTANCE_REFERENCE],
                c[COST_DISTANCE_MINIMUM]};
    }
    // The terms that the leg coefficients are made from: without the cost where it is a Money
    std::array<double, N_TERMS> leg_terms(int r, int b) const {
        std::array<double, N_TERMS> c;
        std::copy_n(terms(r, b), N_TERMS, c.begin());
        if (formed(r)) c[COST] = 0.0;
        return c;
    }
    // What a transit leg pays, in currency, with fare row f from fare zone a to fare zone b
    float transit_paid(int f, int32_t a, int32_t b, float boardings, float road_km) const {
        const double* fare = fares + f * N_FARE;
        const int64_t n = n_fare_zones;
        const double flat = fare[FARE_BASE] + (n ? zone_fare[(f * n + a) * n + b] : 0.0);
        const double extra = std::max(bounded(boardings) - 1.0f, 0.0f);
        const double km = road_km < INF ? road_km : 0.0f;
        return static_cast<float>(flat + fare[FARE_PER_EXTRA_BOARDING] * extra + fare[FARE_PER_KM] * km);
    }
    // Index of the fare zone of a zone and of a station; 0 without fare zones
    int32_t zone_of(int64_t z) const { return n_fare_zones ? fare_zone[z] : 0; }
    int32_t station_zone_of(int64_t s) const { return n_fare_zones ? station_fare_zone[s] : 0; }
    // The scale of the parent of a mode or nest, in purpose r
    double scale_of(int r, int32_t parent) const { return parent < 0 ? 1.0 : nest_scale[r * modes.n_nests + parent]; }
};

// The modes grouped by kind, each group in table order; the slot of each station-access mode among them, and the lot
// of each parked mode, its row among the parked modes (-1 for the other modes)
struct ModeGroups {
    std::vector<int32_t> car, active, transit, stations, slot, lot;  // transit: of kind TRANSIT
    int32_t parked = 0;

    explicit ModeGroups(const Modes& modes) : slot(modes.n, -1), lot(modes.n, -1) {
        for (int m = 0; m < modes.n; ++m) {
            switch (modes.kind[m]) {
                case CAR_DRIVER:
                case CAR_PASSENGER:
                    car.push_back(m);
                    break;
                case WALK:
                case BIKE:
                    active.push_back(m);
                    break;
                case TRANSIT:
                    transit.push_back(m);
                    break;
                default:
                    slot[m] = static_cast<int32_t>(stations.size());
                    stations.push_back(m);
                    if (modes.parks(m)) lot[m] = parked++;
            }
        }
    }
};

// The children of every nest and of the root, node n_nests: modes as m and nests as M + n, the modes first, each in
// table order. Going through the nests backwards visits every nest after its children.
struct Children {
    std::vector<int32_t> start, item;

    explicit Children(const Modes& modes) {
        const int M = modes.n, N = modes.n_nests;
        std::vector<std::vector<int32_t>> of(N + 1);
        for (int m = 0; m < M; ++m) of[modes.nest[m] < 0 ? N : modes.nest[m]].push_back(m);
        for (int n = 0; n < N; ++n) of[modes.nest_parent[n] < 0 ? N : modes.nest_parent[n]].push_back(M + n);
        start.push_back(0);
        for (const std::vector<int32_t>& children : of) {
            item.insert(item.end(), children.begin(), children.end());
            start.push_back(static_cast<int32_t>(item.size()));
        }
    }
};

// ---- Leg coefficients ----

// The flat fare utilities between fare zones, NP, bands, fare rows, N, N: the cost coefficient on the base fare + the
// fare from zone to zone; empty without fare zones
inline std::vector<float> zone_fare_utilities(const Model& model) {
    const int64_t n = static_cast<int64_t>(model.n_fare_zones) * model.n_fare_zones;
    const int rows = model.n_fare_rows();
    std::vector<float> u;
    u.reserve(model.n_purposes * model.n_bands * rows * n);
    for (int r = 0; r < model.n_purposes; ++r) {
        for (int b = 0; b < model.n_bands; ++b) {
            const double cost = model.leg_terms(r, b)[COST];
            for (int f = 0; f < rows; ++f) {
                const double base = model.fares[f * N_FARE + FARE_BASE];
                for (int64_t i = 0; i < n; ++i) {
                    u.push_back(static_cast<float>(cost * (base + model.zone_fare[f * n + i])));
                }
            }
        }
    }
    return u;
}

// The transit leg coefficients of purpose r, VoT band b and fare row f; zone_fares: those of zone_fare_utilities, which
// they point into
inline TransitCoef fare_row_transit(const Model& model, int r, int b, int f, const std::vector<float>& zone_fares) {
    TransitCoef k = transit_coefficients(model.leg_terms(r, b).data(), model.fares + f * N_FARE);
    const int64_t n = static_cast<int64_t>(model.n_fare_zones) * model.n_fare_zones;
    if (n) k.zone_fare = zone_fares.data() + ((r * model.n_bands + b) * model.n_fare_rows() + f) * n;
    return k;
}

// The coefficients of every mode's own leg in purpose r and VoT band b
inline std::vector<LegCoef> mode_legs(const Model& model, int r, int b) {
    const std::array<double, N_TERMS> c = model.leg_terms(r, b);
    std::vector<LegCoef> legs;
    for (int m = 0; m < model.modes.n; ++m) {
        legs.push_back(leg_coefficients(model.modes.kind[m], c.data(), model.los, model.modes.speed_kmh[m],
                                        model.modes.max_km[m]));
    }
    return legs;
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

// The hour pairs of purpose r on the hour terms out, ret and duration, 24 each, with the shifts of mode m; -1: without
inline void set_hours(const Model& model, int r, int m, const double* out, const double* ret, const double* duration,
                      HourPairs& hours) {
    if (m < 0) {
        hours.set(out, ret, duration, model.time_scale[r]);
        return;
    }
    const int64_t at = (static_cast<int64_t>(r) * model.modes.n + m) * HOURS;
    double o[HOURS], back[HOURS], away[HOURS];
    for (int h = 0; h < HOURS; ++h) {
        o[h] = out[h] + model.mode_out_hour[at + h];
        back[h] = ret[h] + model.mode_ret_hour[at + h];
        away[h] = duration[h] + model.mode_duration[at + h];
    }
    hours.set(o, back, away, model.time_scale[r]);
}

// The hour terms that the modes take: timing r < NP is that of purpose r, for its modes without shifts, and each mode
// with shifts has one of its own after them
struct Timings {
    std::vector<int32_t> of;             // NP, M: the timing of each purpose's mode
    std::vector<int32_t> purpose, mode;  // of each timing; mode -1 for a purpose's

    explicit Timings(const Model& model) : of(model.n_purposes * model.modes.n), mode(model.n_purposes, -1) {
        for (int r = 0; r < model.n_purposes; ++r) purpose.push_back(r);
        for (int r = 0; r < model.n_purposes; ++r) {
            for (int m = 0; m < model.modes.n; ++m) {
                int32_t& t = of[r * model.modes.n + m] = r;
                if (!model.shifted(r, m)) continue;
                t = size();
                purpose.push_back(r);
                mode.push_back(m);
            }
        }
    }
    int size() const { return static_cast<int>(purpose.size()); }
};

// sums[p * P + q] = sum of E over the free hour pairs of period pair (p, q). weight, if given: a factor on each pair by
// the hours between the two, that of an hourly parking charge
inline void departure_sums(const HourPairs& hours, const Window& window, const int8_t* hour_period, int P, double* sums,
                           const double* weight) {
    std::fill_n(sums, P * P, 0.0);
    for (int h1 = 0; h1 < HOURS; ++h1) {
        for (int h2 = h1; h2 < HOURS; ++h2) {
            if (!window.has(h1, h2)) continue;
            const double e = hours.E[h1 * HOURS + h2];
            sums[hour_period[h1] * P + hour_period[h2]] += weight ? e * weight[h2 - h1] : e;
        }
    }
}

// D[p * P + q] = time_scale * ln sum of exp(X) over the free hour pairs of period pair (p, q), times weight (see
// departure_sums); -inf when there is none
inline void departure_terms(const HourPairs& hours, const Window& window, const int8_t* hour_period, int P, double* D,
                            const double* weight = nullptr) {
    departure_sums(hours, window, hour_period, P, D, weight);
    for (int i = 0; i < P * P; ++i) D[i] = D[i] > 0.0 ? hours.time_scale * (std::log(D[i]) + hours.top) : NEG_INF;
}

// What a tour to zone d pays of the hourly charge by the hours from the outbound to the return departure, times k:
// billed by the started hour, one for a tour out and back within the hour, and at most the zone's cap
inline void parking_charges(const Model& model, int64_t d, double k, double* charge) {
    for (int n = 0; n < HOURS; ++n) {
        charge[n] = k * std::min(model.parking_rate[d] * std::max(n, 1), model.parking_cap[d]);
    }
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

// g[i] = the distance damping of cost over km[i]
inline void damp_row(float* __restrict g, const float* __restrict km, int n, const Money& money) {
    if (money.alpha == 0.0) {
        std::fill_n(g, n, 1.f);
        return;
    }
    const float dmin = static_cast<float>(money.dmin), inv = static_cast<float>(1.0 / money.d0);
    for (int i = 0; i < n; ++i) g[i] = km[i] < INF ? std::max(km[i], dmin) * inv : 1.0f;
    pow_block(g, static_cast<float>(-money.alpha), n);
}

// u[i] += scale * damp[i] * (the utility of paying paid[i])
inline void add_money(float* __restrict u, const float* __restrict paid, const float* __restrict damp,
                      const Money& money, float scale, int n) {
    float ln[BLOCK];
    for (int i = 0; i < n; ++i) ln[i] = 1.0f + paid[i];
    log_block(ln, n);
    const float linear = static_cast<float>(money.linear), log = static_cast<float>(money.log);
    for (int i = 0; i < n; ++i) u[i] += scale * damp[i] * (linear * paid[i] + log * ln[i]);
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

// The departure terms of a purpose's logsums on one timing
struct Departure {
    std::vector<float> W;  // P, P: exp((D[p, q] - max D) / time_scale), 0 when q < p
    // bands, P * P, Z: W of a car driver to each destination, with its hourly charge; empty without one
    std::vector<float> W_parking;
    // Where there is an hourly charge, whose utility depends on the origin: P * P, 24, the sum of E of the period
    // pair's hour pairs by the hours between the two, and the factor from such sums to W
    std::vector<double> by_hours;
    double to_W;
    float max_D, ln_sum;  // ln_sum: time_scale * ln sum exp(D / time_scale), the pair sum of a flat mode
};

struct PurposeLogsum {
    std::vector<TransitCoef> transit;  // bands, fare rows: band * fare rows + fare row
    std::vector<LegCoef> legs;         // bands, M
    std::vector<float> parking;        // bands: cost * parking_share, the utility of a unit of a zone's parking cost
    bool formed;               // the cost is a Money, and money is used
    std::vector<Money> money;  // bands
    std::vector<Departure> departures;    // the purpose's, then those of its modes with shifts
    std::vector<int32_t> departure_of;    // M: of each mode
    float time_scale, lot_scale;
    std::vector<float> inv;     // M: 1 / the scale of each mode's parent
    std::vector<float> factor;  // n_nests, then 1 for the root: each nest's scale over its parent's
    std::vector<float> asc;     // N_LOGSUM_SEGMENTS, M: asc / the scale of the mode's parent; -inf if the segment can't
};

// The departure terms of purpose r with the shifts of mode m, -1 without; formed: whether its cost is a Money
inline Departure departure_logsum(const Model& model, int r, int m, bool formed) {
    const int P = model.skims.P;
    Departure u;
    HourPairs hours;
    set_hours(model, r, m, model.out_hour + r * HOURS, model.ret_hour + r * HOURS, model.duration + r * HOURS, hours);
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
    if (!model.parking_rate || (m >= 0 && model.modes.kind[m] != CAR_DRIVER)) return u;  // drivers alone park
    const int64_t Z = model.skims.Z;
    const double time_scale = model.time_scale[r];
    const double to_W = std::exp(hours.top - max_D / time_scale);  // from a sum of E
    if (formed) {
        u.to_W = to_W;
        u.by_hours.assign(P * P * HOURS, 0.0);
        for (int h1 = 0; h1 < HOURS; ++h1) {
            for (int h2 = h1; h2 < HOURS; ++h2) {
                const int pq = model.hour_period[h1] * P + model.hour_period[h2];
                u.by_hours[pq * HOURS + h2 - h1] += hours.E[h1 * HOURS + h2];
            }
        }
        return u;
    }
    u.W_parking.resize(model.n_bands * P * P * Z);
    std::vector<double> sums(P * P);
    for (int b = 0; b < model.n_bands; ++b) {
        const double* c = model.terms(r, b);
        const double k = c[COST] * c[PARKING_SHARE] / time_scale;
        for (int64_t j = 0; j < Z; ++j) {
            float* to = u.W_parking.data() + b * P * P * Z + j;
            if (model.parking_rate[j] <= 0.0) {
                for (int i = 0; i < P * P; ++i) to[i * Z] = u.W[i];
                continue;
            }
            double weight[HOURS];
            parking_charges(model, j, k, weight);
            for (double& w : weight) w = std::exp(w);
            departure_sums(hours, Window(), model.hour_period, P, sums.data(), weight);
            for (int i = 0; i < P * P; ++i) to[i * Z] = static_cast<float>(sums[i] * to_W);
        }
    }
    return u;
}

inline PurposeLogsum purpose_logsum(const Model& model, int r, const std::vector<float>& zone_fares) {
    const int P = model.skims.P;
    const Modes& modes = model.modes;
    const int M = modes.n, N = modes.n_nests;
    PurposeLogsum u;
    u.formed = model.formed(r);
    for (int b = 0; b < model.n_bands; ++b) {
        const std::array<double, N_TERMS> c = model.leg_terms(r, b);
        if (u.formed) u.money.push_back(model.money(r, b));
        for (int f = 0; f < model.n_fare_rows(); ++f) u.transit.push_back(fare_row_transit(model, r, b, f, zone_fares));
        const std::vector<LegCoef> legs = mode_legs(model, r, b);
        u.legs.insert(u.legs.end(), legs.begin(), legs.end());
        u.parking.push_back(static_cast<float>(c[COST] * c[PARKING_SHARE]));
    }
    u.time_scale = static_cast<float>(model.time_scale[r]);
    u.lot_scale = static_cast<float>(model.lot_scale[r]);
    for (int m = 0; m < M; ++m) u.inv.push_back(1.0f / static_cast<float>(model.scale_of(r, modes.nest[m])));
    for (int n = 0; n < N; ++n) {
        u.factor.push_back(static_cast<float>(model.nest_scale[r * N + n] / model.scale_of(r, modes.nest_parent[n])));
    }
    u.factor.push_back(1.0f);
    // Logsum segments 3 and 4 are car sufficiency 1 and 2 for persons who can't drive
    for (int s = 0; s < N_LOGSUM_SEGMENTS; ++s) {
        const bool drives = s > 0 && s < N_SEGMENTS;
        const int sufficiency = s < N_SEGMENTS ? s : s - (N_SEGMENTS - 1);
        for (int m = 0; m < M; ++m) {
            const double asc = model.asc[(r * N_SEGMENTS + sufficiency) * M + m];
            const bool ok = drives || !modes.drives(m);
            u.asc.push_back(ok ? static_cast<float>(asc / model.scale_of(r, modes.nest[m])) : -INF);
        }
    }
    u.departures.push_back(departure_logsum(model, r, -1, u.formed));
    for (int m = 0; m < M; ++m) {
        u.departure_of.push_back(0);
        if (!model.shifted(r, m)) continue;
        u.departure_of[m] = static_cast<int32_t>(u.departures.size());
        u.departures.push_back(departure_logsum(model, r, m, u.formed));
    }
    return u;
}

// Transit leg utilities between stations and zones, NP, n_bands, n_fares, P, S, Z: station -> zone (sz) and zone ->
// station (zs), of each transit group that a station-access mode takes, at the group's fare in each fare class and the
// cost of each VoT band, which the station-access modes of the group share
struct StationLegs {
    std::vector<std::vector<float>> sz, zs;  // by transit group; empty for a group without station access

    StationLegs(const Model& model, const std::vector<PurposeLogsum>& purposes)
        : sz(model.skims.n_transit), zs(model.skims.n_transit) {
        for (int m = 0; m < model.modes.n; ++m) {
            const int g = model.modes.transit[m];
            if (model.modes.stations(m) && sz[g].empty()) fill(model, purposes, g, sz[g], zs[g]);
        }
    }

private:
    static void fill(const Model& model, const std::vector<PurposeLogsum>& purposes, int g, std::vector<float>& sz,
                     std::vector<float>& zs) {
        const Skims& s = model.skims;
        const int64_t Z = s.Z, S = s.S, P = s.P;
        const int64_t F = model.n_bands * model.n_fares, n_tables = model.n_purposes * F * P;  // F: (band, fare class)
        const float* transit_sz = s.transit_sz_of(g);
        const float* transit_zs = s.transit_zs_of(g);
        const float* road_sz = s.road_sz;
        const float* road_zs = s.road_zs;
        sz.resize(n_tables * S * Z);
        zs.resize(n_tables * S * Z);
#pragma omp parallel for schedule(dynamic, 1)
        for (int64_t t = 0; t < n_tables; ++t) {
            const TransitCoef& k = purposes[t / (F * P)].transit[t / P % F * s.n_transit + g];
            const int64_t p = t % P, tp = s.transit_period[p];
            const int32_t N = model.n_fare_zones;
            for (int64_t l = 0; l < S; ++l) {
                const int32_t a = model.station_zone_of(l);
                const float* from = transit_sz + (tp * N_TRANSIT * S + l) * Z;
                const float* road = road_sz + ((p * N_ROAD + R_DISTANCE) * S + l) * Z;
                float* out_sz = sz.data() + (t * S + l) * Z;
                float* out_zs = zs.data() + (t * S + l) * Z;
                for (int64_t j = 0; j < Z; ++j) {
                    const int32_t b = model.zone_of(j);
                    out_sz[j] = transit_leg(from[j], from[S * Z + j], from[2 * S * Z + j], from[3 * S * Z + j], road[j], k,
                                            flat_fare(k, a, b, N));
                    const float* to = transit_zs + (tp * N_TRANSIT * Z + j) * S + l;
                    const float road_km = road_zs[((p * N_ROAD + R_DISTANCE) * Z + j) * S + l];
                    out_zs[j] = transit_leg(to[0], to[Z * S], to[2 * Z * S], to[3 * Z * S], road_km, k,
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

// What the logsums of all purposes share
struct LogsumSetup {
    std::vector<float> zone_fares;  // of zone_fare_utilities, which the purposes' transit coefficients point into
    std::vector<PurposeLogsum> purposes;
    ModeGroups groups;
    Children children;

    explicit LogsumSetup(const Model& model)
        : zone_fares(zone_fare_utilities(model)), groups(model.modes), children(model.modes) {
        for (int r = 0; r < model.n_purposes; ++r) purposes.push_back(purpose_logsum(model, r, zone_fares));
    }
};

// Asks for the cache line of an address that will be read soon. A hint, which never faults, even past an array's end
inline void prefetch(const float* address) {
#ifdef _MSC_VER
    _mm_prefetch(reinterpret_cast<const char*>(address), _MM_HINT_T0);
#else
    __builtin_prefetch(address);
#endif
}

// One thread's buffers and the kernel for a block of destinations of one (origin, purpose)
class LogsumWorker {
public:
    LogsumWorker(const Model& model, const LogsumSetup& setup, const StationLegs& legs)
        : model_(model), setup_(setup), legs_(legs), Z_(model.skims.Z), W_(std::min<int64_t>(STRIP, Z_)),
          P_(model.skims.P), M_(model.modes.n), ret_road_(P_ * N_ROAD * TILE * W_),
          ret_transit_(model.skims.n_transit * model.skims.PT * N_TRANSIT * TILE * W_), ret_active_(2 * TILE * W_),
          xo_(P_ * BLOCK), xr_(P_ * BLOCK), value_(M_ * BLOCK), entry_((M_ + model.modes.n_nests) * BLOCK),
          free_(model.free_share ? M_ * BLOCK : 0), damp_((2 * P_ + 1) * BLOCK), paid_(BLOCK),
          W_block_(model.parking_rate ? P_ * P_ * BLOCK : 0), stations_(setup.groups.stations.size()) {
        int most = 0;
        for (size_t i = 0; i < stations_.size(); ++i) {
            const int k = model.modes.k[setup.groups.stations[i]];
            stations_[i].at.reserve(k);
            stations_[i].size = k * P_;
            stations_[i].out.resize(model.n_bands * stations_[i].size);
            stations_[i].ret.resize(model.n_bands * stations_[i].size);
            stations_[i].paid_out.resize(stations_[i].size);
            stations_[i].paid_ret.resize(stations_[i].size);
            most = std::max(most, k);
        }
        lo_.resize(most * P_ * BLOCK);
        lr_.resize(most * P_ * BLOCK);
        flat_out_.resize(model.n_fare_zones ? model.n_bands * model.n_fare_rows() * W_ : 0);
        flat_ret_.resize(flat_out_.size());
    }

    // Transposes the skim columns of origins o0 .. o0 + n - 1 over destinations jb .. je - 1, the return legs, into
    // contiguous rows. A block of rows at a time goes through a buffer that stays in the L1 cache, so that the loads
    // and the stores don't alternate.
    void gather(int64_t o0, int n, int64_t jb, int64_t je) {
        o0_ = o0;
        jb_ = jb;
        je_ = je;
        const Skims& s = model_.skims;
        auto columns = [&](const float* skim, float* rows, int64_t matrices) {
            const int64_t Z = Z_, W = W_;
            float stage[TILE * BLOCK];
            for (int64_t i = 0; i < matrices; ++i) {
                const float* __restrict base = skim + i * Z * Z + o0;
                float* __restrict to = rows + i * TILE * W;
                for (int64_t j0 = jb; j0 < je; j0 += BLOCK) {
                    const int64_t m = std::min<int64_t>(BLOCK, je - j0);
                    for (int64_t k = 0; k < m; ++k) {
                        const float* __restrict from = base + (j0 + k) * Z;
                        prefetch(from + 16 * Z);  // the row 16 destinations on
                        for (int t = 0; t < n; ++t) stage[t * BLOCK + k] = from[t];
                    }
                    for (int t = 0; t < n; ++t) {
                        std::memcpy(to + t * W + (j0 - jb), stage + t * BLOCK, m * sizeof(float));
                    }
                }
            }
        };
        columns(s.road, ret_road_.data(), P_ * N_ROAD);
        columns(s.transit, ret_transit_.data(), s.n_transit * s.PT * N_TRANSIT);
        columns(s.active, ret_active_.data(), 2);
    }

    // out: Z, NP, logsum segments, Z. The gathered destinations of origin o, which must be within the gathered tile.
    void origin(int64_t o, int r, float* out) {
        o_ = o;
        t_ = static_cast<int>(o - o0_);
        r_ = r;
        station_legs();
        if (model_.n_fare_zones) flat_fare_rows();
        float* row = out + (o * model_.n_purposes + r) * model_.n_segments() * Z_;
        for (int64_t j0 = jb_; j0 < je_; j0 += BLOCK) {
            block(j0, static_cast<int>(std::min<int64_t>(BLOCK, je_ - j0)), row);
        }
    }

private:
    // A station-access mode's candidates of the origin and its access legs to them
    struct Station {
        std::vector<int32_t> at;
        std::vector<float> out, ret;  // band, station, period
        std::vector<float> paid_out, paid_ret;  // station, period: what the access legs pay, where the cost is a Money
        int64_t size = 0;             // of the legs of one band: candidates, periods
    };

    const Model& model_;
    const LogsumSetup& setup_;
    const StationLegs& legs_;
    const int64_t Z_, W_;  // W_: the length of a gathered row, the widest strip
    const int P_, M_;
    int64_t o0_ = 0, o_ = 0, jb_ = 0, je_ = 0;  // the gathered tile from o0_ and strip jb_ .. je_ - 1
    int t_ = 0, r_ = 0, b_ = 0, f_ = 0;  // b_: VoT band of the car and transit legs; f_: fare class of the transit legs
    const Departure* departure_ = nullptr;  // of the mode that is being computed
    std::vector<float> ret_road_, ret_transit_, ret_active_;  // (matrix, origin of the tile) rows of W_
    std::vector<float> xo_, xr_, lo_, lr_;  // rows of BLOCK: period, (station, period)
    std::vector<float> value_;  // M rows of BLOCK: the inclusive value of each mode, over its parent's scale
    std::vector<float> entry_;  // M + n_nests rows of BLOCK: of each mode and nest, as its parent takes it
    std::vector<float> free_;   // M rows of BLOCK: value_ of the car driver modes without parking; empty without a share
    // Where the cost is a Money: the damping of the block's destinations (damping()), what a row of them pays, and W of
    // a car driver with an hourly charge, P * P rows of BLOCK
    std::vector<float> damp_, paid_, W_block_;
    std::vector<Station> stations_;  // of each station-access mode
    // band and fare row, W_: the flat fares between the origin's fare zone and that of each destination of the strip
    std::vector<float> flat_out_, flat_ret_;

    void timing(int m) {
        const PurposeLogsum& u = setup_.purposes[r_];
        departure_ = &u.departures[u.departure_of[m]];
    }
    const float* ret_transit(int g) const { return ret_transit_.data() + g * model_.skims.PT * N_TRANSIT * TILE * W_; }
    float* row(int m) { return value_.data() + m * BLOCK; }
    float* free_row(int m) { return free_.data() + m * BLOCK; }
    float* entry(int item) { return entry_.data() + item * BLOCK; }
    // The damping of a block's outbound legs of period p, of its return legs, and of the costs paid once a tour
    float* damp_out(int p) { return damp_.data() + p * BLOCK; }
    float* damp_ret(int p) { return damp_.data() + (P_ + p) * BLOCK; }
    float* damp_once() { return damp_.data() + 2 * P_ * BLOCK; }

    void damping(int64_t j0, int n) {
        const Money& money = setup_.purposes[r_].money[0];  // the bands share the damping
        const Skims& s = model_.skims;
        for (int p = 0; p < P_; ++p) {
            const int64_t field = p * N_ROAD + R_DISTANCE;
            damp_row(damp_out(p), s.road + (field * Z_ + o_) * Z_ + j0, n, money);
            damp_row(damp_ret(p), ret_road_.data() + (field * TILE + t_) * W_ + (j0 - jb_), n, money);
        }
        const int64_t field = model_.ref_period * N_ROAD + R_DISTANCE;
        damp_row(damp_once(), s.road + (field * Z_ + o_) * Z_ + j0, n, money);
    }

    // W_block_: W of a car driver to each destination of the block, with its hourly charge
    void hourly(int64_t j0, int n) {
        const PurposeLogsum& u = setup_.purposes[r_];
        const Money& money = u.money[b_];
        const double share = model_.terms(r_, b_)[PARKING_SHARE], time_scale = model_.time_scale[r_];
        for (int i = 0; i < n; ++i) {
            if (model_.parking_rate[j0 + i] <= 0.0) {
                for (int pq = 0; pq < P_ * P_; ++pq) W_block_[pq * BLOCK + i] = departure_->W[pq];
                continue;
            }
            double weight[HOURS];
            parking_charges(model_, j0 + i, share, weight);
            for (double& w : weight) w = std::exp(damp_once()[i] * money.utility(w) / time_scale);
            for (int pq = 0; pq < P_ * P_; ++pq) {
                const double* by_hours = departure_->by_hours.data() + pq * HOURS;
                const double sum = std::inner_product(weight, weight + HOURS, by_hours, 0.0);
                W_block_[pq * BLOCK + i] = static_cast<float>(sum * departure_->to_W);
            }
        }
    }

    // Adds to xo_ and xr_ what a car leg of period p pays
    void car_money(int p, const float* out, const float* ret, int n, const LegCoef& k, float scale) {
        const Money& money = setup_.purposes[r_].money[b_];
        for (int i = 0; i < n; ++i) paid_[i] = car_paid(out[Z_ * Z_ + i], out[2 * Z_ * Z_ + i], k);
        add_money(xo_.data() + p * BLOCK, paid_.data(), damp_out(p), money, scale, n);
        for (int i = 0; i < n; ++i) paid_[i] = car_paid(ret[TILE * W_ + i], ret[2 * TILE * W_ + i], k);
        add_money(xr_.data() + p * BLOCK, paid_.data(), damp_ret(p), money, scale, n);
    }

    // A station-access mode's access legs in every band: by car in each period, or by bike, the same in every period
    void station_legs() {
        const Skims& s = model_.skims;
        const Modes& modes = model_.modes;
        const int64_t S = s.S;
        for (size_t i = 0; i < stations_.size(); ++i) {
            const int m = setup_.groups.stations[i];
            Station& station = stations_[i];
            candidates(model_.candidates + modes.at[m], modes.k[m], o_, station.at);
            for (int b = 0; b < model_.n_bands; ++b) {
                const LegCoef& k = setup_.purposes[r_].legs[b * M_ + m];
                float* band_out = station.out.data() + b * station.size;
                float* band_ret = station.ret.data() + b * station.size;
                if (modes.kind[m] == BIKE_AND_RIDE) {
                    for (size_t c = 0; c < station.at.size(); ++c) {
                        const int64_t l = station.at[c];
                        const float out = active_leg(s.bike_zs[o_ * S + l], k.km_active, k.max_km);
                        const float ret = active_leg(s.bike_sz[l * Z_ + o_], k.km_active, k.max_km);
                        std::fill_n(band_out + c * P_, P_, out);
                        std::fill_n(band_ret + c * P_, P_, ret);
                    }
                    continue;  // no money: paid_out and paid_ret stay 0
                }
                for (int p = 0; p < P_; ++p) {
                    for (size_t c = 0; c < station.at.size(); ++c) {
                        const int64_t l = station.at[c];
                        const float* out = s.road_zs + ((p * N_ROAD) * Z_ + o_) * S + l;
                        const float* ret = s.road_sz + ((p * N_ROAD) * S + l) * Z_ + o_;
                        band_out[c * P_ + p] = car_leg(out[0], out[Z_ * S], out[2 * Z_ * S], k.time, k.km, k.toll);
                        band_ret[c * P_ + p] = car_leg(ret[0], ret[S * Z_], ret[2 * S * Z_], k.time, k.km, k.toll);
                        station.paid_out[c * P_ + p] = car_paid(out[Z_ * S], out[2 * Z_ * S], k);
                        station.paid_ret[c * P_ + p] = car_paid(ret[S * Z_], ret[2 * S * Z_], k);
                    }
                }
            }
        }
    }

    // The flat fares of the transit legs from the origin to every destination of the strip, and back, in every band
    void flat_fare_rows() {
        const int32_t N = model_.n_fare_zones, a = model_.zone_of(o_);
        for (int f = 0; f < model_.n_bands * model_.n_fare_rows(); ++f) {
            const TransitCoef& k = setup_.purposes[r_].transit[f];
            for (int64_t j = jb_; j < je_; ++j) {
                const int32_t b = model_.zone_of(j);
                flat_out_[f * W_ + j - jb_] = flat_fare(k, a, b, N);
                flat_ret_[f * W_ + j - jb_] = flat_fare(k, b, a, N);
            }
        }
    }

    // sum = sum over p <= q of W[p, q] xo[p] xr[q]
    void pair_sum(float* __restrict sum, int n) {
        const float* W = departure_->W.data();
        float acc[BLOCK];
        std::fill_n(sum, n, 0.f);
        for (int p = 0; p < P_; ++p) {
            std::fill_n(acc, n, 0.f);
            for (int q = p; q < P_; ++q) axpy(acc, W[p * P_ + q], xr_.data() + q * BLOCK, n);
            add_product(sum, xo_.data() + p * BLOCK, acc, n);
        }
    }

    // The same with the pair weights of each destination of the block, P * P rows `stride` apart
    void pair_sum_by_destination(float* __restrict sum, const float* __restrict W, int64_t stride, int n) {
        float acc[BLOCK];
        std::fill_n(sum, n, 0.f);
        for (int p = 0; p < P_; ++p) {
            std::fill_n(acc, n, 0.f);
            for (int q = p; q < P_; ++q) add_product(acc, W + (p * P_ + q) * stride, xr_.data() + q * BLOCK, n);
            add_product(sum, xo_.data() + p * BLOCK, acc, n);
        }
    }

    // Mode inclusive value from the pair sum and the maxima (mo, mr) taken out of the leg exponentials at `scale`
    void inclusive(float* __restrict value, float* __restrict sum, const float* __restrict mo,
                   const float* __restrict mr, float scale, int n) {
        const float time_scale = setup_.purposes[r_].time_scale, max_D = departure_->max_D;
        log_block(sum, n);
        for (int i = 0; i < n; ++i) value[i] = time_scale * sum[i] + scale * (mo[i] + mr[i]) + max_D;
    }

    // Inclusive value of a mode from the scaled leg utilities in xo_ and xr_. A car driver may take the pair weights of
    // each destination, those of its hourly charge, and, into free, also the value with the purpose's own
    void from_legs(float* value, int n, const float* by_destination = nullptr, int64_t stride = 0,
                   float* free = nullptr) {
        float mo[BLOCK], mr[BLOCK], sum[BLOCK];
        exp_rows(xo_.data(), P_, n, mo);
        exp_rows(xr_.data(), P_, n, mr);
        const float time_scale = setup_.purposes[r_].time_scale;
        if (free) {
            pair_sum(sum, n);
            inclusive(free, sum, mo, mr, time_scale, n);
        }
        if (by_destination) {
            pair_sum_by_destination(sum, by_destination, stride, n);
        } else {
            pair_sum(sum, n);
        }
        inclusive(value, sum, mo, mr, time_scale, n);
    }

    void car(float* value, int64_t j0, int n, const LegCoef& k, const float* by_destination, int64_t stride,
             float* free) {
        const Skims& s = model_.skims;
        const float inv = 1.0f / setup_.purposes[r_].time_scale;
        for (int p = 0; p < P_; ++p) {
            const float* out = s.road + ((p * N_ROAD) * Z_ + o_) * Z_ + j0;
            const float* ret = ret_road_.data() + ((p * N_ROAD) * TILE + t_) * W_ + (j0 - jb_);
            car_row(xo_.data() + p * BLOCK, out, Z_ * Z_, n, k.time * inv, k.km * inv, k.toll * inv);
            car_row(xr_.data() + p * BLOCK, ret, TILE * W_, n, k.time * inv, k.km * inv, k.toll * inv);
            if (setup_.purposes[r_].formed) car_money(p, out, ret, n, k, inv);
        }
        from_legs(value, n, by_destination, stride, free);
    }

    static void car_row(float* __restrict u, const float* __restrict time, int64_t field, int n, float k_time,
                        float k_km, float k_toll) {
        const float* __restrict distance = time + field;
        const float* __restrict toll = time + 2 * field;
        for (int i = 0; i < n; ++i) u[i] = car_leg(time[i], distance[i], toll[i], k_time, k_km, k_toll);
    }

    // flat: the flat fare of each destination's fare zone, or null for that of the fare class
    static void transit_row(float* __restrict u, const float* __restrict ivt, int64_t field,
                            const float* __restrict road_km, const float* __restrict flat, int n,
                            const TransitCoef& coef, float inv) {
        const TransitCoef k = coef;  // a copy can't alias u, which the vectoriser has to know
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

    // A transit mode, walking to and from its transit group, at the group's fare in fare class f_ and the cost of band
    // b_
    void walk_transit(float* value, int m, int64_t j0, int n) {
        const Skims& s = model_.skims;
        const int g = model_.modes.transit[m], f = (b_ * model_.n_fares + f_) * s.n_transit + g;  // band and fare row
        const TransitCoef& k = setup_.purposes[r_].transit[f];
        const float* transit = s.transit_of(g);
        const float* transit_back = ret_transit(g);
        const float inv = 1.0f / setup_.purposes[r_].time_scale;
        const float* flat_out = k.zone_fare ? flat_out_.data() + f * W_ + (j0 - jb_) : nullptr;
        const float* flat_ret = k.zone_fare ? flat_ret_.data() + f * W_ + (j0 - jb_) : nullptr;
        for (int p = 0; p < P_; ++p) {
            const int64_t tp = s.transit_period[p];
            transit_row(xo_.data() + p * BLOCK, transit + ((tp * N_TRANSIT) * Z_ + o_) * Z_ + j0, Z_ * Z_,
                        s.road + ((p * N_ROAD + R_DISTANCE) * Z_ + o_) * Z_ + j0, flat_out, n, k, inv);
            transit_row(xr_.data() + p * BLOCK, transit_back + ((tp * N_TRANSIT) * TILE + t_) * W_ + (j0 - jb_),
                        TILE * W_, ret_road_.data() + ((p * N_ROAD + R_DISTANCE) * TILE + t_) * W_ + (j0 - jb_),
                        flat_ret, n, k, inv);
            if (!setup_.purposes[r_].formed) continue;
            const Money& money = setup_.purposes[r_].money[b_];
            const int row = f_ * s.n_transit + g;
            const int32_t a = model_.zone_of(o_);
            const float* boardings = transit + ((tp * N_TRANSIT + T_BOARDINGS) * Z_ + o_) * Z_ + j0;
            const float* road = s.road + ((p * N_ROAD + R_DISTANCE) * Z_ + o_) * Z_ + j0;
            for (int i = 0; i < n; ++i) {
                paid_[i] = model_.transit_paid(row, a, model_.zone_of(j0 + i), boardings[i], road[i]);
            }
            add_money(xo_.data() + p * BLOCK, paid_.data(), damp_out(p), money, inv, n);
            boardings = transit_back + ((tp * N_TRANSIT + T_BOARDINGS) * TILE + t_) * W_ + (j0 - jb_);
            road = ret_road_.data() + ((p * N_ROAD + R_DISTANCE) * TILE + t_) * W_ + (j0 - jb_);
            for (int i = 0; i < n; ++i) {
                paid_[i] = model_.transit_paid(row, model_.zone_of(j0 + i), a, boardings[i], road[i]);
            }
            add_money(xr_.data() + p * BLOCK, paid_.data(), damp_ret(p), money, inv, n);
        }
        from_legs(value, n);
    }

    void active(float* __restrict value, int field, int64_t j0, int n, float k_km, float max_km) {
        const float* __restrict out = model_.skims.active + (field * Z_ + o_) * Z_ + j0;
        const float* __restrict ret = ret_active_.data() + (field * TILE + t_) * W_ + (j0 - jb_);
        const float flat = departure_->ln_sum;
        for (int i = 0; i < n; ++i) value[i] = active_leg(out[i], k_km, max_km) + active_leg(ret[i], k_km, max_km) + flat;
    }

    // Adds to the rows of station_rows what the station-access mode m's legs pay: the fare between each station and
    // the destinations, the access leg's cost and, on the way back to a parked mode's lot, its daily cost
    void station_money(float* rows, int m, bool back, const double* daily_cost, int64_t j0, int n) {
        const PurposeLogsum& u = setup_.purposes[r_];
        const Money& money = u.money[b_];
        const Station& station = stations_[setup_.groups.slot[m]];
        const Skims& s = model_.skims;
        const int64_t S = s.S;
        const int g = model_.modes.transit[m], row = f_ * s.n_transit + g;
        const float inv = 1.0f / u.lot_scale;
        for (size_t i = 0; i < station.at.size(); ++i) {
            const int64_t l = station.at[i];
            const int32_t a = model_.station_zone_of(l);
            const float lot = daily_cost ? static_cast<float>(money.utility(daily_cost[l])) : 0.f;
            for (int p = 0; p < P_; ++p) {
                const int64_t tp = s.transit_period[p], field = p * N_ROAD + R_DISTANCE;
                if (back) {
                    for (int j = 0; j < n; ++j) {
                        const float* from = s.transit_zs_of(g) + (tp * N_TRANSIT * Z_ + j0 + j) * S + l;
                        const float km = s.road_zs[(field * Z_ + j0 + j) * S + l];
                        paid_[j] = model_.transit_paid(row, model_.zone_of(j0 + j), a, from[T_BOARDINGS * Z_ * S], km);
                    }
                } else {
                    const float* boardings = s.transit_sz_of(g) + ((tp * N_TRANSIT + T_BOARDINGS) * S + l) * Z_ + j0;
                    const float* km = s.road_sz + (field * S + l) * Z_ + j0;
                    for (int j = 0; j < n; ++j) {
                        paid_[j] = model_.transit_paid(row, a, model_.zone_of(j0 + j), boardings[j], km[j]);
                    }
                }
                float* __restrict to = rows + (i * P_ + p) * BLOCK;
                const float* damp = back ? damp_ret(p) : damp_out(p);
                add_money(to, paid_.data(), damp, money, inv, n);
                const std::vector<float>& paid = back ? station.paid_ret : station.paid_out;
                const float access = static_cast<float>(money.utility(paid[i * P_ + p]));
                for (int j = 0; j < n; ++j) to[j] += inv * (damp[j] * access + damp_once()[j] * lot);
            }
        }
    }

    // Rows (station, period) of scaled leg utilities: (access leg + transit leg + extra) / lot_scale, in band b_ and
    // fare class f_. car: the access legs of the band (station, period). extra: the daily cost and shadow price of a
    // parked mode's lots, or none where these are null
    void station_rows(float* rows, const std::vector<int32_t>& stations, const float* car,
                      const std::vector<float>& transit, const double* daily_cost, const double* shadow_price,
                      int64_t j0, int n) {
        const int64_t S = model_.skims.S;
        const float inv = 1.0f / setup_.purposes[r_].lot_scale;
        const double cost = model_.leg_terms(r_, b_)[COST];
        for (size_t i = 0; i < stations.size(); ++i) {
            const int64_t l = stations[i];
            const float extra = daily_cost ? static_cast<float>(cost * daily_cost[l] + shadow_price[l]) : 0.f;
            for (int p = 0; p < P_; ++p) {
                const int64_t table = ((r_ * model_.n_bands + b_) * model_.n_fares + f_) * P_ + p;
                const float* __restrict leg = transit.data() + (table * S + l) * Z_ + j0;
                float* __restrict u = rows + (i * P_ + p) * BLOCK;
                const float fixed = car[i * P_ + p] + extra;
                for (int jj = 0; jj < n; ++jj) u[jj] = (leg[jj] + fixed) * inv;
            }
        }
    }

    // A station-access mode whose outbound and return stations differ: kiss-and-ride
    void kiss_and_ride(float* value, int m, int64_t j0, int n) {
        const PurposeLogsum& u = setup_.purposes[r_];
        const Station& station = stations_[setup_.groups.slot[m]];
        const int g = model_.modes.transit[m];
        const int rows = static_cast<int>(station.at.size()) * P_;
        const float theta = u.lot_scale / u.time_scale;
        // Each leg's station logsum, raised to the pair level
        auto leg = [&](const float* car, const std::vector<float>& transit, float* x, float* mx, bool back) {
            station_rows(lo_.data(), station.at, car, transit, nullptr, nullptr, j0, n);
            if (u.formed) station_money(lo_.data(), m, back, nullptr, j0, n);
            exp_rows(lo_.data(), rows, n, mx);
            for (int p = 0; p < P_; ++p) {
                float* row = x + p * BLOCK;
                std::fill_n(row, n, 0.f);
                for (size_t s = 0; s < station.at.size(); ++s) axpy(row, 1.f, lo_.data() + (s * P_ + p) * BLOCK, n);
                pow_block(row, theta, n);
            }
        };
        float mo[BLOCK], mr[BLOCK], sum[BLOCK];
        leg(station.out.data() + b_ * station.size, legs_.sz[g], xo_.data(), mo, false);
        leg(station.ret.data() + b_ * station.size, legs_.zs[g], xr_.data(), mr, true);
        pair_sum(sum, n);
        inclusive(value, sum, mo, mr, u.lot_scale, n);
    }

    // A station-access mode that leaves a vehicle at the station: park-and-ride and bike-and-ride
    void park_and_ride(float* value, int m, int64_t j0, int n) {
        const PurposeLogsum& u = setup_.purposes[r_];
        const Station& station = stations_[setup_.groups.slot[m]];
        const int g = model_.modes.transit[m];
        const int64_t lot = setup_.groups.lot[m] * model_.skims.S;  // where the mode's lot arrays start
        const int lots = static_cast<int>(station.at.size()), rows = lots * P_;
        const float theta = u.lot_scale / u.time_scale;
        float mo[BLOCK], mr[BLOCK], sum[BLOCK], acc[BLOCK];
        const int64_t band = b_ * station.size;  // where the band's access legs start
        station_rows(lo_.data(), station.at, station.out.data() + band, legs_.sz[g], nullptr, nullptr, j0, n);
        station_rows(lr_.data(), station.at, station.ret.data() + band, legs_.zs[g], model_.daily_cost + lot,
                     model_.shadow_price + lot, j0, n);
        if (u.formed) {
            station_money(lo_.data(), m, false, nullptr, j0, n);
            station_money(lr_.data(), m, true, model_.daily_cost + lot, j0, n);
        }
        exp_rows(lo_.data(), rows, n, mo);
        exp_rows(lr_.data(), rows, n, mr);
        std::fill_n(sum, n, 0.f);
        for (int p = 0; p < P_; ++p) {
            for (int q = p; q < P_; ++q) {
                std::fill_n(acc, n, 0.f);
                for (int l = 0; l < lots; ++l) {
                    add_product(acc, lo_.data() + (l * P_ + p) * BLOCK, lr_.data() + (l * P_ + q) * BLOCK, n);
                }
                pow_block(acc, theta, n);
                axpy(sum, departure_->W[p * P_ + q], acc, n);
            }
        }
        inclusive(value, sum, mo, mr, u.lot_scale, n);
    }

    void block(int64_t j0, int n, float* out) {
        const PurposeLogsum& u = setup_.purposes[r_];
        const Modes& modes = model_.modes;
        const ModeGroups& groups = setup_.groups;
        if (u.formed) damping(j0, n);
        // The walk and bike modes, which the bands and fare classes share
        for (int m : groups.active) {
            timing(m);
            active(row(m), modes.field(m), j0, n, u.legs[m].km_active, u.legs[m].max_km);
            over_parent_scale(row(m), m, j0, n);
        }
        // The block's share of free parking, if it has any
        const double* share = model_.free_share ? model_.free_share + r_ * Z_ + j0 : nullptr;
        if (share && std::none_of(share, share + n, [](double x) { return x > 0.0; })) share = nullptr;
        for (b_ = 0; b_ < model_.n_bands; ++b_) {
            // The car modes, which the fare classes share
            for (int m : groups.car) {
                const LegCoef& k = u.legs[b_ * M_ + m];
                const bool driver = modes.kind[m] == CAR_DRIVER;
                float* __restrict value = row(m);
                float* free = driver && share ? free_row(m) : nullptr;
                const float* by_destination = nullptr;
                int64_t stride = Z_;
                timing(m);
                if (driver && !departure_->W_parking.empty()) {
                    by_destination = departure_->W_parking.data() + b_ * P_ * P_ * Z_ + j0;
                }
                if (driver && !departure_->by_hours.empty()) {
                    hourly(j0, n);
                    by_destination = W_block_.data();
                    stride = BLOCK;
                }
                car(value, j0, n, k, by_destination, stride, free);
                if (driver) {
                    const double* __restrict parking = model_.parking_cost + j0;
                    const float cost = u.parking[b_];
                    for (int i = 0; i < n; ++i) value[i] += cost * static_cast<float>(parking[i]);
                    if (u.formed) {
                        const double share = model_.terms(r_, b_)[PARKING_SHARE];
                        for (int i = 0; i < n; ++i) paid_[i] = static_cast<float>(share * parking[i]);
                        add_money(value, paid_.data(), damp_once(), u.money[b_], 1.f, n);
                    }
                }
                over_parent_scale(value, m, j0, n);
                if (free) over_parent_scale(free, m, j0, n);
            }
            // The fare classes differ in the transit legs only
            for (f_ = 0; f_ < model_.n_fares; ++f_) {
                for (int m : groups.transit) {
                    timing(m);
                    walk_transit(row(m), m, j0, n);
                    over_parent_scale(row(m), m, j0, n);
                }
                for (int m : groups.stations) {
                    if (stations_[groups.slot[m]].at.empty()) {
                        std::fill_n(row(m), n, -INF);
                        continue;
                    }
                    timing(m);
                    if (modes.parks(m)) {
                        park_and_ride(row(m), m, j0, n);
                    } else {
                        kiss_and_ride(row(m), m, j0, n);
                    }
                    over_parent_scale(row(m), m, j0, n);
                }
                segments(j0, n, out + (b_ * model_.n_fares + f_) * N_LOGSUM_SEGMENTS * Z_ + j0, share);
            }
        }
    }

    // A mode's value of the block's destinations: with their zone and distance terms, over its parent's scale
    void over_parent_scale(float* value, int m, int64_t j0, int n) {
        if (model_.distance_terms && model_.distance_terms[m]) {
            const float* added = model_.distance_terms[m] + o_ * Z_ + j0;
            for (int i = 0; i < n; ++i) value[i] += added[i];
        }
        if (model_.zone_terms) {
            const double* zone = model_.zone_terms + (r_ * M_ + m) * Z_ + j0;
            for (int i = 0; i < n; ++i) value[i] += static_cast<float>(zone[i]);
        }
        const float inv = setup_.purposes[r_].inv[m];
        for (int i = 0; i < n; ++i) value[i] *= inv;
    }

    // Every segment's logsum, into rows of out Z apart. share, where the block has free parking: that share of the
    // logsum with the car drivers parking free takes the place of as much of the logsum with them paying
    void segments(int64_t j0, int n, float* out, const double* share) {
        for (int s = 0; s < N_LOGSUM_SEGMENTS; ++s) root(s, j0, n, out + s * Z_);
        if (!share) return;
        swap_free(n);
        float free[BLOCK];
        for (int s = 1; s < N_SEGMENTS; ++s) {  // the segments whose persons can drive and have a car
            root(s, j0, n, free);
            float* __restrict to = out + s * Z_;
            for (int i = 0; i < n; ++i) {
                to[i] = to[i] > -INF ? to[i] + static_cast<float>(share[i]) * (free[i] - to[i]) : to[i];
            }
        }
        swap_free(n);
    }

    // Exchanges the car drivers' values with and without parking
    void swap_free(int n) {
        for (int m : setup_.groups.car) {
            if (model_.modes.kind[m] == CAR_DRIVER) std::swap_ranges(row(m), row(m) + n, free_row(m));
        }
    }

    // Nests and root of segment s, from the leaves up. A mode's constant, or -inf where the segment can't use it, is
    // added before the largest of its nest is taken out: the exponential of a large constant overflows
    void root(int s, int64_t j0, int n, float* out) {
        const PurposeLogsum& u = setup_.purposes[r_];
        const Children& tree = setup_.children;
        const int N = model_.modes.n_nests;
        float offset[BLOCK], sum[BLOCK];
        for (int m = 0; m < M_; ++m) {
            const float asc = u.asc[s * M_ + m];
            const float* __restrict value = row(m);
            float* __restrict e = entry(m);
            for (int i = 0; i < n; ++i) e[i] = value[i] + asc;
            if (model_.zone_segment_terms) {
                const int cars = s < N_SEGMENTS ? s : s - (N_SEGMENTS - 1);  // 3 and 4: 1 and 2, under age
                const double* zone = model_.zone_segment_terms + ((b_ * N_SEGMENTS + cars) * M_ + m) * Z_ + j0;
                for (int i = 0; i < n; ++i) e[i] += static_cast<float>(zone[i]) * u.inv[m];
            }
        }
        // The nests backwards, each after its children, then the root (-1)
        for (int node = N - 1; node >= -1; --node) {
            const int at = node < 0 ? N : node;
            std::fill_n(offset, n, LOWEST);
            for (int c = tree.start[at]; c < tree.start[at + 1]; ++c) max_into(offset, entry(tree.item[c]), n);
            std::fill_n(sum, n, 0.f);
            for (int c = tree.start[at]; c < tree.start[at + 1]; ++c) {
                float* e = entry(tree.item[c]);
                axpy(e, -1.f, offset, n);
                exp_block(e, n);
                axpy(sum, 1.f, e, n);
            }
            log_block(sum, n);
            const float factor = u.factor[at];
            float* __restrict to = node < 0 ? out : entry(M_ + node);
            for (int i = 0; i < n; ++i) to[i] = factor * (sum[i] + offset[i]);
        }
    }
};

inline void destination_logsums(const Model& model, float* out) {
    const LogsumSetup setup(model);
    const StationLegs legs(model, setup.purposes);
    const int64_t Z = model.skims.Z;
    // A workspace per thread, allocated here: an exception cannot leave a parallel region. The region is given their
    // number, as another thread of the process may change the thread count meanwhile
    const int threads = omp_get_max_threads();
    std::vector<LogsumWorker> workers;
    workers.reserve(threads);
    for (int i = 0; i < threads; ++i) workers.emplace_back(model, setup, legs);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
    for (int64_t o0 = 0; o0 < Z; o0 += TILE) {
        LogsumWorker& worker = workers[omp_get_thread_num()];
        const int n = static_cast<int>(std::min<int64_t>(TILE, Z - o0));
        for (int64_t jb = 0; jb < Z; jb += STRIP) {
            worker.gather(o0, n, jb, std::min<int64_t>(Z, jb + STRIP));
            for (int r = 0; r < model.n_purposes; ++r) {
                for (int t = 0; t < n; ++t) worker.origin(o0 + t, r, out);
            }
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
    const int8_t* band;          // the person's VoT band; null: band 0 for every tour
    const double* person_terms;  // n, Modes::n; may be null
    const uint8_t* free_parking;  // n, tours that pay no parking; null: every tour pays
    const double* cost_scale;  // n, multiplies the cost coefficients of a tour, by income; may be null
};

// The observed choices of the tours, -1 where unknown, and what observed_tours writes for each. K: the estimated terms,
// N_ESTIMATED of them (estimated_term). The outputs come filled: terms with 0, offset with -inf, log_probability with NaN
struct Observed {
    const int8_t* mode;       // n, the mode's row
    const int8_t* out_hour;   // n
    const int8_t* ret_hour;   // n
    double* terms;            // n, Modes::n, pairs, K
    double* offset;           // n, Modes::n, pairs
    double* departure;        // n, pairs
    uint8_t* window;          // n, 24, 24
    double* log_probability;  // n, 2: of the mode, and of the hours given the mode
    double* parking_hours;    // n, 24: the utility of the hourly charge of a car driver by the hours away; come with 0
    double* parking_pairs;    // n, pairs: what that charge adds to the departure term of a car driver; come with 0
    double* shift_pairs;      // n, Modes::n, pairs: what a mode's shifts add to its departure term; come with 0
    // n, Modes::n, pairs, (cost, log_cost), 3: what of those terms the outbound legs, the return legs and what is paid
    // once a tour hold, which are damped by different distances; come with 0, or null
    float* paid;
};

struct DrawKeys {
    uint64_t seed, step_mode, step_lot, step_knr, step_hours;  // step_lot, step_knr: of a parked and a dropped mode
    const int64_t* purpose_code;  // NP
    const int64_t* station_id;    // S
    int64_t node_base;
};

// The stations of a tour's legs: the lot of a mode that leaves a vehicle there, both ways, or the outbound and return
// stations of one that drops its traveller; -1 for the other modes
struct Choices {
    int8_t *mode, *out_period, *ret_period, *out_hour, *ret_hour;
    int32_t *out_station, *ret_station;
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
    int P, M, N, n_pairs, n_leaves, n_nodes, n_sums;  // nodes: the nests, then one per mode; n_sums: of one purpose
    std::vector<float> zone_fares;  // of zone_fare_utilities, which the transit coefficients point into
    ModeGroups groups;
    Children children;
    const Timings timings;
    const bool by_mode;  // whether the expected sums hold those of each mode by outbound and return hour
    std::vector<int> pair_p, pair_q;
    std::vector<int32_t> leaf_mode;            // n_leaves
    int32_t station_leaves[2] = {0, 0};        // the leaves from the first station-access mode's to the last one's
    std::vector<TransitCoef> transit;          // NP, bands, person types, transit groups
    std::vector<LegCoef> legs;                 // NP, bands, M
    std::vector<double> lambda;                // NP, n_nodes
    std::vector<int32_t> parent;               // n_leaves + n_nodes
    std::vector<uint64_t> leaf_key, node_key;  // n_leaves, n_nodes
    std::vector<HourPairs> hours;              // timings, person types
    std::vector<double> free_D;                // timings, person types, P, P

    // tables: without, no hour pairs or departure terms, for a worker that takes the legs alone
    TourSetup(const Model& model, const DrawKeys& keys, bool by_mode = false, bool tables = true)
        : P(model.skims.P), M(model.modes.n), N(model.modes.n_nests), n_pairs(P * (P + 1) / 2),
          n_leaves(M * n_pairs), n_nodes(N + M), n_sums(M + n_pairs + (3 + (by_mode ? 2 * M : 0)) * HOURS),
          zone_fares(zone_fare_utilities(model)), groups(model.modes), children(model.modes), timings(model),
          by_mode(by_mode) {
        const Modes& modes = model.modes;
        for (int p = 0; p < P; ++p) {
            for (int q = p; q < P; ++q) {
                pair_p.push_back(p);
                pair_q.push_back(q);
            }
        }
        for (int m = 0; m < M; ++m) {
            parent.insert(parent.end(), n_pairs, N + m);
            leaf_mode.insert(leaf_mode.end(), n_pairs, m);
        }
        if (!groups.stations.empty()) {
            station_leaves[0] = groups.stations.front() * n_pairs;
            station_leaves[1] = (groups.stations.back() + 1) * n_pairs;
        }
        parent.insert(parent.end(), modes.nest_parent, modes.nest_parent + N);
        parent.insert(parent.end(), modes.nest, modes.nest + M);
        // A leaf's id depends only on its mode and periods: its error stays when other modes are disabled
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < n_pairs; ++k) {
                leaf_key.push_back(alt_key(10000 * modes.code[m] + 100 * pair_p[k] + pair_q[k]));
            }
        }
        for (int n = 0; n < N; ++n) node_key.push_back(alt_key(keys.node_base + 100 + modes.nest_code[n]));
        for (int m = 0; m < M; ++m) node_key.push_back(alt_key(keys.node_base + modes.code[m]));
        const int types = model.n_person_types, G = model.skims.n_transit;
        hours.resize(tables ? timings.size() * types : 0);
        free_D.resize(hours.size() * P * P);
        for (int r = 0; r < model.n_purposes; ++r) {
            lambda.insert(lambda.end(), model.nest_scale + r * N, model.nest_scale + (r + 1) * N);
            lambda.insert(lambda.end(), M, model.time_scale[r]);
            for (int b = 0; b < model.n_bands; ++b) {
                const std::vector<LegCoef> own = mode_legs(model, r, b);
                legs.insert(legs.end(), own.begin(), own.end());
                for (int t = 0; t < types; ++t) {
                    for (int g = 0; g < G; ++g) {
                        transit.push_back(fare_row_transit(model, r, b, model.fare_class[t] * G + g, zone_fares));
                    }
                }
            }
        }
        for (int i = 0; tables && i < timings.size(); ++i) {
            const int r = timings.purpose[i];
            for (int t = 0; t < types; ++t) {
                const int at = i * types + t, row = (r * types + t) * HOURS;
                set_hours(model, r, timings.mode[i], model.out_hour_type + row, model.ret_hour_type + row,
                          model.duration_type + row, hours[at]);
                departure_terms(hours[at], Window(), model.hour_period, P, free_D.data() + at * P * P);
            }
        }
    }
};

class TourWorker {
public:
    TourWorker(const Model& model, const Tours& tours, const DrawKeys& keys, const TourSetup& setup,
               const Choices& choices)
        : model_(model), tours_(tours), keys_(keys), setup_(setup), choices_(choices), P_(setup.P), M_(setup.M),
          D_(P_ * P_ + SPARE), out_(M_ * P_ + SPARE), ret_(M_ * P_ + SPARE), constant_(M_ + SPARE),
          V_(setup.n_leaves + SPARE), scaled_(std::max(setup.n_pairs, M_ + setup.N) + SPARE),
          share_(setup.n_leaves + SPARE), per_E_(P_ * P_ + SPARE), cum_(setup.n_nodes + SPARE),
          pairs_(M_ + SPARE), p_mode_(M_ + SPARE), value_(M_ + setup.N + SPARE), scaled_item_(M_ + setup.N + SPARE),
          sum_(setup.N + 1 + SPARE), lp_(setup.N + 1 + SPARE), stations_(setup.groups.stations.size()),
          g_(HOURS + SPARE), weight_(HOURS + SPARE), D_parking_(P_ * P_ + SPARE), per_parking_(P_ * P_ + SPARE),
          timed_(M_ + SPARE), D_free_(M_ + SPARE), D_mode_(M_ + SPARE) {
        if (setup.timings.size() > model.n_purposes) {
            busy_D_.resize(M_ * P_ * P_ + SPARE);
            charged_D_.resize(M_ * P_ * P_ + SPARE);
        }
        // The threads' workers are allocated together and write to these for every tour: without the spare room two
        // of them would write to one cache line, and wait for each other
        int most = 0;
        for (size_t s = 0; s < stations_.size(); ++s) {
            const int m = setup.groups.stations[s], k = model.modes.k[m];
            const bool parks = model.modes.parks(m);
            Station& station = stations_[s];
            station.at.reserve(k + 2 * SPARE);
            station.out.resize(k * P_ + SPARE);
            station.ret.resize(k * P_ + SPARE);
            station.cost.resize(k + SPARE);
            station.share.resize((parks ? k * setup.n_pairs : 0) + SPARE);
            station.key.resize((parks ? k : k * k) + SPARE);
            station.pick.resize(setup.n_pairs + SPARE);
            most = std::max(most, parks ? k : k * k);
        }
        station_.resize(most + SPARE);
        flat_.resize(2 * model.skims.n_transit + SPARE);
    }

    // All tours of one person, rows first .. last - 1. lot_use: parked modes * S sums. expected: NP * n_sums sums, or
    // null.
    void person(int64_t first, int64_t last, double* lot_use, double* expected) {
        Window window;
        bool busy = false;
        for (int64_t i = first; i < last; ++i) busy = tour(i, window, busy, lot_use, expected) || busy;
    }

    // The observed tours of one person, rows first .. last - 1; each blocks its observed hours for the ones after it.
    // probe: a worker on the probe model. lot_use: parked modes * S, not read
    void observe(int64_t first, int64_t last, TourWorker& probe, const Observed& seen, double* lot_use) {
        const int n_pairs = setup_.n_pairs;
        Window window;
        bool busy = false;
        for (int64_t i = first; i < last; ++i) {
            const int r = tours_.purpose[i];
            const HourPairs& hours = setup_.hours[r * model_.n_person_types + tours_.person_type[i]];
            const bool placed = tours_.destination[i] >= 0;  // without a destination the tour has no legs
            const double* D = D_.data();
            if (placed) {
                D = utilities(i, window, busy);
                for (int m = 0; m < M_; ++m) {
                    for (int k = 0; D_free_[m] != D && k < n_pairs; ++k) {
                        const int pq = setup_.pair_p[k] * P_ + setup_.pair_q[k];
                        if (D[pq] > NEG_INF) seen.shift_pairs[(i * M_ + m) * n_pairs + k] = D_free_[m][pq] - D[pq];
                    }
                }
            } else {
                departure_terms(hours, window, model_.hour_period, P_, D_.data());
            }
            for (int k = 0; k < n_pairs; ++k) {
                seen.departure[i * n_pairs + k] = D[setup_.pair_p[k] * P_ + setup_.pair_q[k]];
            }
            for (int h1 = 0; h1 < HOURS; ++h1) {
                for (int h2 = 0; h2 < HOURS; ++h2) seen.window[(i * HOURS + h1) * HOURS + h2] = window.has(h1, h2);
            }
            const int m = seen.mode[i], h1 = seen.out_hour[i], h2 = seen.ret_hour[i];
            const bool timed = h1 >= 0 && h2 >= 0;
            const double* D_parking = placed && pays_hourly(i) ? D_parking_.data() : nullptr;
            if (placed) {
                split_legs(i, probe, window, seen.terms + i * M_ * n_pairs * N_ESTIMATED,
                           seen.offset + i * M_ * n_pairs, seen.paid ? seen.paid + i * M_ * n_pairs * 6 : nullptr);
            }
            if (D_parking) {
                for (int n = 0; n < HOURS; ++n) seen.parking_hours[i * HOURS + n] = g_[n] * model_.time_scale[r];
                // on the hour terms of the observed car driver mode, which may have shifts
                const bool driver = m >= 0 && model_.modes.kind[m] == CAR_DRIVER;
                const double* with = driver ? D_mode_[m] : D_parking;
                const double* without = driver ? D_free_[m] : D;
                for (int k = 0; k < n_pairs; ++k) {
                    const int pq = setup_.pair_p[k] * P_ + setup_.pair_q[k];
                    if (without[pq] > NEG_INF) seen.parking_pairs[i * n_pairs + k] = with[pq] - without[pq];
                }
            }
            if (placed && m >= 0) {
                probabilities(r, hours, window, D, lot_use, nullptr, D_parking);
                double* lp = seen.log_probability + 2 * i;
                lp[0] = std::log(p_mode_[m]);
                if (timed && window.has(h1, h2)) {
                    const int p = model_.hour_period[h1], q = model_.hour_period[h2];
                    const int k = p * (2 * P_ - p - 1) / 2 + q;  // of the pair (p, q)
                    double x = timed_[m]->X[h1 * HOURS + h2];
                    if (D_parking && model_.modes.kind[m] == CAR_DRIVER) x += g_[h2 - h1];
                    lp[1] = std::log(share_[m * n_pairs + k]) + x - D_mode_[m][p * P_ + q] / model_.time_scale[r];
                } else if (timed) {
                    lp[1] = NEG_INF;
                }
            }
            if (timed) {
                window.block(h1, h2 < h1 ? HOURS : h2);  // overnight: the rest of the day
                busy = true;
            }
        }
    }

private:
    // A station-access mode's candidates of the tour's origin, their legs and their draws
    struct Station {
        std::vector<int32_t> at;
        std::vector<double> out, ret;  // station, period: the leg utilities
        std::vector<double> cost;      // station: the lot cost of a mode that leaves a vehicle there
        std::vector<double> share;     // pair, station: of such a mode, each lot's share of the pair
        std::vector<uint64_t> key;     // alternative keys of the stations, or of the (outbound, return) pairs
        std::vector<int32_t> pick;     // pair: the station, or station pair, drawn under it
        uint64_t chooser = 0;
    };

    const Model& model_;
    const Tours& tours_;
    const DrawKeys& keys_;
    const TourSetup& setup_;
    const Choices& choices_;
    const int P_, M_;
    std::vector<double> D_, out_, ret_, constant_, V_, scaled_, share_, per_E_, cum_;
    std::vector<double> pairs_, p_mode_, value_, scaled_item_, sum_, lp_, station_;
    std::vector<float> flat_;  // transit group, out and back: the flat fares of the tour's zones
    std::vector<Station> stations_;
    // Of a car driver who pays an hourly charge: its utility over time_scale by the hours between the two departures,
    // the exponential of that, the departure terms with it, and per_E_ for those who pay (probabilities)
    std::vector<double> g_, weight_, D_parking_, per_parking_;
    // Of each mode of the tour that utilities took last: its hour pairs, its departure terms without the hourly charge
    // and those that its utilities take. Where a mode has shifts, the departure terms of a busy person, and of one who
    // pays by the hour, M, P * P
    std::vector<const HourPairs*> timed_;
    std::vector<const double*> D_free_, D_mode_;
    std::vector<double> busy_D_, charged_D_;
    // The cost of the tour that set_cost took last: whether it is a Money, its coefficients times the tour's factor,
    // and the damping of what is paid once a tour
    bool formed_ = false;
    Money money_{};
    double damp_once_ = 1.0;

    void set_cost(int64_t i, int r, int band) {
        formed_ = model_.formed(r);
        if (!formed_) return;
        money_ = model_.money(r, band);
        const double factor = tours_.cost_scale ? tours_.cost_scale[i] : 1.0;
        money_.linear *= factor;
        money_.log *= factor;
        const int64_t Z = model_.skims.Z, cell = tours_.origin[i] * Z + tours_.destination[i];
        damp_once_ = money_.damp(model_.skims.road[(model_.ref_period * N_ROAD + R_DISTANCE) * Z * Z + cell]);
    }
    double once(double paid) const { return damp_once_ * money_.utility(paid); }

    bool free_parker(int64_t i) const { return tours_.free_parking && tours_.free_parking[i]; }
    bool pays_hourly(int64_t i) const {
        return model_.parking_rate && model_.parking_rate[tours_.destination[i]] > 0.0 && !free_parker(i);
    }

    // Leg utilities of one tour, by mode (or candidate station) and period, at the cost of VoT band `band`
    void legs(int r, int band, int type, int64_t o, int64_t d) {
        const Skims& s = model_.skims;
        const Modes& modes = model_.modes;
        const ModeGroups& groups = setup_.groups;
        const int64_t Z = s.Z, S = s.S, ZZ = Z * Z, ZS = Z * S;
        const int rb = r * model_.n_bands + band;  // the purpose and band
        const TransitCoef* fare = setup_.transit.data() + (rb * model_.n_person_types + type) * s.n_transit;  // groups
        const LegCoef* k = setup_.legs.data() + rb * M_;
        const int32_t N = model_.n_fare_zones, a = model_.zone_of(o), b = model_.zone_of(d);
        for (int g = 0; g < s.n_transit; ++g) {
            flat_[2 * g] = flat_fare(fare[g], a, b, N);
            flat_[2 * g + 1] = flat_fare(fare[g], b, a, N);
        }
        for (int p = 0; p < P_; ++p) {
            const int64_t tp = s.transit_period[p];
            for (int back = 0; back < 2; ++back) {
                const int64_t cell = back ? d * Z + o : o * Z + d;
                const float* road = s.road + (p * N_ROAD) * ZZ + cell;
                double* u = back ? ret_.data() : out_.data();
                for (int m : groups.car) {
                    u[m * P_ + p] = car_leg(road[0], road[ZZ], road[2 * ZZ], k[m].time, k[m].km, k[m].toll);
                }
                for (int m : groups.transit) {
                    const int g = modes.transit[m];
                    const float* pt = s.transit_of(g) + (tp * N_TRANSIT) * ZZ + cell;
                    u[m * P_ + p] =
                        transit_leg(pt[0], pt[ZZ], pt[2 * ZZ], pt[3 * ZZ], road[ZZ], fare[g], flat_[2 * g + back]);
                }
                for (int m : groups.active) {
                    u[m * P_ + p] = active_leg(s.active[modes.field(m) * ZZ + cell], k[m].km_active, k[m].max_km);
                }
                if (!formed_) continue;
                const double damp = money_.damp(road[ZZ]);
                for (int m : groups.car) u[m * P_ + p] += damp * money_.utility(car_paid(road[ZZ], road[2 * ZZ], k[m]));
                for (int m : groups.transit) {
                    const int g = modes.transit[m], row = model_.fare_class[type] * s.n_transit + g;
                    const float boardings = s.transit_of(g)[(tp * N_TRANSIT + T_BOARDINGS) * ZZ + cell];
                    const float paid = model_.transit_paid(row, back ? b : a, back ? a : b, boardings, road[ZZ]);
                    u[m * P_ + p] += damp * money_.utility(paid);
                }
            }
            // Station legs: by car or bike between the home zone and the station, by transit between the station and d
            for (size_t i = 0; i < stations_.size(); ++i) {
                const int m = groups.stations[i];
                const LegCoef access = k[m];  // of the leg between home and the station
                const bool bike = modes.kind[m] == BIKE_AND_RIDE;  // the same in every period
                const TransitCoef& t = fare[modes.transit[m]];
                const float* transit_zs = s.transit_zs_of(modes.transit[m]);
                const float* transit_sz = s.transit_sz_of(modes.transit[m]);
                const int32_t* at = stations_[i].at.data();
                double* out = stations_[i].out.data();
                double* ret = stations_[i].ret.data();
                const int n = static_cast<int>(stations_[i].at.size());
                for (int c = 0; c < n; ++c) {
                    const int64_t l = at[c];
                    const float* car_out = s.road_zs + (p * N_ROAD) * ZS + o * S + l;
                    const float* car_ret = s.road_sz + (p * N_ROAD) * ZS + l * Z + o;
                    const float* pt_out = transit_sz + (tp * N_TRANSIT) * ZS + l * Z + d;
                    const float* pt_ret = transit_zs + (tp * N_TRANSIT) * ZS + d * S + l;
                    const int32_t z = model_.station_zone_of(l);
                    const double to_d = transit_leg(pt_out[0], pt_out[ZS], pt_out[2 * ZS], pt_out[3 * ZS],
                                                    s.road_sz[(p * N_ROAD + R_DISTANCE) * ZS + l * Z + d], t,
                                                    flat_fare(t, z, b, N));
                    const double from_d = transit_leg(pt_ret[0], pt_ret[ZS], pt_ret[2 * ZS], pt_ret[3 * ZS],
                                                      s.road_zs[(p * N_ROAD + R_DISTANCE) * ZS + d * S + l], t,
                                                      flat_fare(t, b, z, N));
                    if (bike) {
                        out[c * P_ + p] = to_d + active_leg(s.bike_zs[o * S + l], access.km_active, access.max_km);
                        ret[c * P_ + p] = from_d + active_leg(s.bike_sz[l * Z + o], access.km_active, access.max_km);
                    } else {
                        out[c * P_ + p] = to_d + car_leg(car_out[0], car_out[ZS], car_out[2 * ZS], access.time,
                                                         access.km, access.toll);
                        ret[c * P_ + p] = from_d + car_leg(car_ret[0], car_ret[ZS], car_ret[2 * ZS], access.time,
                                                           access.km, access.toll);
                    }
                    if (!formed_) continue;
                    // What the two legs pay: the access leg, none by bike, and the fare between station and d
                    const int64_t field = p * N_ROAD + R_DISTANCE;
                    const int row = model_.fare_class[type] * s.n_transit + modes.transit[m];
                    const float fare_out = model_.transit_paid(row, z, b, pt_out[T_BOARDINGS * ZS],
                                                               s.road_sz[field * ZS + l * Z + d]);
                    const float fare_ret = model_.transit_paid(row, b, z, pt_ret[T_BOARDINGS * ZS],
                                                               s.road_zs[field * ZS + d * S + l]);
                    double pays_out = money_.utility(fare_out), pays_ret = money_.utility(fare_ret);
                    if (!bike) {
                        pays_out += money_.utility(car_paid(car_out[ZS], car_out[2 * ZS], access));
                        pays_ret += money_.utility(car_paid(car_ret[ZS], car_ret[2 * ZS], access));
                    }
                    out[c * P_ + p] += money_.damp(s.road[field * ZZ + o * Z + d]) * pays_out;
                    ret[c * P_ + p] += money_.damp(s.road[field * ZZ + d * Z + o]) * pays_ret;
                }
            }
        }
        for (size_t i = 0; i < stations_.size(); ++i) {
            const int m = groups.stations[i];
            if (!modes.parks(m)) continue;
            Station& station = stations_[i];
            const double* daily_cost = model_.daily_cost + groups.lot[m] * S;
            const double* shadow_price = model_.shadow_price + groups.lot[m] * S;
            for (size_t c = 0; c < station.at.size(); ++c) {
                const int64_t l = station.at[c];
                const double lot = formed_ ? once(daily_cost[l]) : model_.terms(r, band)[COST] * daily_cost[l];
                station.cost[c] = lot + shadow_price[l];
            }
        }
    }

    // The legs of a tour and the utilities of its leaves, in V_; returns its departure terms D, those of the whole day
    // unless earlier tours have made the person busy
    const double* utilities(int64_t i, const Window& window, bool busy) {
        const Modes& modes = model_.modes;
        const int r = tours_.purpose[i], type = tours_.person_type[i], segment = tours_.segment[i];
        const int band = tours_.band ? tours_.band[i] : 0;
        const int64_t o = tours_.origin[i], d = tours_.destination[i];
        const int table = r * model_.n_person_types + type;
        const HourPairs& hours = setup_.hours[table];
        const double* D = setup_.free_D.data() + table * P_ * P_;
        if (busy) {
            departure_terms(hours, window, model_.hour_period, P_, D_.data());
            D = D_.data();
        }

        const bool no_car = segment == 0 || !tours_.can_drive[i];
        for (int m = 0; m < M_; ++m) {
            constant_[m] = no_car && modes.drives(m) ? NEG_INF : model_.asc[(r * N_SEGMENTS + segment) * M_ + m];
            if (tours_.person_terms) constant_[m] += tours_.person_terms[i * M_ + m];
        }
        const double* c = model_.terms(r, band);
        const bool free = free_parker(i), hourly = pays_hourly(i);
        set_cost(i, r, band);
        for (int m = 0; m < M_; ++m) {
            if (modes.kind[m] == CAR_DRIVER && !free) {
                constant_[m] += formed_ ? once(c[PARKING_SHARE] * model_.parking_cost[d])
                                        : c[COST] * c[PARKING_SHARE] * model_.parking_cost[d];
            }
        }
        if (hourly) {
            const double k = formed_ ? c[PARKING_SHARE] : c[COST] * c[PARKING_SHARE] / model_.time_scale[r];
            parking_charges(model_, d, k, g_.data());
            if (formed_) {
                for (int n = 0; n < HOURS; ++n) g_[n] = once(g_[n]) / model_.time_scale[r];
            }
            for (int n = 0; n < HOURS; ++n) weight_[n] = std::exp(g_[n]);
            departure_terms(hours, window, model_.hour_period, P_, D_parking_.data(), weight_.data());
        }

        for (int m = 0; m < M_; ++m) {
            const int t = setup_.timings.of[r * M_ + m];
            const HourPairs* own = &hours;
            const double* without = D;
            if (t != r) {  // the mode's shifts
                const int at = t * model_.n_person_types + type;
                own = &setup_.hours[at];
                without = setup_.free_D.data() + at * P_ * P_;
                if (busy) {
                    double* to = busy_D_.data() + m * P_ * P_;
                    departure_terms(*own, window, model_.hour_period, P_, to);
                    without = to;
                }
            }
            const double* with = without;
            if (hourly && modes.kind[m] == CAR_DRIVER) {
                with = D_parking_.data();
                if (t != r) {
                    double* to = charged_D_.data() + m * P_ * P_;
                    departure_terms(*own, window, model_.hour_period, P_, to, weight_.data());
                    with = to;
                }
            }
            timed_[m] = own;
            D_free_[m] = without;
            D_mode_[m] = with;
        }

        for (size_t s = 0; s < stations_.size(); ++s) {
            const int m = setup_.groups.stations[s];
            candidates(model_.candidates + modes.at[m], modes.k[m], o, stations_[s].at);
        }
        legs(r, band, type, o, d);

        const int n_pairs = setup_.n_pairs;
        const double lot_scale = model_.lot_scale[r];
        // Kiss-and-ride: each leg's logsum over its own station, in the mode's rows of out_ and ret_
        for (size_t s = 0; s < stations_.size(); ++s) {
            const int m = setup_.groups.stations[s];
            if (modes.parks(m)) continue;
            const Station& station = stations_[s];
            const int n = static_cast<int>(station.at.size());
            for (int p = 0; p < P_; ++p) {
                for (int back = 0; back < 2; ++back) {
                    const std::vector<double>& leg = back ? station.ret : station.out;
                    for (int l = 0; l < n; ++l) station_[l] = leg[l * P_ + p] / lot_scale;
                    (back ? ret_ : out_)[m * P_ + p] = lot_scale * log_sum_exp(station_.data(), n);
                }
            }
        }
        for (int m = 0; m < M_; ++m) {
            double* V = V_.data() + m * n_pairs;
            const int slot = setup_.groups.slot[m];
            Station* lots = slot >= 0 && modes.parks(m) ? &stations_[slot] : nullptr;
            const int n_lots = lots ? static_cast<int>(lots->at.size()) : 0;
            const double constant = constant_[m];
            const double* departure = D_mode_[m];
            for (int k = 0; k < n_pairs; ++k) {
                const int p = setup_.pair_p[k], q = setup_.pair_q[k];
                double legs_pq;
                if (lots) {
                    for (int l = 0; l < n_lots; ++l) {
                        station_[l] = (lots->out[l * P_ + p] + lots->ret[l * P_ + q] + lots->cost[l]) / lot_scale;
                    }
                    legs_pq = lot_scale * log_sum_exp(station_.data(), n_lots, lots->share.data() + k * n_lots);
                } else {
                    legs_pq = out_[m * P_ + p] + ret_[m * P_ + q];
                }
                V[k] = constant + departure[p * P_ + q] + legs_pq;
            }
        }
        return D;
    }

    // Returns whether a tour was placed in the person's day
    bool tour(int64_t i, Window& window, bool busy, double* lot_use, double* expected) {
        const Modes& modes = model_.modes;
        const int r = tours_.purpose[i];
        const HourPairs& hours = setup_.hours[r * model_.n_person_types + tours_.person_type[i]];
        const double* D = utilities(i, window, busy);
        const bool hourly = pays_hourly(i);
        const int n_pairs = setup_.n_pairs;
        const double lot_scale = model_.lot_scale[r];

        const uint64_t pid = tours_.person_id[i];
        const uint64_t code = keys_.purpose_code[r], instance = tours_.instance[i];
        auto chooser = [&](uint64_t step) { return chooser_key(keys_.seed, step, pid, code, instance); };
        const Tree tree{setup_.n_leaves, setup_.n_nodes, setup_.parent.data(),
                        setup_.lambda.data() + r * setup_.n_nodes, setup_.node_key.data()};

        // The period pairs of the station-access modes are nests of their stations, lots or (outbound, return) station
        // pairs, so that these are alternatives of the one maximisation too. Each period pair has its own chooser key
        for (size_t s = 0; s < stations_.size(); ++s) {
            const int m = setup_.groups.stations[s];
            Station& station = stations_[s];
            const int n = static_cast<int>(station.at.size());
            if (modes.parks(m)) {
                for (int l = 0; l < n; ++l) station.key[l] = alt_key(keys_.station_id[station.at[l]]);
            } else {
                for (int a = 0; a < n; ++a) {
                    const uint64_t first = alt_key(keys_.station_id[station.at[a]]);
                    for (int b = 0; b < n; ++b) {
                        station.key[a * n + b] = alt_key(static_cast<int64_t>(first + keys_.station_id[station.at[b]]));
                    }
                }
            }
            station.chooser = chooser(modes.parks(m) ? keys_.step_lot : keys_.step_knr);
        }
        const int32_t first = setup_.station_leaves[0], end = setup_.station_leaves[1];
        auto below = [&](int32_t j, double floor, double& u) {
            if (j < first || j >= end) return false;  // without a lookup: every leaf asks
            const int m = setup_.leaf_mode[j], slot = setup_.groups.slot[m];
            if (slot < 0) return false;
            Station& station = stations_[slot];
            const int k = j - m * n_pairs, p = setup_.pair_p[k], q = setup_.pair_q[k];
            const int n = static_cast<int>(station.at.size());
            const double base = constant_[m] + D_mode_[m][p * P_ + q];
            int count = n;
            if (modes.parks(m)) {
                for (int l = 0; l < n; ++l) {
                    station_[l] = base + station.out[l * P_ + p] + station.ret[l * P_ + q] + station.cost[l];
                }
            } else {
                for (int a = 0; a < n; ++a) {
                    for (int b = 0; b < n; ++b) {
                        station_[a * n + b] = base + station.out[a * P_ + p] + station.ret[b * P_ + q];
                    }
                }
                count = n * n;
            }
            u = draw_nest(station_.data(), station.key.data(), count, lot_scale, model_.time_scale[r],
                          mix64(station.chooser ^ setup_.leaf_key[j]), alt_key(keys_.node_base), floor,
                          station.pick[k]);
            return true;
        };
        const int32_t leaf =
            draw_tree(tree, V_.data(), nullptr, setup_.leaf_key.data(), chooser(keys_.step_mode), cum_.data(), below);

        // the probabilities only for the tours that need them: all with expected, else those that can park at a lot of
        // a priced mode, whose use the lot prices follow
        bool can_park = false;
        for (size_t s = 0; s < stations_.size(); ++s) {
            const int m = setup_.groups.stations[s];
            can_park = can_park || (modes.priced[m] && !stations_[s].at.empty() && constant_[m] != NEG_INF);
        }
        if (expected || can_park) {
            double* sums = expected ? expected + r * setup_.n_sums : nullptr;
            probabilities(r, hours, window, D, lot_use, sums, hourly ? D_parking_.data() : nullptr);
        }

        int mode = -1, p = -1, q = -1, h_out = -1, h_ret = -1, out_station = -1, ret_station = -1;
        if (leaf >= 0) {
            const int m = setup_.leaf_mode[leaf], k = leaf - m * n_pairs, slot = setup_.groups.slot[m];
            mode = m;
            p = setup_.pair_p[k];
            q = setup_.pair_q[k];
            if (slot >= 0) {  // a lot, or an (outbound, return) station pair
                const Station& station = stations_[slot];
                const int32_t drawn = station.pick[k], n = static_cast<int32_t>(station.at.size());
                out_station = station.at[modes.parks(m) ? drawn : drawn / n];
                ret_station = station.at[modes.parks(m) ? drawn : drawn % n];
            }
            const uint64_t key = chooser(keys_.step_hours);  // MNL over the free hour pairs on X
            const double* g = hourly && modes.kind[m] == CAR_DRIVER ? g_.data() : nullptr;
            double best = NEG_INF;
            for (int h1 = 0; h1 < HOURS; ++h1) {
                if (model_.hour_period[h1] != p) continue;
                for (int h2 = h1; h2 < HOURS; ++h2) {
                    if (model_.hour_period[h2] != q || !window.has(h1, h2)) continue;
                    double v = timed_[m]->X[h1 * HOURS + h2] + gumbel(key, alt_key(h1 * HOURS + h2));
                    if (g) v += g[h2 - h1];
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
        choices_.out_station[i] = out_station;
        choices_.ret_station[i] = ret_station;
        return leaf >= 0;
    }

    // What each estimated term multiplies in the legs of every mode and period pair of an observed tour (terms: M,
    // pairs, K) and what the legs hold beyond the terms (offset: M, pairs), after utilities() on the tour. probe's legs
    // have one term each; a station-access mode takes them at the shares of its lots or stations, which by the envelope
    // theorem gives the slope of its log-sum, and the rest of the log-sum goes to the offset. A car driver's hourly
    // charge is split in the same way: cost and log_cost take their mean over the pair's free hour pairs under the car
    // driver's own probabilities, and the offset the rest of what the charge adds to the departure term D
    void split_legs(int64_t i, TourWorker& probe, const Window& window, double* terms, double* offset, float* paid) {
        const Modes& modes = model_.modes;
        const int r = tours_.purpose[i], type = tours_.person_type[i], n_pairs = setup_.n_pairs, K = N_ESTIMATED;
        const int band = tours_.band ? tours_.band[i] : 0;
        const int64_t o = tours_.origin[i], d = tours_.destination[i];
        const double lot_scale = model_.lot_scale[r];
        // Kiss-and-ride: each leg's shares over its stations, in the mode's share by (leg, period, station)
        for (size_t s = 0; s < stations_.size(); ++s) {
            probe.stations_[s].at = stations_[s].at;
            if (modes.parks(setup_.groups.stations[s])) continue;
            Station& station = stations_[s];
            const int n = static_cast<int>(station.at.size());
            station.share.resize(2 * P_ * n);
            for (int back = 0; back < 2; ++back) {
                const std::vector<double>& leg = back ? station.ret : station.out;
                for (int p = 0; p < P_; ++p) {
                    for (int l = 0; l < n; ++l) station_[l] = leg[l * P_ + p] / lot_scale;
                    log_sum_exp(station_.data(), n, station.share.data() + (back * P_ + p) * n);
                }
            }
        }
        // The true legs first, in offset: -inf where the mode can't make the pair or the person can't use the mode
        for (int m = 0; m < M_; ++m) {
            const int slot = setup_.groups.slot[m];
            for (int k = 0; k < n_pairs; ++k) {
                const int p = setup_.pair_p[k], q = setup_.pair_q[k];
                double legs_pq = out_[m * P_ + p] + ret_[m * P_ + q];
                if (slot >= 0 && modes.parks(m)) {
                    const Station& lots = stations_[slot];
                    const int n = static_cast<int>(lots.at.size());
                    for (int l = 0; l < n; ++l) {
                        station_[l] = (lots.out[l * P_ + p] + lots.ret[l * P_ + q] + lots.cost[l]) / lot_scale;
                    }
                    legs_pq = lot_scale * log_sum_exp(station_.data(), n);
                }
                offset[m * n_pairs + k] = constant_[m] == NEG_INF ? NEG_INF : legs_pq;
            }
        }
        const bool free = free_parker(i), hourly = pays_hourly(i);
        double charge[HOURS] = {};
        std::vector<double> sum(P_ * P_);
        if (hourly) parking_charges(model_, d, 1.0, charge);
        // The mean of a value by the hours away over each period pair's free hour pairs of each car driver mode, into
        // mean, M, P * P
        auto mean_by_pair = [&](const double* value, std::vector<double>& mean) {
            for (int m = 0; m < M_; ++m) {
                if (modes.kind[m] != CAR_DRIVER) continue;
                double weighted[HOURS];
                for (int n = 0; n < HOURS; ++n) weighted[n] = weight_[n] * value[n];
                double* to = mean.data() + m * P_ * P_;
                departure_sums(*timed_[m], window, model_.hour_period, P_, sum.data(), weight_.data());
                departure_sums(*timed_[m], window, model_.hour_period, P_, to, weighted);
                for (int pq = 0; pq < P_ * P_; ++pq) to[pq] = sum[pq] > 0.0 ? to[pq] / sum[pq] : 0.0;
            }
        };
        std::vector<double> mean_charge(M_ * P_ * P_, 0.0);  // of the period pairs, in currency
        std::vector<double> mean_money(M_ * P_ * P_);        // the same of a probe's utility of the charge
        if (hourly) mean_by_pair(charge, mean_charge);
        for (int t = 0; t < K; ++t) {
            const int term = estimated_term(t);
            const double share = probe.model_.terms(r * K + t, 0)[PARKING_SHARE];
            probe.set_cost(i, r * K + t, 0);
            probe.legs(r * K + t, 0, type, o, d);
            std::fill(mean_money.begin(), mean_money.end(), 0.0);
            if (hourly && probe.formed_) {
                double value[HOURS];
                for (int n = 0; n < HOURS; ++n) value[n] = probe.once(share * charge[n]);
                mean_by_pair(value, mean_money);
            }
            for (int m = 0; m < M_; ++m) {
                const int slot = setup_.groups.slot[m];
                for (int k = 0; k < n_pairs; ++k) {
                    if (offset[m * n_pairs + k] == NEG_INF) continue;
                    const int p = setup_.pair_p[k], q = setup_.pair_q[k];
                    double out = 0.0, ret = 0.0, once = 0.0;  // of the legs and of what is paid once a tour
                    if (slot < 0) {
                        out = probe.out_[m * P_ + p];
                        ret = probe.ret_[m * P_ + q];
                    } else {
                        const Station& station = stations_[slot];
                        const Station& legs = probe.stations_[slot];
                        const int n = static_cast<int>(station.at.size());
                        const double* share = station.share.data();
                        for (int l = 0; l < n; ++l) {  // a lot or station without a share may be out of reach
                            if (modes.parks(m)) {
                                const double w = share[k * n + l];
                                if (w > 0.0) {
                                    out += w * legs.out[l * P_ + p];
                                    ret += w * legs.ret[l * P_ + q];
                                    once += w * legs.cost[l];
                                }
                            } else {
                                const double w_out = share[p * n + l], w_ret = share[(P_ + q) * n + l];
                                if (w_out > 0.0) out += w_out * legs.out[l * P_ + p];
                                if (w_ret > 0.0) ret += w_ret * legs.ret[l * P_ + q];
                            }
                        }
                    }
                    if ((term == COST || term == LOG_COST) && modes.kind[m] == CAR_DRIVER && !free) {
                        const int64_t at = (m * P_ + p) * P_ + q;
                        if (probe.formed_) {
                            once += probe.once(share * model_.parking_cost[d]) + mean_money[at];
                        } else {
                            once += share * (model_.parking_cost[d] + mean_charge[at]);
                        }
                    }
                    terms[(m * n_pairs + k) * K + t] = out + ret + once;
                    if (paid && (term == COST || term == LOG_COST)) {
                        float* to = paid + ((m * n_pairs + k) * 2 + (term == LOG_COST)) * 3;
                        to[0] = static_cast<float>(out);
                        to[1] = static_cast<float>(ret);
                        to[2] = static_cast<float>(once);
                    }
                }
            }
        }
        const double* beta = model_.terms(r, band);
        if (hourly && formed_) {  // the mean utility of the charge
            double value[HOURS];
            for (int n = 0; n < HOURS; ++n) value[n] = g_[n] * model_.time_scale[r];
            mean_by_pair(value, mean_money);
        }
        for (int m = 0; m < M_; ++m) {
            for (int k = 0; k < n_pairs; ++k) {
                double& rest = offset[m * n_pairs + k];
                if (rest == NEG_INF) continue;
                if (setup_.groups.slot[m] < 0) {
                    rest = 0.0;  // the probes are the legs themselves
                    const int pq = setup_.pair_p[k] * P_ + setup_.pair_q[k];
                    if (hourly && modes.kind[m] == CAR_DRIVER && D_free_[m][pq] > NEG_INF) {
                        const int64_t at = static_cast<int64_t>(m) * P_ * P_ + pq;
                        const double mean =
                            formed_ ? mean_money[at] : beta[COST] * beta[PARKING_SHARE] * mean_charge[at];
                        rest = D_mode_[m][pq] - D_free_[m][pq] - mean;
                    }
                    continue;
                }
                for (int t = 0; t < K; ++t) rest -= beta[estimated_term(t)] * terms[(m * n_pairs + k) * K + t];
            }
        }
    }

    // The tour's nested logit probabilities: those of its lots are added to lot_use, by parked mode, and, unless sums is
    // null, those of its modes, period pairs, outbound hours, return hours and hours between the two to sums.
    // D_parking: the departure terms of the car drivers where they pay an hourly charge, else null
    void probabilities(int r, const HourPairs& hours, const Window& window, const double* D, double* lot_use,
                       double* sums, const double* D_parking = nullptr) {
        const Modes& modes = model_.modes;
        const Children& tree = setup_.children;
        const int n_pairs = setup_.n_pairs, N = setup_.N;
        const double* lambda = setup_.lambda.data() + r * setup_.n_nodes;  // the nests first
        const double time_scale = model_.time_scale[r];
        // value_: the inclusive value of each mode (m) and nest (M + n). sum_: ln sum exp over the children of each
        // nest and of the root (N), each child's value over the node's scale, which scaled_item_ keeps
        for (int m = 0; m < M_; ++m) {
            for (int k = 0; k < n_pairs; ++k) scaled_[k] = V_[m * n_pairs + k] / time_scale;
            pairs_[m] = log_sum_exp(scaled_.data(), n_pairs, share_.data() + m * n_pairs);
            value_[m] = time_scale * pairs_[m];
        }
        for (int node = N - 1; node >= -1; --node) {  // the nests backwards, each after its children, then the root
            const int at = node < 0 ? N : node;
            const double scale = node < 0 ? 1.0 : lambda[node];
            const int first = tree.start[at], count = tree.start[at + 1] - first;
            for (int c = 0; c < count; ++c) {
                const int item = tree.item[first + c];
                scaled_[c] = value_[item] / scale;
                scaled_item_[item] = scaled_[c];
            }
            sum_[at] = log_sum_exp(scaled_.data(), count);
            if (node >= 0) value_[M_ + node] = scale * sum_[at];
        }
        // ln probability of each node, from the root (N) down: its parent's + its scaled value - the parent's ln sum
        lp_[N] = 0.0;
        for (int n = 0; n < N; ++n) {
            const int up = modes.nest_parent[n] < 0 ? N : modes.nest_parent[n];
            lp_[n] = lp_[up] + scaled_item_[M_ + n] - sum_[up];
        }
        for (int m = 0; m < M_; ++m) {
            const int up = modes.nest[m] < 0 ? N : modes.nest[m];
            p_mode_[m] = pairs_[m] == NEG_INF ? 0.0 : std::exp(lp_[up] + scaled_item_[m] - sum_[up]);
        }
        for (size_t s = 0; s < stations_.size(); ++s) {
            const int m = setup_.groups.stations[s];
            if (!modes.parks(m)) continue;
            const Station& station = stations_[s];
            const int n_lots = static_cast<int>(station.at.size());
            double* use = lot_use + setup_.groups.lot[m] * model_.skims.S;
            for (int l = 0; l < n_lots; ++l) {
                double in_mode = 0.0;
                for (int k = 0; k < n_pairs; ++k) in_mode += share_[m * n_pairs + k] * station.share[k * n_lots + l];
                use[station.at[l]] += p_mode_[m] * in_mode;
            }
        }
        if (!sums) return;

        double* pair_sums = sums + M_;
        const bool shifts = std::any_of(timed_.begin(), timed_.begin() + M_, [&](auto* own) { return own != &hours; });
        for (int m = 0; m < M_; ++m) sums[m] += p_mode_[m];
        for (int k = 0; k < n_pairs; ++k) {
            double p_pair = 0.0;
            for (int m = 0; m < M_; ++m) p_pair += p_mode_[m] * share_[m * n_pairs + k];
            pair_sums[k] += p_pair;
            // the pair's probability per unit of E of its free hour pairs
            const int pq = setup_.pair_p[k] * P_ + setup_.pair_q[k];
            // the car drivers' share of it has hours of its own where they pay by the hour, per unit of E * weight_,
            // and the modes with shifts are added below
            if (D_parking || shifts) {
                double parking = 0.0, others = 0.0;
                for (int m = 0; m < M_; ++m) {
                    if (timed_[m] != &hours) continue;
                    (D_parking && modes.kind[m] == CAR_DRIVER ? parking : others) +=
                        p_mode_[m] * share_[m * n_pairs + k];
                }
                if (D_parking) {
                    per_parking_[pq] = parking > 0.0 ? parking * std::exp(hours.top - D_parking[pq] / time_scale) : 0.0;
                }
                p_pair = others;
            }
            per_E_[pq] = p_pair > 0.0 ? p_pair * std::exp(hours.top - D[pq] / time_scale) : 0.0;
        }
        double* out_sums = pair_sums + n_pairs;
        double* ret_sums = out_sums + HOURS;
        double* duration_sums = ret_sums + HOURS;
        for (int h1 = 0; h1 < HOURS; ++h1) {
            for (int h2 = h1; h2 < HOURS; ++h2) {
                if (!window.has(h1, h2)) continue;
                const int pq = model_.hour_period[h1] * P_ + model_.hour_period[h2];
                double p_hours = per_E_[pq] * hours.E[h1 * HOURS + h2];
                if (D_parking) p_hours += per_parking_[pq] * hours.E[h1 * HOURS + h2] * weight_[h2 - h1];
                out_sums[h1] += p_hours;
                ret_sums[h2] += p_hours;
                duration_sums[h2 - h1] += p_hours;
            }
        }
        // by mode: M rows of 24 by outbound hour, then M by return hour
        double* mode_sums = setup_.by_mode ? duration_sums + HOURS : nullptr;
        if (!shifts && !mode_sums) return;
        for (int m = 0; m < M_; ++m) {
            const bool own = timed_[m] != &hours;
            if ((!own && !mode_sums) || p_mode_[m] == 0.0) continue;
            const HourPairs& of = *timed_[m];
            const bool charged = D_parking && modes.kind[m] == CAR_DRIVER;
            for (int k = 0; k < n_pairs; ++k) {
                const int pq = setup_.pair_p[k] * P_ + setup_.pair_q[k];
                const double p = p_mode_[m] * share_[m * n_pairs + k];
                per_E_[pq] = p > 0.0 ? p * std::exp(of.top - D_mode_[m][pq] / time_scale) : 0.0;
            }
            for (int h1 = 0; h1 < HOURS; ++h1) {
                for (int h2 = h1; h2 < HOURS; ++h2) {
                    if (!window.has(h1, h2)) continue;
                    double p = per_E_[model_.hour_period[h1] * P_ + model_.hour_period[h2]] * of.E[h1 * HOURS + h2];
                    if (charged) p *= weight_[h2 - h1];
                    if (own) {
                        out_sums[h1] += p;
                        ret_sums[h2] += p;
                        duration_sums[h2 - h1] += p;
                    }
                    if (mode_sums) {
                        mode_sums[m * HOURS + h1] += p;
                        mode_sums[(M_ + m) * HOURS + h2] += p;
                    }
                }
            }
        }
    }
};

// lot_use: parked modes, S: the sums of the tours' probabilities of parking at each station, by each parked mode
// expected: NP rows of Modes::n mode sums, the period pair sums, 24 sums each by outbound hour, return hour and hours
// between the two, then with by_mode 24 by outbound hour and 24 by return hour of each mode; or null
inline void simulate_tours(const Model& model, const Tours& tours, const DrawKeys& keys, const Choices& choices,
                           double* lot_use, double* expected, bool by_mode) {
    const TourSetup setup(model, keys, by_mode);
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
    const int64_t lots = setup.groups.parked * model.skims.S;
    const int64_t width = lots + (expected ? model.n_purposes * setup.n_sums : 0);
    std::vector<double> partial(n_blocks * width, 0.0);
    const int threads = omp_get_max_threads();
    std::vector<TourWorker> workers;  // per thread, allocated here: see destination_logsums
    workers.reserve(threads);
    for (int i = 0; i < threads; ++i) workers.emplace_back(model, tours, keys, setup, choices);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
    for (int64_t b = 0; b < n_blocks; ++b) {
        TourWorker& worker = workers[omp_get_thread_num()];
        double* sums = partial.data() + b * width;
        const int64_t end = std::min(n_persons, (b + 1) * PERSON_BLOCK);
        for (int64_t h = b * PERSON_BLOCK; h < end; ++h) {
            worker.person(first[order[h]], first[order[h] + 1], sums, expected ? sums + lots : nullptr);
        }
    }
    std::fill_n(lot_use, lots, 0.0);
    if (expected) std::fill_n(expected, width - lots, 0.0);
    for (int64_t b = 0; b < n_blocks; ++b) {
        for (int64_t i = 0; i < width; ++i) (i < lots ? lot_use[i] : expected[i - lots]) += partial[b * width + i];
    }
}

// The leaves of observed tours, for estimation (Observed): one thread, and nothing is drawn. probes: model with a
// purpose for every (purpose, estimated term), whose utility has that term alone, one VoT band and no lot prices
inline void observed_tours(const Model& model, const Model& probes, const Tours& tours, const Observed& observed) {
    const DrawKeys keys{};
    const Choices choices{};
    const TourSetup setup(model, keys), probe_setup(probes, keys, false, false);
    TourWorker worker(model, tours, keys, setup, choices), probe(probes, tours, keys, probe_setup, choices);
    std::vector<double> lot_use(setup.groups.parked * model.skims.S);
    for (int64_t first = 0, last = 0; first < tours.n; first = last) {
        while (last < tours.n && tours.person_id[last] == tours.person_id[first]) ++last;
        worker.observe(first, last, probe, observed, lot_use.data());
    }
}

}  // namespace simpletour
