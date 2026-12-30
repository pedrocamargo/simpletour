// Level of service: the utility of one leg of a tour by mode, from the skim values of that leg.
// An unavailable leg has utility -inf.
#pragma once

#include <cstdint>
#include <limits>

namespace simpletour {

// The kinds of mode, order of simpletour._terms.KINDS. Each has its formula here; the settings choose the modes, of
// these kinds, with their skims and nests.
enum Kind { CAR_DRIVER, CAR_PASSENGER, TRANSIT, PARK_AND_RIDE, KISS_AND_RIDE, WALK, BIKE, BIKE_AND_RIDE };
constexpr int N_SEGMENTS = 3;
constexpr int N_LOGSUM_SEGMENTS = 5;
constexpr int HOURS = 24;
enum RoadField { R_TIME, R_DISTANCE, R_TOLL, N_ROAD };
enum TransitField { T_IVT, T_WAIT, T_WALK, T_BOARDINGS, N_TRANSIT };
enum Term {
    CAR_TIME, CAR_PASSENGER_TIME, COST, TRANSIT_IVT, TRANSIT_WAIT, TRANSIT_WALK, TRANSIT_BOARDING, WALK_TIME,
    BIKE_TIME, ACCESS_CAR_TIME, PARKING_SHARE, PASSENGER_COST_SHARE, LOG_COST, COST_INCOME_ELASTICITY,
    INCOME_REFERENCE, COST_DISTANCE_ELASTICITY, COST_DISTANCE_REFERENCE, COST_DISTANCE_MINIMUM, N_TERMS
};
// The estimated terms: those before PARKING_SHARE, then LOG_COST
constexpr int N_ESTIMATED = PARKING_SHARE + 1;
inline int estimated_term(int t) { return t < PARKING_SHARE ? t : LOG_COST; }
enum LosParam { OPERATING_COST_PER_KM, WALK_SPEED_KMH, BIKE_SPEED_KMH, MAX_WALK_KM, MAX_BIKE_KM };
enum FareParam { FARE_BASE, FARE_PER_EXTRA_BOARDING, FARE_PER_KM, N_FARE };

constexpr float INF = std::numeric_limits<float>::infinity();

// The arrays of SkimStore. Transit skims come in groups, folded into their first axis (g * PT + t), and each mode with
// transit legs reads its own.
struct Skims {
    const float* road;        // P, 3, Z, Z
    const float* transit;     // transit groups * PT, 4, Z, Z
    const float* active;      // 2, Z, Z
    const float* road_zs;     // P, 3, Z, S
    const float* road_sz;     // P, 3, S, Z
    const float* transit_zs;  // transit groups * PT, 4, Z, S
    const float* transit_sz;  // transit groups * PT, 4, S, Z
    const float* bike_zs;     // Z, S: bike km from zones to stations; null without bike-and-ride
    const float* bike_sz;     // S, Z
    const int32_t* transit_period;  // P
    int64_t Z, S;
    int32_t P, PT, n_transit;  // periods, transit periods and transit groups

    // The transit skims of group g
    const float* transit_of(int g) const { return transit + g * PT * N_TRANSIT * Z * Z; }
    const float* transit_zs_of(int g) const { return transit_zs + g * PT * N_TRANSIT * Z * S; }
    const float* transit_sz_of(int g) const { return transit_sz + g * PT * N_TRANSIT * S * Z; }
};

// Utility per unit of each skim of a transit leg, for one purpose, VoT band and fare class
struct TransitCoef {
    float ivt, wait, walk, boarding, fare_flat, fare_km;  // boarding and fares include the cost coefficient
    const float* zone_fare;  // N, N: the flat fare between fare zones, in place of fare_flat; null without zone fares
};

// Utility per unit of each skim of a mode's own leg, for one purpose and VoT band: that of a car, walk or bike mode, or
// a station-access mode's leg to its station
struct LegCoef {
    float time, km, toll;     // car legs
    float km_active, max_km;  // walk and bike legs, and the bike leg of bike-and-ride
    float paid_km, paid_toll;  // car legs: what the traveller pays, in currency, per km and per unit of toll
};

inline TransitCoef transit_coefficients(const double* c, const double* fare) {
    const double cost = c[COST];
    auto f = [](double x) { return static_cast<float>(x); };
    return {f(c[TRANSIT_IVT]), f(c[TRANSIT_WAIT]), f(c[TRANSIT_WALK]),
            f(c[TRANSIT_BOARDING] + cost * fare[FARE_PER_EXTRA_BOARDING]), f(cost * fare[FARE_BASE]),
            f(cost * fare[FARE_PER_KM]), nullptr};
}

// The coefficients of a mode's own leg, from its kind, the utility terms, the level-of-service parameters and the
// mode's speed and range (of a walk or bike mode, or of the bike leg of bike-and-ride). A transit mode has none: its
// legs are those of TransitCoef.
inline LegCoef leg_coefficients(int kind, const double* c, const double* L, double speed_kmh, double max_km) {
    const double cost = c[COST];
    const double cost_km = cost * L[OPERATING_COST_PER_KM];
    const double share = c[PASSENGER_COST_SHARE];
    auto f = [](double x) { return static_cast<float>(x); };
    switch (kind) {
        case CAR_DRIVER:
            return {f(c[CAR_TIME]), f(cost_km), f(cost), 0.f, 0.f, f(L[OPERATING_COST_PER_KM]), 1.f};
        case CAR_PASSENGER:
            return {f(c[CAR_PASSENGER_TIME]), f(share * cost_km), f(share * cost), 0.f, 0.f,
                    f(share * L[OPERATING_COST_PER_KM]), f(share)};
        case PARK_AND_RIDE:
            return {f(c[ACCESS_CAR_TIME]), f(cost_km), f(cost), 0.f, 0.f, f(L[OPERATING_COST_PER_KM]), 1.f};
        case KISS_AND_RIDE:  // the passenger's time only
            return {f(c[ACCESS_CAR_TIME]), 0.f, 0.f, 0.f, 0.f};
        case WALK:
            return {0.f, 0.f, 0.f, f(c[WALK_TIME] * 60.0 / speed_kmh), f(max_km)};
        case BIKE:
        case BIKE_AND_RIDE:
            return {0.f, 0.f, 0.f, f(c[BIKE_TIME] * 60.0 / speed_kmh), f(max_km)};
        default:
            return {0.f, 0.f, 0.f, 0.f, 0.f};
    }
}

// An unavailable skim value (inf) is taken as 1e30, so that a zero coefficient gives 0 rather than NaN
inline float bounded(float x) { return x < 1e30f ? x : 1e30f; }

// The legs add -inf rather than select it: MSVC does not vectorise a select between a loaded value and a constant
inline float car_leg(float time, float distance, float toll, float k_time, float k_km, float k_toll) {
    const float u = k_time * bounded(time) + k_km * bounded(distance) + k_toll * bounded(toll);
    return u + (time < INF ? 0.0f : -INF);
}

// The flat fare of a leg from fare zone a to fare zone b of n
inline float flat_fare(const TransitCoef& k, int32_t a, int32_t b, int32_t n) {
    return k.zone_fare ? k.zone_fare[a * n + b] : k.fare_flat;
}

// What a car leg pays, in currency
inline float car_paid(float distance, float toll, const LegCoef& k) {
    return k.paid_km * bounded(distance) + k.paid_toll * bounded(toll);
}

// road_km: road distance of the same leg and period, the basis of the distance fare. flat: the flat fare's utility,
// k.fare_flat or that of the leg's fare zones
inline float transit_leg(float ivt, float wait, float walk, float boardings, float road_km, const TransitCoef& k,
                         float flat) {
    const float km = road_km < INF ? road_km : 0.0f;
    const float u = k.ivt * ivt + k.wait * wait + k.walk * walk + k.boarding * (boardings - 1.0f) + flat +
                    k.fare_km * km;
    return u + (boardings > 0.0f ? 0.0f : -INF);
}

inline float active_leg(float km, float k_km, float max_km) {
    const float u = k_km * km;
    return km <= max_km ? u : -INF;
}

}  // namespace simpletour
