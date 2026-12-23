// Keyed (counter-based) random draws: every draw is a pure function of (seed, step, chooser, alternative).
#pragma once

#include <cmath>
#include <cstdint>

namespace simpletour {

constexpr uint64_t GAMMA = 0x9E3779B97F4A7C15ULL;
// Mixed into an alternative key to get a second, independent uniform for the same (chooser, alternative)
constexpr uint64_t SECOND = 0xD1B54A32D192ED03ULL;
constexpr double PI = 3.14159265358979323846;

inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Key of a chooser: the seed, the step and up to four parts of the chooser's stable identity (absent parts are 0)
inline uint64_t chooser_key(uint64_t seed, uint64_t step, uint64_t a, uint64_t b = 0, uint64_t c = 0, uint64_t d = 0) {
    uint64_t h = mix64(d + GAMMA);
    h = mix64(c ^ h);
    h = mix64(b ^ h);
    h = mix64(a ^ h);
    h = mix64(step ^ h);
    return mix64(seed ^ h);
}

inline uint64_t alt_key(int64_t alt_id) { return mix64(static_cast<uint64_t>(alt_id) + GAMMA); }

// Uniform on (0, 1): one mix per (chooser, alternative) pair. 52 bits, so that the half step is exact and neither end
// can be rounded to
inline double uniform(uint64_t chooser, uint64_t alt) {
    return (static_cast<double>(static_cast<int64_t>(mix64(chooser ^ alt) >> 12)) + 0.5) * (1.0 / 4503599627370496.0);
}

inline double gumbel(uint64_t chooser, uint64_t alt) { return -std::log(-std::log(uniform(chooser, alt))); }

// ln S for S positive stable with index alpha in (0, 1] and Laplace transform exp(-t^alpha), by Kanter's
// representation: S = sin(alpha u) / sin(u)^(1/alpha) * (sin((1 - alpha) u) / e)^((1 - alpha) / alpha),
// u uniform on (0, pi), e exponential
inline double log_positive_stable(double alpha, uint64_t chooser, uint64_t alt) {
    if (alpha >= 1.0) return 0.0;
    const double u = PI * uniform(chooser, alt);
    const double e = -std::log(uniform(chooser, alt ^ SECOND));
    return std::log(std::sin(alpha * u)) - std::log(std::sin(u)) / alpha +
           (1.0 - alpha) / alpha * (std::log(std::sin((1.0 - alpha) * u)) - std::log(e));
}

}  // namespace simpletour
