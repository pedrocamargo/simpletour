// A functional form of an impedance as simpletour._forms evaluates it: `form` is its position in _forms.FORMS, `fixed`
// its shift, its power and shift, its knots or its edges, and `b` its coefficients
#pragma once

#include <algorithm>
#include <cmath>

namespace simpletour {

inline double form_value(int form, double x, const double* fixed, int n_fixed, const double* b) {
  switch (form) {
    case 0:  // linear
      return b[0] * x;
    case 1:  // log
      return b[0] * std::log(x + fixed[0]);
    case 2:  // linear_log
      return b[0] * x + b[1] * std::log1p(x);
    case 3: {  // box_cox
      const double shifted = x + fixed[1];
      return b[0] * (fixed[0] == 0 ? std::log(shifted) : (std::pow(shifted, fixed[0]) - 1) / fixed[0]);
    }
    case 4: {  // spline
      double value = b[0] * std::min(x, fixed[0]);
      for (int i = 1; i < n_fixed; ++i) value += b[i] * std::min(std::max(x - fixed[i - 1], 0.0), fixed[i] - fixed[i - 1]);
      return value + b[n_fixed] * std::max(x - fixed[n_fixed - 1], 0.0);
    }
    default: {  // bands
      int i = 0;
      while (i < n_fixed && x >= fixed[i]) ++i;
      return b[i];
    }
  }
}

}  // namespace simpletour
