# Changelog

## 0.1.0

First release: a simple tour-based travel demand model, designed to be highly performant, easy to estimate and calibrate, and to serve the planning needs of most small-to-medium cities. It works well with AequilibraE 2.0.

- Usual work and school location, work from home, car ownership, tour frequency, tour destination, departure time and
  mode (with park-and-ride and kiss-and-ride) and intermediate stops, as multinomial and nested logit models
- Explicit error terms from a keyed hash, with the same results for any number of threads
- C++ kernels with OpenMP, behind Cython
- Feedback with AequilibraE's road assignment and skimming by period, using the method of successive averages
- Shadow prices for work and school locations and for park-and-ride lots
- YAML settings and coefficient files, and base-year calibration on fixed skims
- Calibration aids: special generator targets (trips arriving at chosen zones), road capacity, free-flow speed and
  delay parameters by link type, and the intrazonal skim ratio, all set in YAML
- Fixed background demand (such as external and commercial vehicle trips) assigned with the model's cars
- A model lives in its AequilibraE project and runs from its run module, `project.run["demand_model"]()` or `aeq`
- A small example model of Mount Isa (Queensland), built from open data, that ships with the package as such a project
- Tours and trips as Parquet, and demand as AequilibraE matrices
- Wheels for Windows, Linux and macOS, Python 3.11 to 3.14
