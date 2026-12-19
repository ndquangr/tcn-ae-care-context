# Third-party material

The MIT licence in `LICENSE` covers the authors' own work. It does not cover the following material:

- `energy_fault_detector/` and `configs/care_to_compare/` contain third-party material (Fraunhofer IEE, MIT), see
  `energy_fault_detector/LICENSE`.
- The CARE to Compare dataset is not part of this repository and is licensed separately (CC BY-SA 4.0). The derived table
  `analysis/A/event_metadata.csv` is under the same licence.

## EnergyFaultDetector (AEFDI), Fraunhofer IEE - MIT licence

- Upstream: https://github.com/AEFDI/EnergyFaultDetector
- Upstream commit the work was forked from: `506e2e1618933602efda91890ef39bd7980ea886` (2026-01-14).
- Licence: MIT, Copyright 2025 Fraunhofer Institute for Energy Economics and Energy System Technology (IEE), Kassel.
  The upstream licence text is reproduced verbatim in `energy_fault_detector/LICENSE`.
- What is vendored: a trimmed copy of the `energy_fault_detector/` package, and the three farm configurations in
  `configs/care_to_compare/` (from the upstream CARE to Compare example, modified). What differs from upstream is listed in
  `CHANGES.md`.

## CARE to Compare dataset - not redistributed

- Source: Zenodo, DOI 10.5281/zenodo.15846963, licence CC BY-SA 4.0.
- Associated publication: Gueck, J. et al., "CARE to Compare: A Real-World Benchmark Dataset for Early Fault Detection in
  Wind Turbine Data", Data 9(12), 138 (2024), https://doi.org/10.3390/data9120138.
- This repository contains derived, aggregated results (per-event scores, summary tables) and the 95-row event metadata
  table `analysis/A/event_metadata.csv` (event id, farm, asset, turbine, label; this table is under CC BY-SA 4.0, like the dataset). It contains no SCADA data.
  If you reuse these derived tables, cite the dataset and keep the CC BY-SA 4.0 attribution.
