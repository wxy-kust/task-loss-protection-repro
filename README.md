# Supplementary Reproducibility Package

This package accompanies the manuscript *Task-Loss Assessment and Budgeted Protection in Cascading Service-Dependency Networks: A Synthetic UAV Mission Study*.

## Scope

All networks, task templates, dependency relations, protection settings, and parameters are synthetic scenarios. The package contains no real aircraft, service-provider, regional-rule, flight-test, or operational data.

## Contents

- data/: baseline synthetic inputs and result files.
- generator_extension_v04/: density-matched comparisons, propagation-rule and supply-threshold sensitivity results, algorithm-size benchmarks, and exact-protection checks.
- src/: scripts for generating and summarizing the synthetic experiments.

Some filenames and CSV column labels retain the original Chinese labels used by the analysis scripts.

## Reproduction

From this directory, run:

    python3 src/robustness_supplement_v04.py --out generator_extension_v04
    python3 src/summarize_v04_results.py

The added-experiment master seed is 20261122; the stratified-bootstrap seed is 20261121. The scripts use Python standard-library modules and the accompanying source files.

## Interpretation

Density matching fixes each non-root node's in-degree at two and the total number of edges; it does not match every higher-order network statistic. Propagation rules, q-of-r thresholds, and outage-class weights are scenario assumptions rather than empirically calibrated values. Bootstrap intervals describe variation under the specified generators, not uncertainty in a population of real networks.
