# Glass-Glass BIPV Critical Heat Flux and Ignition-Delay Model

Author: Dr Martin Stephen, Tabernair UG (haftungsbeschränkt), Erlangen, Germany
Status: Computational fire-physics benchmark prior to physical facade trials (no full-scale facade hardware exists yet; no building-code approval or conformity claim is made)
License: MIT License with explicit NO PATENT LICENSE GRANTED clause (see LICENSE)

## Scope

This package contains the deterministic Python reference solver, automated physics test suite, and AST mutation audit accompanying the manuscript "Critical Heat Flux and Ignition-Delay Scaling of Glass-Glass BIPV Modules Under Vertically Spreading External Facade Plumes".

The solver evaluates coupled transient 1D through-thickness finite-volume conduction, Arrhenius polymer pyrolysis, rear air-gap cooling (h_rear = 2.0 vs 18.0 W/(m^2*K)), and external window-plume vertical flux mapping across three generic BIPV laminates (GG_POE, GG_EVA, GB_EVA).

## Reproducing All Manuscript Tables

Run all commands from this directory with bytecode generation disabled:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B vhf_bipv_ignition_model.py
PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider -v test_vhf_bipv_ignition_model.py
PYTHONDONTWRITEBYTECODE=1 python3 -B run_mutation_audit.py
PYTHONDONTWRITEBYTECODE=1 python3 -B verify_model.py
```

## Numerical Verification Summary

- Unit and physics suite: 16/16 tests passing.
- AST mutation audit: 250/250 mutants killed (100.00% kill rate).
- Three-grid spatial/temporal convergence (Roache 1994): GCI_fine = 0.0919%.
- Maximum discrete energy conservation residual across all 30 runs: 5.13e-9 J/m^2.
- Deterministic replay drift: 0.0 s.

## Falsifiability Bounds

The manuscript defines four explicit empirical conditions (H1 through H4) under which model predictions would be disconfirmed by bench-scale and intermediate-scale vertical radiant-panel testing.
