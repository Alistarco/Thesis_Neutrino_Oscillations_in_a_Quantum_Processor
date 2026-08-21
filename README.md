# Neutrino Oscillations on a Quantum Circuit

Code accompanying the undergraduate thesis **"Design and Simulation of a
Quantum Circuit for the Study of Neutrino Oscillations"** (Universidad
Distrital Francisco José de Caldas). It implements the 3-flavor neutrino
oscillation model as a 2-qubit Qiskit circuit and reproduces the results
shown in Chapter 3 (Results) of the thesis.

## Structure

```
oscillation_lib.py      Core simulation classes (thesis Sec. 2.2):
                         OscillationParameters, NeutrinoOscillationSimulator,
                         ProbabilityEvaluator, Plotter.
theory_reference.py      Independent analytical references used to validate
                         the circuit: an exact Hamiltonian-diagonalization
                         calculation, and a loader for external theory
                         curves (see below).
data/cpv_theory/         CP-violation reference curves (E_GeV, P_mu_e), one
                         CSV per delta_CP value, computed independently with
                         a separate C++ neutrino oscillation simulation
                         (not included in this repo) and used only as a
                         cross-check in notebook 02.
notebooks/
  01_three_flavor_vacuum_oscillations.ipynb   Thesis Sec. 3.2, Figs. 17-18
  02_cp_violation.ipynb                        Thesis Sec. 3.3, Fig. 19
  03_matter_effects_normal_ordering.ipynb      Thesis Sec. 3.4, Fig. 20
  04_matter_effects_inverted_ordering.ipynb    Thesis Sec. 3.4, Fig. 21
```

Each notebook is self-contained: it imports `oscillation_lib` and (where
relevant) `theory_reference` from the repository root, and can be run top to
bottom independently of the others.

## Physical model

Flavor states are encoded in a 2-qubit register:

| Flavor        | State  |
|---------------|--------|
| `nu_e`        | `\|00>` |
| `nu_mu`       | `\|01>` |
| `nu_tau`      | `\|10>` |
| (unphysical)  | `\|11>` |

The extended 4x4 PMNS matrix is embedded directly into the circuit via exact
unitary synthesis (`qiskit.circuit.library.UnitaryGate`), following the
approach of Argüelles & Jones (2019, [arXiv:1904.10559](https://arxiv.org/abs/1904.10559)).
Matter effects use the two-step diagonalization of Ioannisian & Pokorski
(2018) to compute effective in-matter oscillation parameters at each energy.
See Sections 1.3.2, 1.3.4, and 2.2 of the thesis for the full derivation.

## Requirements

```
pip install qiskit qiskit-aer numpy matplotlib pandas
```

## Reproducing a thesis figure

Each notebook links its cells to the corresponding thesis figure in its
introductory markdown cell. For example, to reproduce Figure 19 (CP
violation), open `notebooks/02_cp_violation.ipynb` and run all cells; the
final cell produces the combined figure.
