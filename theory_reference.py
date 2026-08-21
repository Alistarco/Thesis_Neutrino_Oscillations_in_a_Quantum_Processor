"""
theory_reference.py
====================

Independent analytical/classical reference used to validate the quantum
circuit results. Two sources of reference are provided:

1. `exact_matter_probability`: an exact classical calculation of
   P(nu_mu -> nu_e) in constant-density matter, obtained by directly
   diagonalizing the full Hamiltonian (vacuum + matter potential) rather
   than using the perturbative MSW formulas in `oscillation_lib.py`. This
   gives an independent cross-check of the matter-effect implementation
   used in Sections 3.3-3.4 of the thesis.

2. `load_cpv_theory_curve`: loads pre-computed CP-violation reference
   curves (P(nu_mu -> nu_e) vs. E, for each delta_CP value used in
   Section 3.3 / Figure 19) from `data/cpv_theory/*.csv`. These curves were
   generated independently with a separate C++ neutrino oscillation
   simulation (not part of this repository) and are used here only as a
   cross-check against the Qiskit-based results; they are not derived from
   the Python code in this repo.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data" / "cpv_theory"

CPV_LABELS = {
    0.0: "delta_0",
    np.pi: "delta_pi",
    np.pi / 2: "delta_pihalf",
    -np.pi / 2: "delta_minus_pihalf",
}


def _pmns_3x3(theta12, theta13, theta23, delta):
    c12, s12 = np.cos(theta12), np.sin(theta12)
    c13, s13 = np.cos(theta13), np.sin(theta13)
    c23, s23 = np.cos(theta23), np.sin(theta23)
    e_minus_id = np.exp(-1j * delta)
    e_plus_id = np.exp(1j * delta)

    U = np.zeros((3, 3), dtype=complex)
    U[0, 0] = c12 * c13
    U[0, 1] = s12 * c13
    U[0, 2] = s13 * e_minus_id

    U[1, 0] = -s12 * c23 - c12 * s23 * s13 * e_plus_id
    U[1, 1] = c12 * c23 - s12 * s23 * s13 * e_plus_id
    U[1, 2] = s23 * c13

    U[2, 0] = s12 * s23 - c12 * c23 * s13 * e_plus_id
    U[2, 1] = -c12 * s23 - s12 * c23 * s13 * e_plus_id
    U[2, 2] = c23 * c13
    return U


def exact_matter_probability(
    E_GeV,
    theta12,
    theta23,
    theta13,
    delta_cp,
    delta_m21,
    delta_m31,
    L_km,
    V_pot,
):
    """
    Exact P(nu_mu -> nu_e) in constant-density matter, computed by
    diagonalizing the full flavor-basis Hamiltonian H = H_vacuum + H_matter.

    Parameters
    ----------
    E_GeV : float or array-like
        Neutrino energy in GeV.
    theta12, theta23, theta13, delta_cp : float
        PMNS mixing angles (rad) and CP-violating phase.
    delta_m21, delta_m31 : float
        Mass-squared differences in eV^2.
    L_km : float
        Baseline in km.
    V_pot : float
        Matter potential in eV (e.g. 1.081e-13 eV for the DUNE baseline).

    Returns
    -------
    float or np.ndarray
        P(nu_mu -> nu_e) at the given energy/energies.
    """
    km_to_ev_inv = 5.07e9  # 1 km = 5.07e9 eV^-1
    L = L_km * km_to_ev_inv

    U_pmns = _pmns_3x3(theta12, theta13, theta23, delta_cp)

    def _single(E_gev):
        E_ev = E_gev * 1e9
        inv2E = 1.0 / (2.0 * E_ev)
        H_vac = (
            U_pmns
            @ np.diag([0.0, delta_m21 * inv2E, delta_m31 * inv2E])
            @ U_pmns.conj().T
        )
        H_mat = np.diag([V_pot, 0.0, 0.0])
        H = H_vac + H_mat

        h_vals, S = np.linalg.eig(H)
        S_inv = np.linalg.inv(S)
        U_evol = S @ np.diag(np.exp(-1j * h_vals * L)) @ S_inv

        amp = U_evol[0, 1]  # <nu_e | U(L) | nu_mu>
        return np.abs(amp) ** 2

    E_arr = np.atleast_1d(E_GeV).astype(float)
    probs = np.array([_single(E) for E in E_arr])
    return probs if probs.size > 1 else probs[0]


def load_cpv_theory_curve(delta_cp):
    """
    Load the externally computed (C++ simulation) CP-violation reference
    curve closest to the requested delta_cp value.

    Parameters
    ----------
    delta_cp : float
        One of 0, pi, pi/2, -pi/2 (radians).

    Returns
    -------
    (np.ndarray, np.ndarray)
        (E_GeV, P_mu_e) arrays, sorted by energy.
    """
    closest = min(CPV_LABELS, key=lambda k: abs(k - delta_cp))
    label = CPV_LABELS[closest]
    df = pd.read_csv(DATA_DIR / f"{label}.csv")
    return df["E_GeV"].to_numpy(), df["P_mu_e"].to_numpy()
