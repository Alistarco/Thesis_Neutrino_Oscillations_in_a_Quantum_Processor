"""
oscillation_lib.py
===================

Core simulation classes for mapping 3-flavor neutrino oscillations onto a
2-qubit quantum circuit, used throughout the notebooks in this repository.

This module corresponds to Section 2.2 ("Three-flavor circuit implementation")
of the thesis "Design and Simulation of a Quantum Circuit for the Study of
Neutrino Oscillations". The qubit encoding, PMNS-to-gate mapping, and matter
effect formalism (MSW, two-step diagonalization of Ioannisian & Pokorski)
follow Sections 1.3.4 and 1.3.2 respectively.

Flavor <-> two-qubit basis mapping used throughout:
    |nu_e>   = |00>
    |nu_mu>  = |01>
    |nu_tau> = |10>
    |11>     = unphysical / auxiliary sterile state (never populated)
"""

import numpy as np
from qiskit import QuantumRegister, ClassicalRegister, QuantumCircuit, transpile
from qiskit.circuit.library import UnitaryGate
from qiskit_aer import AerSimulator


class OscillationParameters:
    """
    Physical parameters of the 3-flavor neutrino oscillation model.

    Holds the PMNS mixing angles, mass-squared differences, and (optionally)
    a matter density or matter potential. When either matter parameter is
    non-zero, `compute_matter_effects` derives the effective in-matter
    parameters following the MSW two-step diagonalization (thesis Sec. 1.3.2).
    """

    def __init__(
        self,
        theta12,
        theta23,
        theta13,
        delta_m21,
        delta_m31,
        delta_m32,
        matter_density=0.0,
        matter_potential=0.0,
        Ye=0.5,
        delta_cp=0,
    ):
        # Mixing angles (radians)
        self.theta12 = theta12
        self.theta23 = theta23
        self.theta13 = theta13

        # CP-violating phase
        self.delta_cp = delta_cp

        # Mass-squared differences (eV^2)
        self.delta_m21 = delta_m21
        self.delta_m31 = delta_m31
        self.delta_m32 = delta_m32

        # Matter parameters. Only one of the two should be used at a time:
        #   - matter_density: bulk density (g/cm^3), combined with Ye
        #   - matter_potential: precomputed potential V (eV), e.g. for a
        #     fixed DUNE-like baseline
        self.matter_density = matter_density
        self.matter_potential = matter_potential
        self.Ye = Ye  # electron fraction of the medium

        # Effective "ee" mass-squared difference (Parke, 2016), used in the
        # matter-effect equations below.
        self.delta_m_ee = (np.cos(theta12) ** 2) * delta_m31 + (
            np.sin(theta12) ** 2
        ) * (delta_m31 - delta_m21)

    def compute_matter_effects(self, energy_gev):
        """
        Compute effective (tilde) mixing angles and mass-squared differences
        in matter for a given neutrino energy, following the two-step
        diagonalization of Ioannisian & Pokorski (2018). Populates
        self.theta12_tilde, self.theta13_tilde, self.theta23_tilde,
        self.delta_cp_tilde, self.delta_m21_tilde, self.delta_m31_tilde.
        """
        theta_12 = self.theta12
        theta_13 = self.theta13
        delta_m21 = self.delta_m21
        delta_mee = self.delta_m_ee
        energy_ev = energy_gev * 1e9
        v_pot = self.matter_potential

        # Matter potential term "a"
        if self.matter_potential != 0:
            a = 2 * energy_ev * self.matter_potential
        elif self.matter_density != 0:
            a = 7.56e-5 * self.matter_density * self.Ye * energy_gev
        else:
            a = 0.0

        epsilon_a = a / delta_mee

        # Effective theta_13
        theta_13_shift = 0.5 * np.arctan2(
            epsilon_a * np.sin(2 * theta_13), np.cos(2 * theta_13) - epsilon_a
        )
        theta13_tilde = theta_13 + theta_13_shift
        self.theta13_tilde = theta13_tilde

        # Effective theta_12
        epsilon_odot = (
            (2 * energy_ev * v_pot)
            / delta_m21
            * (
                np.cos(theta_13 + theta_13_shift) ** 2
                + np.sin(theta_13_shift) ** 2 / epsilon_a
            )
        )
        self.theta12_tilde = 0.5 * np.arctan2(
            np.cos(theta_13_shift) * np.sin(2 * theta_12),
            np.cos(2 * theta_12) - epsilon_odot,
        )
        term_den_12 = np.sqrt(
            (np.cos(2 * theta_12) - epsilon_odot) ** 2
            + (np.cos(2 * theta_13_shift) * np.sin(2 * theta_12)) ** 2
        )

        # theta_23 and delta_cp are unaffected by the matter potential
        self.theta23_tilde = self.theta23
        self.delta_cp_tilde = self.delta_cp

        # Effective mass-squared differences
        self.delta_m21_tilde = delta_m21 * term_den_12
        delta_m21_tilde = self.delta_m21_tilde

        sqrt_term = np.sqrt(
            (np.cos(2 * theta_13) - epsilon_a) ** 2 + np.sin(2 * theta_13) ** 2
        )
        self.delta_m31_tilde = (
            delta_mee * sqrt_term
            - 0.25 * delta_mee * sqrt_term
            + 0.25 * delta_mee
            + 0.5 * energy_ev * v_pot
            + 0.5 * (delta_m21_tilde - delta_m21 * np.cos(2 * theta_12))
        )

    def build_pmns_matrix(self):
        """
        Build the extended 4x4 PMNS matrix (thesis Eq. in Sec. 1.3.4),
        using in-matter parameters if a matter density/potential was set,
        otherwise the vacuum parameters.

        Returns (U, U_dagger).
        """
        if self.matter_density != 0 or self.matter_potential != 0:
            th12, th23, th13, delta = (
                self.theta12_tilde,
                self.theta23_tilde,
                self.theta13_tilde,
                self.delta_cp_tilde,
            )
        else:
            th12, th23, th13, delta = (
                self.theta12,
                self.theta23,
                self.theta13,
                self.delta_cp,
            )

        s12, c12 = np.sin(th12), np.cos(th12)
        s23, c23 = np.sin(th23), np.cos(th23)
        s13, c13 = np.sin(th13), np.cos(th13)

        U = np.array(
            [
                [c12 * c13, s12 * c13, s13 * np.exp(-1j * delta), 0],
                [
                    -s12 * c23 - c12 * s23 * s13 * np.exp(1j * delta),
                    c12 * c23 - s12 * s23 * s13 * np.exp(1j * delta),
                    s23 * c13,
                    0,
                ],
                [
                    s12 * s23 - c12 * c23 * s13 * np.exp(1j * delta),
                    -c12 * s23 - s12 * c23 * s13 * np.exp(1j * delta),
                    c23 * c13,
                    0,
                ],
                [0, 0, 0, 1],
            ],
            dtype=complex,
        )

        return U, np.conjugate(U.T)


class NeutrinoOscillationSimulator:
    """
    Builds and runs the 2-qubit oscillation circuit (thesis Fig. 13) for a
    given set of OscillationParameters and initial flavor state.
    """

    SHOTS = 50000

    def __init__(self, params: OscillationParameters, initial_state, backend=None):
        self.params = params
        self.backend = backend
        self.initial_state = initial_state
        self.scanned_variable = None

    def pmns_to_circuit(self):
        """Build the PMNS and PMNS-dagger gates via exact unitary synthesis
        (thesis Sec. 2.2.2)."""
        U, U_dagger = self.params.build_pmns_matrix()
        pmns_gate = UnitaryGate(U, label="PMNS")
        pmns_dag_gate = UnitaryGate(U_dagger, label="PMNS_dag")
        return pmns_gate, pmns_dag_gate

    def build_circuit(self, l_over_e, energy_gev=None):
        """
        Assemble the full state-preparation + time-evolution + measurement
        circuit (thesis Fig. 13) for a given L/E (km/GeV) and, if matter
        effects are enabled, the neutrino energy needed to evaluate them.
        """
        if (
            self.params.matter_density != 0 or self.params.matter_potential != 0
        ) and energy_gev is not None:
            self.params.compute_matter_effects(energy_gev)
            delta_m21 = self.params.delta_m21_tilde
            delta_m31 = self.params.delta_m31_tilde
        else:
            delta_m21 = self.params.delta_m21
            delta_m31 = self.params.delta_m31

        qc_pmns, qc_pmns_dagger = self.pmns_to_circuit()

        # Time-evolution phases (thesis Sec. 1.3.4, "Phase evolution")
        phi21 = 2 * 1.27 * delta_m21 * l_over_e
        phi31 = 2 * 1.27 * delta_m31 * l_over_e

        phase2 = np.exp(-1j * phi21)
        phase3 = np.exp(-1j * phi31)
        U_time = np.diag([1.0, phase2, phase3, 1.0])  # [mass1, mass2, mass3, aux]
        U_time_gate = UnitaryGate(U_time, label="Time")

        q = QuantumRegister(2, "q")
        cl = ClassicalRegister(2, "c")
        qc = QuantumCircuit(q, cl)

        if self.initial_state == "e":
            pass  # |00> by default
        elif self.initial_state == "mu":
            qc.x(q[0])
        elif self.initial_state == "tau":
            qc.x(q[1])
        else:
            raise ValueError("initial_state must be 'e', 'mu' or 'tau'.")

        qc.append(qc_pmns_dagger, [0, 1])
        qc.append(U_time_gate, [0, 1])
        qc.append(qc_pmns, [0, 1])
        qc.measure(q[0], cl[0])
        qc.measure(q[1], cl[1])

        return qc

    def run_circuit(self, circuit):
        backend = AerSimulator()
        tqc = transpile(circuit, backend)
        job = backend.run(tqc, shots=self.SHOTS)
        return job.result().get_counts()

    def compute_probability(self, variable, values, complement):
        """
        Scan the circuit over a range of values for one of "L", "E", or
        "L/E", holding the complementary quantity fixed (or, for "L/E",
        using `complement` as a nominal energy only when matter effects
        need it).
        """
        self.scanned_variable = variable
        results = {}
        for v in values:
            if variable == "L":
                energy_gev = complement
                l_over_e = v / energy_gev
            elif variable == "E":
                energy_gev = v
                l_over_e = complement / v
            elif variable == "L/E":
                energy_gev = complement if complement != 0 else 1.0
                l_over_e = v
            else:
                raise ValueError("variable must be 'L', 'E' or 'L/E'.")

            circuit = self.build_circuit(l_over_e, energy_gev=energy_gev)
            results[v] = self.run_circuit(circuit)
        return results


class ProbabilityEvaluator:
    """Helper to scan oscillation probabilities as a function of L, E, or
    L/E, and to convert raw measurement counts into probabilities."""

    def evaluate_vs_L(self, simulator, L_values, E):
        return simulator.compute_probability("L", L_values, E)

    def evaluate_vs_E(self, simulator, E_values, L):
        return simulator.compute_probability("E", E_values, L)

    def evaluate_vs_L_over_E(self, simulator, L_over_E_values):
        return simulator.compute_probability("L/E", L_over_E_values, complement=0)

    def probabilities(self, results):
        """
        Convert a {scanned_value: counts} dict into three probability
        arrays, ordered by the scanned value.

        Flavor <-> bitstring mapping: |e>=|00>, |mu>=|01>, |tau>=|10>.
        """
        keys_sorted = sorted(results.keys())
        shots = NeutrinoOscillationSimulator.SHOTS

        counts_00 = [results[k].get("00", 0) for k in keys_sorted]
        counts_01 = [results[k].get("01", 0) for k in keys_sorted]
        counts_10 = [results[k].get("10", 0) for k in keys_sorted]

        p_e = np.array([c / shots for c in counts_00])
        p_mu = np.array([c / shots for c in counts_01])
        p_tau = np.array([c / shots for c in counts_10])
        return p_e, p_mu, p_tau


class Plotter:
    """Quick-look plots for a single simulator run (exploratory use; the
    polished, publication-style figures live in each notebook)."""

    transition_map = {"e": 0, "mu": 1, "tau": 2}
    latex_map = {"e": "e", "mu": r"\mu", "tau": r"\tau"}

    def _xlabel(self, sim):
        return {"L": "L (km)", "E": "E (GeV)", "L/E": "L/E (km/GeV)"}[
            sim.scanned_variable
        ]

    def plot_one_probability(self, contador, probs, sim, final):
        import matplotlib.pyplot as plt

        initial = sim.initial_state
        key = self.transition_map.get(final)
        if key is None:
            raise ValueError(f"Invalid transition ({initial}->{final})")

        probability = probs[key]
        initial_tex = self.latex_map.get(initial, initial)
        final_tex = self.latex_map.get(final, final)

        plt.figure(figsize=(8, 5))
        plt.plot(
            contador,
            probability,
            label=rf"$\nu_{{{initial_tex}}} \to \nu_{{{final_tex}}}$",
        )
        plt.ylim(0, 1.1)
        plt.xlabel(self._xlabel(sim))
        plt.ylabel(rf"$P(\nu_{{{initial_tex}}} \to \nu_{{{final_tex}}})$")
        plt.title(rf"Oscillation: $\nu_{{{initial_tex}}} \to \nu_{{{final_tex}}}$")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.show()

    def plot_all_probabilities(self, contador, probs, sim):
        import matplotlib.pyplot as plt

        initial = sim.initial_state
        initial_tex = self.latex_map.get(initial, initial)

        plt.figure(figsize=(8, 5))
        plt.plot(contador, probs[0], label=r"$\nu_e$")
        plt.plot(contador, probs[1], label=r"$\nu_\mu$")
        plt.plot(contador, probs[2], label=r"$\nu_\tau$")
        plt.ylim(0, 1.1)
        plt.xlabel(self._xlabel(sim))
        plt.ylabel(rf"$P(\nu_{{{initial_tex}}} \to \nu_\alpha)$")
        plt.title(rf"Oscillation: $\nu_{{{initial_tex}}} \to \nu_\alpha$")
        plt.grid(True)
        plt.legend()
        plt.show()
